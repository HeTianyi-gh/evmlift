//! Runs contracts compiled by solc, each natively or in `revm`'s interpreter. Every mix of the two must agree.
//!
//! These tests need several versions of solc, and fail without them.

mod common;

use common::{HostOverRevm, Nested, NotedDb, Random, env, interpret, interpreter_result, spec_id};
use evmlift::host::*;
use evmlift::{Artifact, EvmMemory, Options, Program, compile, template_key};
use revm::context::{CfgEnv, ContextTr, JournalTr};
use revm::context_interface::journaled_state::account::JournaledAccountTr;
use revm::database::InMemoryDB;
use revm::handler::return_create;
use revm::primitives::{B256, Log, keccak256};
use revm::state::AccountInfo;
use revm::{Context, MainContext};
use ruint::aliases::U256;
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::rc::Rc;
use std::sync::Arc;

/// Version of solc, and the optimizer's `runs`. For arm64, there are no builds of solc before 0.8.31.
const COMPILERS: &[(&str, u32)] = if cfg!(target_arch = "aarch64") {
    &[("0.8.35", 200), ("0.8.35", 1), ("0.8.35", 1_000_000)]
} else {
    &[("0.8.35", 200), ("0.8.35", 1), ("0.8.35", 1_000_000), ("0.8.28", 200), ("0.8.24", 200), ("0.8.17", 200)]
};
const USER: Address = *b"user of the contract";
const E18: U256 = U256::from_limbs([1_000_000_000_000_000_000, 0, 0, 0]);
const AMPLE_GAS: u64 = 1 << 50;

type TestHost = HostOverRevm<Contracts>;

struct Compiled {
    artifact: Artifact<TestHost>,
    /// Hex, with placeholders for the address of `Shares`.
    creation_code: String,
}

fn find_solc(version: &str) -> PathBuf {
    let in_repository = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/tools");
    let in_home = std::env::home_dir().unwrap().join(".local/share");
    let paths = [in_repository, in_home].map(|dir| dir.join(format!("svm/{version}/solc-{version}")));
    let found = paths.into_iter().find(|path| path.exists());
    found.unwrap_or_else(|| panic!("no solc {version}: run tools/corpus/toolchain.py or `svm install {version}`"))
}

fn compile_contracts((version, runs): (&str, u32), names: &[&str]) -> Arc<Vec<Compiled>> {
    let input = json!({
        "language": "Solidity",
        "sources": { "contracts.sol": { "content": include_str!("sol/contracts.sol") } },
        "settings": {
            "viaIR": true,
            "optimizer": { "enabled": true, "runs": runs },
            "outputSelection": { "*": { "*": ["evm.bytecode.object"] } },
        },
    });
    let input = input.to_string();
    let options = Options { solc: find_solc(version), verify_clif: true, ..Options::default() };
    // The library only asks for runtime code.
    let mut solc = Command::new(&options.solc);
    let mut solc = solc.arg("--standard-json").stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
    solc.stdin.take().unwrap().write_all(input.as_bytes()).unwrap();
    let output: Value = serde_json::from_slice(&solc.wait_with_output().unwrap().stdout).unwrap();
    let compiled = names.iter().map(|name| Compiled {
        artifact: compile(&input, name, &options).unwrap(),
        creation_code: output["contracts"]["contracts.sol"][name]["evm"]["bytecode"]["object"].as_str().unwrap().into(),
    });
    Arc::new(compiled.collect())
}

/// Runs nested calls and creations for real.
#[derive(Clone)]
struct Contracts {
    compiled: Arc<Vec<Compiled>>,
    /// Bit i: whether deployments of `compiled[i]` run natively.
    native: u32,
    /// By hash of the deployed code, with the index in `compiled`.
    programs: HashMap<B256, (usize, Rc<Program<TestHost>>)>,
    memory: Rc<EvmMemory<'static>>,
    panic_at_depth: usize,
}

impl Contracts {
    fn program(&mut self, hash: B256, code: &[u8]) -> Option<Rc<Program<TestHost>>> {
        if !self.programs.contains_key(&hash) {
            let mut bound = self.compiled.iter().map(|c| c.artifact.bind(code).ok()).enumerate();
            let (i, program) = bound.find_map(|(i, program)| Some((i, program?))).expect("no contract has this code");
            self.programs.insert(hash, (i, Rc::new(program)));
        }
        let (i, program) = &self.programs[&hash];
        (self.native >> i & 1 == 1).then(|| program.clone())
    }
}

/// How a call or creation ends that cannot start.
fn not_started(gas: u64) -> CallResult {
    CallResult { outcome: Outcome::Revert, gas_left: gas, refund: 0, output: Vec::new() }
}

const MOST_NESTED_CALLS: usize = 1024;

impl Nested for Contracts {
    fn call(host: &mut TestHost, request: &CallRequest) -> CallResult {
        let CallRequest { gas, address, caller, value, input, is_static, .. } = *request;
        let journal = host.revm.journal_mut();
        assert_ne!(journal.depth(), host.nested.panic_at_depth, "a failure of the host");
        if journal.depth() > MOST_NESTED_CALLS {
            return not_started(gas);
        }
        let account = journal.load_account_with_code(request.code_address.into()).unwrap().data;
        let (hash, code) = (account.info.code_hash, account.info.code.clone().unwrap().original_bytes());
        journal.load_account(address.into()).unwrap();
        let checkpoint = journal.checkpoint();
        if request.kind != CallKind::DelegateCall
            && journal.transfer(caller.into(), address.into(), value).unwrap().is_some()
        {
            journal.checkpoint_revert(checkpoint);
            return not_started(gas);
        }
        let result = if code.is_empty() {
            CallResult { outcome: Outcome::Success, ..not_started(gas) }
        } else {
            let env = env(&host.revm);
            let frame = Frame { gas, address, caller, value, input, is_static, env: &env };
            match host.nested.program(hash, &code) {
                Some(program) => {
                    let memory = host.nested.memory.clone();
                    program.call(host, &memory, &frame)
                }
                None => interpret(host, Options::default().spec, &code, &frame),
            }
        };
        match result.outcome {
            Outcome::Success => host.revm.journal_mut().checkpoint_commit(),
            _ => host.revm.journal_mut().checkpoint_revert(checkpoint),
        }
        result
    }

    fn create(host: &mut TestHost, request: &CreateRequest) -> (CallResult, Option<Address>) {
        let CreateRequest { gas, caller, value, init_code, salt } = *request;
        let journal = host.revm.journal_mut();
        let mut account = journal.load_account_mut(caller.into()).unwrap().data;
        if *account.balance() < value {
            return (not_started(gas), None);
        }
        let nonce = account.nonce();
        assert!(account.bump_nonce());
        drop(account);
        let caller_ = revm::primitives::Address::from(caller);
        let created = match salt {
            Some(salt) => caller_.create2(B256::from(salt), keccak256(init_code)),
            None => caller_.create(nonce),
        };
        journal.load_account(created).unwrap();
        let spec = Options::default().spec;
        let Ok(checkpoint) = journal.create_account_checkpoint(caller_, created, value, spec_id(spec)) else {
            return (CallResult { outcome: Outcome::Halt, ..not_started(0) }, None);
        };
        let env = env(&host.revm);
        let address = created.into();
        let frame = Frame { gas, address, caller, value, input: &[], is_static: false, env: &env };
        let mut result = match interpreter_result(gas, interpret(host, spec, init_code, &frame)) {
            Ok(result) => result,
            Err(aborted) => return (aborted, None),
        };
        // Charges for storing the code, stores it, and ends the checkpoint.
        return_create(&mut host.revm, checkpoint, &mut result, created);
        let outcome = match result.result {
            r if r.is_ok() => Outcome::Success,
            r if r.is_revert() => Outcome::Revert,
            _ => return (CallResult { outcome: Outcome::Halt, ..not_started(0) }, None),
        };
        let (gas_left, refund, output) = (result.gas.remaining(), result.gas.refunded(), result.output.to_vec());
        (CallResult { outcome, gas_left, refund, output }, (outcome == Outcome::Success).then_some(address))
    }
}

/// What a transaction leaves behind.
#[derive(Debug, PartialEq)]
struct State {
    /// Balance, nonce, code hash, whether it is destroyed, and the storage slots that changed.
    accounts: BTreeMap<Address, (U256, u64, B256, bool, BTreeMap<U256, U256>)>,
    logs: Vec<Log>,
}

/// Contracts that are deployed, before each call that a test makes.
struct World {
    host: TestHost,
    /// Sent with every call.
    value: U256,
}

impl World {
    fn new(compiled: &Arc<Vec<Compiled>>, memory: usize) -> World {
        let mut db = InMemoryDB::default();
        db.insert_account_info(USER.into(), AccountInfo { balance: E18, ..Default::default() });
        let spec = spec_id(Options::default().spec);
        let mut revm =
            Context::mainnet().with_db(NotedDb { db, reads: Vec::new() }).with_cfg(CfgEnv::new_with_spec(spec));
        revm.journal_mut().set_spec_id(spec);
        // Leaked, because the type of the host would otherwise need its lifetime.
        let memory = Rc::new(EvmMemory::new(vec![0xee; memory].leak()));
        let (compiled, programs) = (compiled.clone(), HashMap::new());
        let nested = Contracts { compiled, native: 0, programs, memory, panic_at_depth: usize::MAX };
        World { host: HostOverRevm { revm, nested }, value: U256::ZERO }
    }

    /// Run the constructor of `compiled[i]`.
    fn deploy(&mut self, i: usize, shares: Address, arguments: &[U256]) -> Address {
        let mut code = self.host.nested.compiled[i].creation_code.clone();
        while let Some(placeholder) = code.find("__$") {
            code.replace_range(placeholder..placeholder + 40, &hex(&shares));
        }
        let mut code = unhex(&code);
        code.extend(words(arguments));
        let request = CreateRequest { gas: AMPLE_GAS, caller: USER, value: U256::ZERO, init_code: &code, salt: None };
        let (result, created) = Contracts::create(&mut self.host, &request);
        created.unwrap_or_else(|| panic!("{result:?}"))
    }

    fn request<'a>(&self, address: Address, input: &'a [u8], gas: u64) -> CallRequest<'a> {
        let (kind, value) = (CallKind::Call, self.value);
        CallRequest { kind, gas, code_address: address, address, caller: USER, value, input, is_static: false }
    }

    /// Call a contract on a copy of the state. Bit i of `native`: whether deployments of `compiled[i]` run natively.
    fn run(&self, native: u32, address: Address, input: &[u8], gas: u64) -> (CallResult, State) {
        let mut host = self.host.clone();
        host.nested.native = native;
        let result = Contracts::call(&mut host, &self.request(address, input, gas));
        let journal = host.revm.journal();
        let touched = journal.state.iter().filter(|(_, account)| account.is_touched());
        let accounts = touched.map(|(&address, account)| {
            let changed = account.storage.iter().filter(|(_, slot)| slot.is_changed());
            let storage = changed.map(|(&key, slot)| (key, slot.present_value)).collect();
            let info = &account.info;
            (address.into(), (info.balance, info.nonce, info.code_hash, account.is_selfdestructed(), storage))
        });
        (result, State { accounts: accounts.collect(), logs: journal.logs().to_vec() })
    }

    /// Compare all mixes of native and interpreted contracts.
    #[track_caller]
    fn check(&self, address: Address, input: &[u8], gas: u64) -> CallResult {
        let expected = self.run(0, address, input, gas);
        for native in 1..1 << self.host.nested.compiled.len() {
            let found = self.run(native, address, input, gas);
            assert_eq!(found, expected, "native: {native:#b}, input {}, {gas} gas", hex(input));
        }
        expected.0
    }

    /// Also compare with the gas that is just enough, one less, and `samples` lower limits. Returns the result with
    /// ample gas.
    #[track_caller]
    fn check_gas(&self, random: &mut Random, samples: usize, address: Address, input: &[u8]) -> CallResult {
        let gas = 10_000_000;
        let result = self.check(address, input, gas);
        let used = gas - result.gas_left;
        self.check(address, input, used);
        self.check(address, input, used - 1);
        (0..samples).for_each(|_| _ = self.check(address, input, random.below(used as usize) as u64));
        result
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn unhex(s: &str) -> Vec<u8> {
    (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect()
}

fn words(words: &[U256]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_be_bytes::<32>()).collect()
}

fn word(address: Address) -> U256 {
    U256::from_be_slice(&address)
}

fn input(signature: &str, arguments: &[U256]) -> Vec<u8> {
    [&keccak256(signature)[..4], &words(arguments)].concat()
}

/// Run a test for each compiler, on threads with enough native stack for the interpreter to nest calls.
fn for_each_compiler(test: impl Fn((&str, u32)) + Sync) {
    std::thread::scope(|scope| {
        for &compiler in COMPILERS {
            let test = &test;
            std::thread::Builder::new().stack_size(1 << 30).spawn_scoped(scope, move || test(compiler)).unwrap();
        }
    });
}

/// Immutables, a linked library, storage, events, try and catch, and contracts created by a contract.
#[test]
fn contracts_that_call_each_other() {
    for_each_compiler(|compiler| {
        let compiled = compile_contracts(compiler, &["Shares", "Token", "Vault", "Factory"]);
        let mut world = World::new(&compiled, 1 << 20);
        let shares = world.deploy(0, [0; 20], &[]);
        let token = world.deploy(1, shares, &[]);
        let vaults = [2, 3].map(|rate| world.deploy(2, shares, &[word(token), E18 * U256::from(rate)]));
        let factory = world.deploy(3, shares, &[]);
        let mint = input("mint(address,uint256)", &[word(USER), U256::from(1000)]);
        let request = world.request(token, &mint, AMPLE_GAS);
        let minted = Contracts::call(&mut world.host, &request);
        assert_eq!(minted.outcome, Outcome::Success);
        let mut random = Random(1);

        // Both share the native code, but not the immutables.
        for (vault, rate) in vaults.into_iter().zip([2, 3]) {
            let mut check = |signature, arguments: &[u64]| {
                let arguments: Vec<_> = arguments.iter().map(|&a| U256::from(a)).collect();
                world.check_gas(&mut random, 20, vault, &input(signature, &arguments))
            };
            let rate = U256::from(rate);
            assert_eq!(check("rates()", &[]).output, words(&[E18 * rate, E18 * rate]));
            assert_eq!(check("deposit(uint256)", &[500]).output, words(&[U256::from(500) * rate]));
            assert_eq!(check("deposit(uint256)", &[5000]).outcome, Outcome::Revert);
        }

        world.value = U256::from(5);
        let mut minted = |rate, salt, amount| {
            let arguments = [word(token), rate, U256::from(salt), U256::from(amount)];
            let input = input("openAndUse(address,uint256,uint256,uint256)", &arguments);
            let result = world.check_gas(&mut random, 15, factory, &input);
            assert_eq!(result.outcome, Outcome::Success);
            U256::from_be_slice(&result.output)
        };
        let rate = E18 * U256::from(2);
        for salt in 0..2 {
            assert_eq!(minted(rate, salt, 500), U256::from(1000));
            assert_eq!(minted(rate, salt, 7), U256::from("the token refused".len()));
            // The token panics, the balance is too low, and the library overflows.
            assert_eq!(
                [minted(rate, salt, 8), minted(rate, salt, 5000), minted(U256::MAX, salt, 500)],
                [U256::ZERO; 3]
            );
        }
    });
}

/// Programs made without anything that solc reported, one artifact for each template.
#[test]
fn deployed_code_is_enough() {
    for_each_compiler(|compiler| {
        let compiled = compile_contracts(compiler, &["Shares", "Token", "Vault"]);
        let mut world = World::new(&compiled, 1 << 20);
        let shares = world.deploy(0, [0; 20], &[]);
        let token = world.deploy(1, shares, &[]);
        let vaults = [2, 3].map(|rate| world.deploy(2, shares, &[word(token), E18 * U256::from(rate)]));
        let mut artifacts: HashMap<[u8; 32], Artifact<TestHost>> = HashMap::new();
        for (i, address) in [(0, shares), (1, token), (2, vaults[0]), (2, vaults[1])] {
            let account = world.host.revm.journal_mut().load_account_with_code(address.into()).unwrap().data;
            let (hash, code) = (account.info.code_hash, account.info.code.clone().unwrap().original_bytes());
            let make = || Artifact::from_deployed(&code, &Options::default()).unwrap();
            let program = artifacts.entry(template_key(&code)).or_insert_with(make).bind(&code).unwrap();
            world.host.nested.programs.insert(hash, (i, Rc::new(program)));
        }
        assert_eq!(artifacts.len(), 3);

        let mint = input("mint(address,uint256)", &[word(USER), U256::from(1000)]);
        let request = world.request(token, &mint, AMPLE_GAS);
        assert_eq!(Contracts::call(&mut world.host, &request).outcome, Outcome::Success);
        let mut random = Random(1);
        for (vault, rate) in vaults.into_iter().zip([2, 3].map(U256::from)) {
            let rates = world.check_gas(&mut random, 20, vault, &input("rates()", &[]));
            assert_eq!(rates.output, words(&[E18 * rate, E18 * rate]));
            let deposit = |amount| input("deposit(uint256)", &[U256::from(amount)]);
            let shares = world.check_gas(&mut random, 20, vault, &deposit(500));
            assert_eq!(shares.output, words(&[U256::from(500) * rate]));
            assert_eq!(world.check_gas(&mut random, 20, vault, &deposit(5000)).outcome, Outcome::Revert);
        }
    });
}

#[test]
fn computations_on_random_arguments() {
    for_each_compiler(|compiler| {
        let mut world = World::new(&compile_contracts(compiler, &["Pure"]), 1 << 20);
        let contract = world.deploy(0, [0; 20], &[]);
        let mut random = Random(1);
        for (signature, parameters) in [
            ("mulDiv(uint256,uint256,uint256)", 3),
            ("checkedArithmetic(int256,int256,uint8)", 3),
            ("power(uint256,uint256)", 2),
            ("bits(uint256,uint256)", 2),
            ("sort(uint256,uint256)", 2),
            ("structs(uint128,int64,bool,uint256)", 4),
            ("kinds(uint8,uint256)", 2),
            ("applyTwice(uint256,uint256)", 2),
            // The offset and the length of `data`, then what it encodes.
            ("decode(bytes)", 6),
        ] {
            let mut succeeded = 0;
            for _ in 0..200 {
                let mut arguments: Vec<U256> = match signature {
                    "decode(bytes)" => [32, 128, 9, 64, 32, 5].map(U256::from).to_vec(),
                    _ => (0..parameters).map(|_| argument(&mut random)).collect(),
                };
                if signature == "decode(bytes)" && random.one_in(2) {
                    arguments[random.below(parameters)] = argument(&mut random);
                }
                let mut input = input(signature, &arguments);
                if random.one_in(20) {
                    input.truncate(random.below(input.len()));
                }
                let result = world.check_gas(&mut random, 2, contract, &input);
                succeeded += (result.outcome == Outcome::Success) as usize;
            }
            assert!(succeeded > 10, "{signature}: {succeeded}");
        }
    });
}

/// Often one that fits a narrow type.
fn argument(random: &mut Random) -> U256 {
    match random.below(3) {
        0 => U256::from(random.below(3)),
        1 => U256::from(random.below(300)),
        _ => random.word(),
    }
}

/// The functions of `Recursion`, and how deep to go for more than a small native stack holds.
const RECURSIONS: [(&str, u64); 4] =
    [("sum(uint256)", 300), ("endless(uint256)", 20_000), ("flat(uint256)", 20_000), ("nested(uint256)", 1000)];

#[test]
fn recursion_up_to_the_evms_limits() {
    for_each_compiler(|compiler| {
        let mut world = World::new(&compile_contracts(compiler, &["Recursion"]), 1 << 20);
        let contract = world.deploy(0, [0; 20], &[]);
        let mut random = Random(1);
        for (signature, deep) in RECURSIONS {
            let input = |n| input(signature, &[U256::from(n)]);
            (0..4).for_each(|n| _ = world.check_gas(&mut random, 50, contract, &input(n)));
            // Somewhere on the way, the EVM stack is full, or calls are nested too deep.
            (4..1040).step_by(3).for_each(|n| _ = world.check(contract, &input(n), AMPLE_GAS));
            world.check(contract, &input(deep), AMPLE_GAS);
        }
        let too_deep = |signature| world.check(contract, &input(signature, &[U256::from(1040)]), AMPLE_GAS).outcome;
        assert_eq!([too_deep("sum(uint256)"), too_deep("nested(uint256)")], [Outcome::Halt, Outcome::Revert]);
    });
}

/// An overflow would end the process.
#[test]
fn recursion_on_native_stacks_of_any_size() {
    for &compiler in COMPILERS {
        let compiled = compile_contracts(compiler, &["Recursion"]);
        let run_all = |native_stack: usize, native: u32| {
            let run_all = || {
                let mut world = World::new(&compiled, 1 << 20);
                let contract = world.deploy(0, [0; 20], &[]);
                RECURSIONS
                    .map(|(signature, n)| world.run(native, contract, &input(signature, &[U256::from(n)]), AMPLE_GAS).0)
            };
            let thread = std::thread::Builder::new().stack_size(native_stack);
            std::thread::scope(|scope| thread.spawn_scoped(scope, run_all).unwrap().join().unwrap())
        };
        let expected = run_all(1 << 30, 0);
        let mut refused = [0; RECURSIONS.len()];
        for kib in [200, 300, 400, 600, 1000, 2000, 4000, 1 << 20] {
            for (i, result) in run_all(kib << 10, 1).into_iter().enumerate() {
                match result.outcome {
                    Outcome::InternalError => refused[i] += 1,
                    _ => assert_eq!(result, expected[i], "{:?}, {compiler:?}, {kib} KiB", RECURSIONS[i]),
                }
            }
        }
        assert!(refused.iter().all(|sizes| (1..8).contains(sizes)), "{refused:?}");
    }
}

#[test]
fn a_full_region_for_evm_memory_aborts_everything() {
    for_each_compiler(|compiler| {
        let mut world = World::new(&compile_contracts(compiler, &["Recursion"]), 20_000);
        let contract = world.deploy(0, [0; 20], &[]);
        let run = |n| world.run(1, contract, &input("nested(uint256)", &[U256::from(n)]), AMPLE_GAS).0.outcome;
        assert_eq!([run(10), run(1000), run(10)], [Outcome::Success, Outcome::OutOfMemory, Outcome::Success]);
    });
}

#[test]
fn a_panic_of_the_host_ends_all_nested_calls() {
    // Too small for the last run, unless the calls that the panic ended have left the region.
    let mut world = World::new(&compile_contracts(COMPILERS[0], &["Recursion"]), 12_000);
    let contract = world.deploy(0, [0; 20], &[]);
    let input = input("nested(uint256)", &[U256::from(30)]);
    let expected = world.check(contract, &input, AMPLE_GAS);
    world.host.nested.panic_at_depth = 30;
    let run = std::panic::AssertUnwindSafe(|| world.run(1, contract, &input, AMPLE_GAS));
    let panic = std::panic::catch_unwind(run).unwrap_err();
    assert!(panic.downcast::<String>().unwrap().contains("a failure of the host"));
    world.host.nested.panic_at_depth = usize::MAX;
    assert_eq!(world.check(contract, &input, AMPLE_GAS), expected);
}
