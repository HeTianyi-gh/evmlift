//! Runs random programs natively and in `revm`, which must agree on everything a caller can observe.
//!
//! The environment variables `SEED` and `PROGRAMS` select other programs and more of them.

use evmlift::analysis::CallGraph;
use evmlift::codegen::compile_and_inspect;
use evmlift::helpers::{Ctx, Status};
use evmlift::host::*;
use evmlift::lift::{Code, lift};
use evmlift::opcode::PUSH32;
use evmlift::{DeployValue, EvmMemory, FunctionInfo, OptLevel, Options, Spec};
use revm::bytecode::Bytecode;
use revm::context::result::EVMError;
use revm::context::{BlockEnv, CfgEnv, ContextTr, JournalTr, TxEnv};
use revm::context_interface::host::Host as RevmHost;
use revm::database::InMemoryDB;
use revm::handler::{EthFrame, FrameResult};
use revm::interpreter::instructions::{gas_table_spec, instruction_table};
use revm::interpreter::interpreter::{EthInterpreter, ExtBytecode};
use revm::interpreter::{
    CallInput, CallOutcome, CallScheme, CreateOutcome, CreateScheme, FrameInput, Gas, InputsImpl, InstructionResult,
    Interpreter, InterpreterAction, InterpreterResult, SharedMemory,
};
use revm::primitives::hardfork::SpecId;
use revm::primitives::{BLOCK_HASH_HISTORY, Log};
use revm::state::AccountInfo;
use revm::{Context, MainContext};
use ruint::aliases::U256;
use std::convert::Infallible;
use std::hash::{DefaultHasher, Hash, Hasher};

// `test_utils.rs` belongs to the crate, and names these two as `crate::lift` and `crate::opcode`.
use evmlift::{lift, opcode};
#[allow(dead_code)] // the unit tests use the rest
#[path = "../src/test_utils.rs"]
mod test_utils;
use test_utils::{asm, check_optimized, function};

const ADDRESS: Address = *b"address of the tests";
const CALLER: Address = *b"caller of all tests.";
/// Programs only name these accounts. Of the last one, `new_revm` creates nothing.
const ACCOUNTS: [Address; 5] =
    [ADDRESS, *b"account with code...", *b"account that delegat", *b"account with balance", *b"account that is new."];
const VALUE: U256 = U256::from_limbs([1, 2, 3, 4]);
/// Programs only use the storage slots below this.
const STORAGE_SLOTS: usize = 6;

/// SplitMix64.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let z = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    fn one_in(&mut self, n: usize) -> bool {
        self.below(n) == 0
    }

    fn pick<T: Copy>(&mut self, from: &[T]) -> T {
        from[self.below(from.len())]
    }

    /// Often one at which carries, signs or limits change something.
    fn word(&mut self) -> U256 {
        let small = U256::from(self.below(300));
        match self.below(4) {
            0 => small,
            1 => !small,
            _ => U256::from_limbs(std::array::from_fn(|_| {
                let any = self.next();
                self.pick(&[0, 1, u64::MAX, 1 << 63, any])
            })),
        }
    }
}

/// Instructions with one result, and how many operands they take.
const OPERATIONS: [(&str, usize); 47] = [
    ("ADD", 2),
    ("MUL", 2),
    ("SUB", 2),
    ("DIV", 2),
    ("SDIV", 2),
    ("MOD", 2),
    ("SMOD", 2),
    ("ADDMOD", 3),
    ("MULMOD", 3),
    ("EXP", 2),
    ("SIGNEXTEND", 2),
    ("LT", 2),
    ("GT", 2),
    ("SLT", 2),
    ("SGT", 2),
    ("EQ", 2),
    ("ISZERO", 1),
    ("AND", 2),
    ("OR", 2),
    ("XOR", 2),
    ("NOT", 1),
    ("BYTE", 2),
    ("CLZ", 1),
    ("SHL", 2),
    ("SHR", 2),
    ("SAR", 2),
    ("CALLDATALOAD", 1),
    ("PC", 0),
    ("GAS", 0),
    ("MSIZE", 0),
    ("ADDRESS", 0),
    ("ORIGIN", 0),
    ("CALLER", 0),
    ("CALLVALUE", 0),
    ("CALLDATASIZE", 0),
    ("CODESIZE", 0),
    ("GASPRICE", 0),
    ("COINBASE", 0),
    ("TIMESTAMP", 0),
    ("NUMBER", 0),
    ("PREVRANDAO", 0),
    ("GASLIMIT", 0),
    ("CHAINID", 0),
    ("BASEFEE", 0),
    ("BLOBBASEFEE", 0),
    ("SELFBALANCE", 0),
    ("RETURNDATASIZE", 0),
];

/// Writes a program that follows solc's conventions for internal functions.
struct Writer<'r> {
    random: &'r mut Random,
    spec: Spec,
    is_static: bool,
    src: String,
    /// Parameters and results of the functions, which are called f0, f1 and so on.
    functions: Vec<(usize, usize)>,
    labels: usize,
    /// EVM stack slots with data in the current frame, the return address not included.
    height: usize,
}

impl Writer<'_> {
    fn write(&mut self, instructions: &str) {
        self.src += instructions;
        self.src += " ";
    }

    fn label(&mut self) -> String {
        self.labels += 1;
        format!("l{}", self.labels)
    }

    fn push_word(&mut self) {
        let word = self.random.word();
        self.write(&format!("0x{word:x}"));
        self.height += 1;
    }

    /// Leaves `height` slots with data, so that two ways to a block agree.
    fn adjust_height(&mut self, height: usize) {
        while self.height > height {
            self.write("POP");
            self.height -= 1;
        }
        while self.height < height {
            self.push_word();
        }
    }

    /// Mostly within the EVM memory that the gas can pay for. Does not count in `height`.
    fn push_offset(&mut self) {
        match self.random.below(60) {
            0 => {
                let word = self.random.word();
                self.write(&format!("0x{word:x}"));
            }
            1..25 if self.height > 0 => self.write("DUP1 0x1ff AND"),
            _ => {
                let offset = self.random.below(300);
                self.write(&format!("0x{offset:x}"));
            }
        }
    }

    /// An operand that does not count in `height`.
    fn push_operand(&mut self, operand: U256) {
        self.write(&format!("0x{operand:x}"));
    }

    fn push_account(&mut self) {
        let mut word = [0; 32];
        // The upper bytes mean nothing.
        word[0] = self.random.pick(&[0, 1]);
        word[12..].copy_from_slice(&self.random.pick(&ACCOUNTS));
        self.push_operand(U256::from_be_bytes(word));
    }

    /// Leaves the offset on top of the length.
    fn push_range(&mut self) {
        let len = self.random.pick(&[0, 1, 32, 33, 70]);
        self.push_operand(U256::from(len));
        self.push_offset();
    }

    fn copy(&mut self) {
        let instruction =
            self.random.pick(&["CALLDATACOPY", "CODECOPY", "EXTCODECOPY", "RETURNDATACOPY", "RETURNDATACOPY", "MCOPY"]);
        if instruction == "RETURNDATACOPY" && !self.random.one_in(20) {
            // Beyond the return data, it would halt. This copies all of it, or half of it from the middle.
            let range = self.random.pick(&["RETURNDATASIZE 0x0", "RETURNDATASIZE 0x1 SHR DUP1"]);
            self.write(range);
        } else {
            self.push_range();
        }
        self.push_offset();
        if instruction == "EXTCODECOPY" {
            self.push_account();
        }
        self.write(instruction);
    }

    /// In a static call, a change of state halts.
    fn may_change_state(&mut self) -> bool {
        !self.is_static || self.random.one_in(30)
    }

    fn log(&mut self) {
        let topics = self.random.below(5);
        for _ in 0..topics {
            let topic = self.random.word();
            self.push_operand(topic);
        }
        self.push_range();
        self.write(&format!("LOG{topics}"));
    }

    fn call_contract(&mut self) {
        let instruction = self.random.pick(&["CALL", "CALL", "CALLCODE", "DELEGATECALL", "STATICCALL"]);
        self.push_range();
        self.push_range();
        if instruction.starts_with("CALL") {
            let value = if self.may_change_state() { self.random.pick(&[U256::ZERO, VALUE]) } else { U256::ZERO };
            self.push_operand(value);
        }
        self.push_account();
        let gas = self.random.pick(&[U256::ZERO, U256::from(5000), U256::MAX]);
        self.push_operand(gas);
        self.write(instruction);
        self.height += 1;
    }

    fn create_contract(&mut self) {
        let (instruction, value) = (self.random.pick(&["CREATE", "CREATE2"]), self.random.word());
        if instruction == "CREATE2" {
            let salt = self.random.word();
            self.push_operand(salt);
        }
        self.push_range();
        self.push_operand(value);
        self.write(instruction);
        self.height += 1;
    }

    /// An instruction that asks the host about an account, a block or a blob.
    fn look_up(&mut self) {
        let instruction = self.random.pick(&["BALANCE", "EXTCODESIZE", "EXTCODEHASH", "BLOCKHASH", "BLOBHASH"]);
        match instruction {
            "BLOCKHASH" => {
                let blocks_ago = self.random.pick(&[0, 1, BLOCK_HASH_HISTORY, BLOCK_HASH_HISTORY + 1]);
                self.push_operand(U256::from(BLOCK_NUMBER - blocks_ago));
            }
            "BLOBHASH" => {
                let index = self.random.below(4);
                self.push_operand(U256::from(index));
            }
            _ => self.push_account(),
        }
        self.write(instruction);
        self.height += 1;
    }

    fn end_contract(&mut self) {
        let len = self.random.below(70);
        match self.random.below(17) {
            0 => self.write("INVALID"),
            1..5 => self.write("STOP"),
            5 if self.may_change_state() => {
                self.push_account();
                self.write("SELFDESTRUCT");
            }
            n => {
                self.write(&format!("0x{len:x}"));
                self.height += 1;
                self.push_offset();
                self.height -= 1;
                self.write(if n % 2 == 0 { "RETURN" } else { "REVERT" });
            }
        }
    }

    /// `current` is the function that the statements are in. `depth` counts the branches and loops around them.
    fn statements(&mut self, n: usize, current: Option<usize>, depth: usize) {
        for _ in 0..n {
            match self.random.below(if depth < 3 { 32 } else { 25 }) {
                0..3 => self.push_word(),
                3 | 4 if self.height > 0 => {
                    let n = 1 + self.random.below(self.height.min(16));
                    self.write(&format!("DUP{n}"));
                    self.height += 1;
                }
                5 | 6 if self.height > 1 => {
                    let n = 1 + self.random.below((self.height - 1).min(16));
                    self.write(&format!("SWAP{n}"));
                }
                7..12 => {
                    let (instruction, operands) = self.random.pick(&OPERATIONS);
                    let exists = instruction != "CLZ" || self.spec == Spec::Osaka;
                    if exists && operands <= self.height {
                        self.write(instruction);
                        self.height = self.height - operands + 1;
                    }
                }
                12 => {
                    let slot = self.random.below(STORAGE_SLOTS);
                    let instruction = self.random.pick(&["SLOAD", "TLOAD"]);
                    self.write(&format!("0x{slot} {instruction}"));
                    self.height += 1;
                }
                13 if self.height > 0 && self.may_change_state() => {
                    let slot = self.random.below(STORAGE_SLOTS);
                    let instruction = self.random.pick(&["SSTORE", "TSTORE"]);
                    self.write(&format!("0x{slot} {instruction}"));
                    self.height -= 1;
                }
                14 => {
                    self.push_offset();
                    let instruction = self.random.pick(&["MLOAD", "CALLDATALOAD"]);
                    self.write(instruction);
                    self.height += 1;
                }
                15 | 16 if self.height > 0 => {
                    self.push_offset();
                    let instruction = self.random.pick(&["MSTORE", "MSTORE8"]);
                    self.write(instruction);
                    self.height -= 1;
                }
                17 => {
                    self.push_range();
                    self.write("KECCAK256");
                    self.height += 1;
                }
                18 | 19 => self.copy(),
                20 if self.may_change_state() => self.log(),
                21 | 22 => self.look_up(),
                23 => self.call_contract(),
                24 if self.random.one_in(3) && self.may_change_state() => self.create_contract(),
                25 | 26 if self.height > 0 => self.branch(current, depth),
                27 => self.repeat(current, depth),
                28 if self.height > 0 => self.shared_block(current, depth),
                29..32 => self.call(current),
                _ => {}
            }
        }
    }

    fn some_statements(&mut self, current: Option<usize>, depth: usize) {
        let n = self.random.below(5);
        self.statements(n, current, depth + 1);
    }

    fn branch(&mut self, current: Option<usize>, depth: usize) {
        let (other, join) = (self.label(), self.label());
        self.write(&format!("@{other} JUMPI"));
        self.height -= 1;
        let before = self.height;
        self.some_statements(current, depth);
        let after = self.random.below(self.height + 3).min(before + 2);
        self.adjust_height(after);
        if self.random.one_in(4) {
            self.end_contract();
        } else {
            self.write(&format!("@{join} JUMP"));
        }
        self.write(&format!("{other}:"));
        self.height = before;
        self.some_statements(current, depth);
        self.adjust_height(after);
        self.write(&format!("{join}:"));
    }

    fn repeat(&mut self, current: Option<usize>, depth: usize) {
        let (start, rounds) = (self.label(), 1 + self.random.below(6));
        self.write(&format!("0x{rounds} {start}:"));
        self.height += 1;
        let before = self.height;
        self.some_statements(current, depth);
        // The rounds left are in the topmost slot again, unless the statements have moved something else there. Then
        // the gas ends the loop.
        self.adjust_height(before);
        self.write(&format!("0x1 SWAP1 SUB DUP1 @{start} JUMPI"));
    }

    /// A block that is reached by a jump with one value, and in another way with another.
    fn shared_block(&mut self, current: Option<usize>, depth: usize) {
        let (shared, other, join) = (self.label(), self.label(), self.label());
        self.push_word();
        self.write(&format!("CALLDATASIZE DUP3 LT @{shared} JUMPI POP"));
        self.height -= 1;
        self.push_word();
        self.write(&format!("0x0 SLOAD @{other} JUMPI {shared}:"));
        let before = self.height;
        self.some_statements(current, depth);
        self.adjust_height(before);
        self.write(&format!("@{join} JUMP {other}:"));
        self.some_statements(current, depth);
        self.adjust_height(before);
        self.write(&format!("{join}:"));
    }

    fn call(&mut self, current: Option<usize>) {
        // Mostly functions further on, because recursion often only ends when the gas does.
        let next = current.map_or(0, |f| f + 1);
        let callee = if self.random.one_in(12) { self.random.below(6) } else { next + self.random.below(3) };
        let Some(&(params, results)) = self.functions.get(callee) else { return };
        let back = self.label();
        self.write(&format!("@{back}"));
        let before = self.height;
        self.height = 0;
        self.adjust_height(params);
        self.write(&format!("@f{callee} JUMP {back}:"));
        self.height = before + results;
    }

    fn function(&mut self, f: usize) {
        let (params, results) = self.functions[f];
        self.write(&format!("f{f}:"));
        self.height = params;
        let n = self.random.below(12);
        self.statements(n, Some(f), 0);
        let same_results = |&callee: &usize| self.functions[callee].1 == results;
        let tail_callee = (f + 1..self.functions.len()).find(same_results);
        match (self.random.below(8), tail_callee) {
            (0, _) => self.end_contract(),
            (1..4, Some(callee)) => {
                self.adjust_height(self.functions[callee].0);
                self.write(&format!("@f{callee} JUMP"));
            }
            _ => {
                self.adjust_height(results);
                if results > 0 {
                    // The return address changes places with the first result, which ends up on top.
                    self.write(&format!("SWAP{results}"));
                }
                self.write("JUMP");
            }
        }
    }
}

/// `unused` EVM stack slots are filled first.
fn write_program(random: &mut Random, spec: Spec, is_static: bool, unused: usize) -> (String, Vec<(usize, usize)>) {
    let functions: Vec<_> = (0..random.below(6)).map(|_| (random.below(6), random.below(6))).collect();
    let src = "PUSH0 ".repeat(unused);
    let mut w = Writer { random, spec, is_static, src, functions, labels: 0, height: 0 };
    let n = 1 + w.random.below(20);
    w.statements(n, None, 0);
    w.end_contract();
    (0..w.functions.len()).for_each(|f| w.function(f));
    (w.src, w.functions)
}

#[derive(Debug, PartialEq)]
enum End {
    Success { gas_left: u64, output: Vec<u8>, refund: i64, state: State },
    Revert { gas_left: u64, output: Vec<u8> },
    Halt,
}

#[derive(Debug, PartialEq)]
struct State {
    storage: [U256; STORAGE_SLOTS],
    transient_storage: [U256; STORAGE_SLOTS],
    balances: [U256; ACCOUNTS.len()],
    logs: Vec<Log>,
}

/// Calls and creations so far, as text.
type Requests = Vec<String>;

/// Stands for running a call or a creation. The result depends on everything in the request.
fn answer(requests: &mut Requests, request: String, gas: u64) -> CallResult {
    let mut hasher = DefaultHasher::new();
    request.hash(&mut hasher);
    requests.push(request);
    let mut random = Random(hasher.finish());
    let outcome = random.pick(&[Outcome::Success, Outcome::Success, Outcome::Success, Outcome::Revert, Outcome::Halt]);
    if outcome == Outcome::Halt {
        return CallResult { outcome, gas_left: 0, refund: 0, output: Vec::new() };
    }
    let output = (0..random.below(80)).map(|_| random.next() as u8).collect();
    // Using more would soon end most programs.
    let used = random.next() % (gas.min(10_000) + 1);
    CallResult { outcome, gas_left: gas - used, refund: random.below(5000) as i64, output }
}

const CREATED: Address = *b"address of creations";

const BLOCK_NUMBER: u64 = 0x1111;

type Revm = Context<BlockEnv, TxEnv, CfgEnv, InMemoryDB>;

fn new_revm(spec: Spec, storage: &[U256; STORAGE_SLOTS]) -> Revm {
    let mut db = InMemoryDB::default();
    let codes = [
        Bytecode::new_raw(b"code of the tests".to_vec().into()),
        Bytecode::new_raw(b"other code".to_vec().into()),
        Bytecode::new_eip7702(ACCOUNTS[1].into()),
        Bytecode::new(),
    ];
    for (i, code) in codes.into_iter().enumerate() {
        let info = AccountInfo { balance: U256::from(1000 * i), nonce: 1, ..Default::default() }.with_code(code);
        db.insert_account_info(ACCOUNTS[i].into(), info);
    }
    for (slot, value) in storage.iter().enumerate() {
        db.insert_account_storage(ADDRESS.into(), U256::from(slot), *value).unwrap();
    }
    let block = BlockEnv {
        number: U256::from(BLOCK_NUMBER),
        beneficiary: (*b"beneficiary of block").into(),
        timestamp: U256::from(0x2222),
        gas_limit: 0x3333,
        basefee: 0x44,
        prevrandao: Some([0x55; 32].into()),
        ..Default::default()
    };
    let cfg = CfgEnv::new_with_spec(spec_id(spec)).with_chain_id(0x7777);
    let tx = TxEnv {
        caller: (*b"origin of all calls.").into(),
        tx_type: 3, // the only one with blobs
        gas_price: 0x6666,
        blob_hashes: vec![[0x88; 32].into(), [0x99; 32].into()],
        ..Default::default()
    };
    let mut revm = Context::mainnet().with_db(db).with_block(block).with_tx(tx).with_cfg(cfg);
    revm.journal_mut().set_spec_id(spec_id(spec));
    revm.journal_mut().load_account(ADDRESS.into()).unwrap();
    revm
}

fn spec_id(spec: Spec) -> SpecId {
    match spec {
        Spec::Cancun => SpecId::CANCUN,
        Spec::Prague => SpecId::PRAGUE,
        Spec::Osaka => SpecId::OSAKA,
    }
}

fn state_of(revm: &mut Revm) -> State {
    let slots: [U256; STORAGE_SLOTS] = std::array::from_fn(U256::from);
    State {
        storage: slots.map(|slot| revm.journal_mut().sload(ADDRESS.into(), slot).unwrap().data),
        transient_storage: slots.map(|slot| revm.journal_mut().tload(ADDRESS.into(), slot)),
        balances: ACCOUNTS.map(|account| RevmHost::balance(revm, account.into()).unwrap().data),
        logs: revm.journal().logs().to_vec(),
    }
}

struct HostOverRevm {
    revm: Revm,
    requests: Requests,
}

impl Host for HostOverRevm {
    fn sload(&mut self, address: &Address, key: U256) -> Option<(U256, bool)> {
        RevmHost::sload(&mut self.revm, address.into(), key).map(|s| (s.data, s.is_cold))
    }
    fn sstore(&mut self, address: &Address, key: U256, value: U256) -> Option<Stored> {
        let s = RevmHost::sstore(&mut self.revm, address.into(), key, value)?;
        Some(Stored { original: s.original_value, previous: s.present_value, is_cold: s.is_cold })
    }
    fn tload(&mut self, address: &Address, key: U256) -> U256 {
        RevmHost::tload(&mut self.revm, address.into(), key)
    }
    fn tstore(&mut self, address: &Address, key: U256, value: U256) {
        RevmHost::tstore(&mut self.revm, address.into(), key, value)
    }
    fn log(&mut self, address: &Address, topics: &[U256], data: &[u8]) {
        let topics = topics.iter().map(|&topic| topic.into()).collect();
        RevmHost::log(&mut self.revm, Log::new_unchecked(address.into(), topics, data.to_vec().into()));
    }
    fn balance(&mut self, account: &Address) -> Option<(U256, bool)> {
        RevmHost::balance(&mut self.revm, account.into()).map(|b| (b.data, b.is_cold))
    }
    fn code_size(&mut self, account: &Address) -> Option<(u64, bool)> {
        self.revm.load_account_code(account.into()).map(|code| (code.data.len() as u64, code.is_cold))
    }
    fn code_hash(&mut self, account: &Address) -> Option<(U256, bool)> {
        self.revm.load_account_code_hash(account.into()).map(|hash| (hash.data.into(), hash.is_cold))
    }
    fn code_copy(&mut self, account: &Address, offset: u64, to: &mut [u8]) -> Option<()> {
        let code = self.revm.load_account_code(account.into())?.data;
        let from = code.get(offset as usize..).unwrap_or_default();
        let len = from.len().min(to.len());
        to[..len].copy_from_slice(&from[..len]);
        to[len..].fill(0);
        Some(())
    }
    fn block_hash(&mut self, number: U256) -> Option<U256> {
        let blocks_ago = U256::from(BLOCK_NUMBER).checked_sub(number).unwrap_or_default();
        if blocks_ago.is_zero() || blocks_ago > U256::from(BLOCK_HASH_HISTORY) {
            return Some(U256::ZERO);
        }
        RevmHost::block_hash(&mut self.revm, number.to()).map(Into::into)
    }
    fn blob_hash(&mut self, index: U256) -> U256 {
        RevmHost::blob_hash(&self.revm, index.saturating_to()).unwrap_or_default()
    }
    fn call_target(&mut self, code_address: &Address) -> Option<CallTarget> {
        let a = self.revm.load_account_delegated(code_address.into())?;
        Some(CallTarget { is_cold: a.is_cold, is_empty: a.is_empty, delegate_is_cold: a.is_delegate_account_cold })
    }
    fn call(&mut self, request: &CallRequest) -> CallResult {
        answer(&mut self.requests, format!("{request:?}"), request.gas)
    }
    fn create(&mut self, request: &CreateRequest) -> (CallResult, Option<Address>) {
        let result = answer(&mut self.requests, format!("{request:?}"), request.gas);
        let created = (result.outcome == Outcome::Success).then_some(CREATED);
        (result, created)
    }
    fn selfdestruct(&mut self, address: &Address, target: &Address) -> Option<Destroyed> {
        let d = RevmHost::selfdestruct(&mut self.revm, address.into(), target.into(), false).ok()?;
        Some(Destroyed { is_cold: d.is_cold, had_value: d.had_value, target_exists: d.target_exists })
    }
}

fn env(revm: &Revm) -> Env {
    Env {
        origin: revm.caller().into(),
        gas_price: revm.effective_gas_price(),
        coinbase: revm.beneficiary().into(),
        timestamp: revm.timestamp(),
        number: revm.block_number(),
        prevrandao: revm.prevrandao().unwrap(),
        gas_limit: revm.gas_limit(),
        chain_id: revm.chain_id(),
        base_fee: revm.basefee(),
        blob_base_fee: revm.blob_gasprice(),
    }
}

fn run_in_revm(mut revm: Revm, spec: Spec, code: &[u8], input: &[u8], gas: u64, is_static: bool) -> (End, Requests) {
    let inputs = InputsImpl {
        target_address: ADDRESS.into(),
        bytecode_address: None,
        caller_address: CALLER.into(),
        input: CallInput::Bytes(input.to_vec().into()),
        call_value: VALUE,
    };
    let bytecode = ExtBytecode::new(Bytecode::new_raw(code.to_vec().into()));
    let mut frame = EthFrame::<EthInterpreter>::default();
    frame.interpreter = Interpreter::new(SharedMemory::new(), bytecode, inputs, is_static, spec_id(spec), gas);
    let mut requests = Vec::new();
    let result = loop {
        match frame.interpreter.run_plain(&instruction_table(), &gas_table_spec(spec_id(spec)), &mut revm) {
            InterpreterAction::Return(result) => break result,
            InterpreterAction::NewFrame(input) => {
                let result = answer_revm(&frame.interpreter.memory, &mut requests, input);
                // `return_result` ends it again.
                frame.interpreter.memory.new_child_context();
                frame.return_result::<_, EVMError<Infallible>>(&mut revm, result).unwrap();
            }
        }
    };
    let (gas_left, output) = (result.gas.remaining(), result.output.to_vec());
    let end = match result.result {
        InstructionResult::Revert => End::Revert { gas_left, output },
        r if r.is_ok() => End::Success { gas_left, output, refund: result.gas.refunded(), state: state_of(&mut revm) },
        _ => End::Halt,
    };
    (end, requests)
}

fn answer_revm(memory: &SharedMemory, requests: &mut Requests, input: FrameInput) -> FrameResult {
    let interpreter_result = |gas, result: CallResult| {
        let mut left = Gas::new(gas);
        assert!(left.record_regular_cost(gas - result.gas_left));
        left.record_refund(result.refund);
        let status = match result.outcome {
            Outcome::Success => InstructionResult::Return,
            Outcome::Revert => InstructionResult::Revert,
            _ => InstructionResult::OutOfGas,
        };
        InterpreterResult::new(status, result.output.into(), left)
    };
    match input {
        FrameInput::Call(call) => {
            let CallInput::SharedBuffer(range) = call.input.clone() else { panic!("the input is in EVM memory") };
            // An empty range may lie anywhere.
            let input = if range.is_empty() { Vec::new() } else { memory.global_slice_range(range).to_vec() };
            let request = CallRequest {
                kind: match call.scheme {
                    CallScheme::Call => CallKind::Call,
                    CallScheme::CallCode => CallKind::CallCode,
                    CallScheme::DelegateCall => CallKind::DelegateCall,
                    CallScheme::StaticCall => CallKind::StaticCall,
                },
                gas: call.gas_limit,
                code_address: call.bytecode_address.into(),
                address: call.target_address.into(),
                caller: call.caller.into(),
                value: call.value.get(),
                input: &input,
                is_static: call.is_static,
            };
            let result = answer(requests, format!("{request:?}"), request.gas);
            FrameResult::Call(CallOutcome::new(interpreter_result(request.gas, result), call.return_memory_offset))
        }
        FrameInput::Create(create) => {
            let request = CreateRequest {
                gas: create.gas_limit(),
                caller: create.caller().into(),
                value: create.value(),
                init_code: create.init_code(),
                salt: match create.scheme() {
                    CreateScheme::Create2 { salt } => Some(salt),
                    _ => None,
                },
            };
            let result = answer(requests, format!("{request:?}"), request.gas);
            let created = (result.outcome == Outcome::Success).then_some(CREATED.into());
            FrameResult::Create(CreateOutcome::new(interpreter_result(request.gas, result), created))
        }
        FrameInput::Empty => panic!("no request"),
    }
}

#[test]
fn random_programs() {
    let number = |name, default| std::env::var(name).map_or(default, |value| value.parse().unwrap());
    let (seed, programs) = (number("SEED", 1), number("PROGRAMS", 300));
    // Recursion may need more native stack than a test's thread has.
    let compare = move || compare_random_programs(seed, programs);
    std::thread::Builder::new().stack_size(1 << 30).spawn(compare).unwrap().join().unwrap();
}

fn compare_random_programs(seed: u64, programs: u64) {
    let mut random = Random(seed << 32);
    // More than `MOST_GAS` pays for.
    let mut region = vec![0; 1 << 20];
    const MOST_GAS: u64 = 400_000;
    let mut ends = [0; 3];
    let mut nested = 0;
    for program in 0..programs {
        let spec = random.pick(&[Spec::Cancun, Spec::Prague, Spec::Osaka]);
        let opt_level = random.pick(OptLevel::all());
        // Programs with `unused` slots have many blocks at more than a thousand.
        let options = Options { spec, opt_level, max_tracked_evm_stack_slots: 1 << 24 };
        let assemble = |(src, functions): &(String, Vec<(usize, usize)>)| -> (Vec<u8>, Vec<FunctionInfo>) {
            let (code, labels) = asm(src);
            let signature = |(f, &(params, results)): (usize, &(usize, usize))| {
                function(&labels, &format!("f{f}"), params as u16, results as u16)
            };
            (code, functions.iter().enumerate().map(signature).collect())
        };
        let is_static = random.one_in(6);
        let start = random.0;
        let mut written = write_program(&mut random, spec, is_static, 0);
        if random.one_in(6) {
            // Bring the deepest point outside recursion to the EVM stack limit, or one slot below or above.
            let (code, functions) = assemble(&written);
            let depth = CallGraph::new(&lift(&code, &functions, &[], &options).unwrap()).static_evm_stack_depth;
            let unused = (1023 + random.below(3)).saturating_sub(depth as usize);
            written = write_program(&mut Random(start), spec, is_static, unused);
        }
        let (code, functions) = assemble(&written);

        // Some constants become deploy-time values: native code does not know them, and finds them in the table.
        let (mut template, mut sites, mut values) = (code.clone(), Vec::new(), Vec::new());
        for insn in Code::decode(&code, &[]).insns {
            if insn.op == PUSH32 && random.one_in(3) {
                sites.push(DeployValue { id: values.len() as u32, start: insn.pc + 1, len: 32 });
                values.push(U256::from_limbs(insn.imm));
                template[insn.pc as usize + 1..][..32].fill(0);
            }
        }
        let lifted = lift(&template, &functions, &sites, &options).unwrap();
        let native = compile_and_inspect::<HostOverRevm>(&lifted, &options, check_optimized).unwrap();

        // Reading beyond the input would find the ones.
        let mut input = [1; 200];
        let input_len = random.below(100);
        input[..input_len].fill_with(|| random.next() as u8);
        let input = &input[..input_len];
        let storage = std::array::from_fn(|_| if random.one_in(2) { random.word() } else { U256::ZERO });
        let mut run_natively = |gas| {
            let revm = new_revm(spec, &storage);
            let env = env(&revm);
            let mut host = HostOverRevm { revm, requests: Vec::new() };
            let memory = EvmMemory::new(&mut region);
            let mut ctx = Ctx {
                status: Status::Running,
                gas_left: 0,
                host: &mut host,
                memory: memory.start_call(),
                address: ADDRESS,
                caller: CALLER,
                value: VALUE,
                is_static,
                refund: 0,
                env: &env,
                input: input.into(),
                code: code[..].into(),
                deploy_values: values[..].into(),
                returndata: Vec::new(),
                output: 0..0,
            };
            // SAFETY: the thread has plenty of native stack, and `values` has all ids.
            let gas_left = unsafe { native.run(&mut ctx, gas) };
            // SAFETY: the contract has ended.
            let output = unsafe { ctx.memory.bytes() }[ctx.output.clone()].to_vec();
            let (status, refund) = (ctx.status, ctx.refund);
            drop(ctx);
            let end = match status {
                Status::Success => End::Success { gas_left, output, refund, state: state_of(&mut host.revm) },
                Status::Revert => End::Revert { gas_left, output },
                Status::Running | Status::OutOfMemory | Status::InternalError => panic!("{status:?}"),
                _ => End::Halt,
            };
            (end, host.requests)
        };
        let mut check = |gas| {
            let (end, requests) = run_natively(gas);
            let expected = run_in_revm(new_revm(spec, &storage), spec, &code, input, gas, is_static);
            nested += requests.len();
            let end_and_requests = (end, requests);
            assert_eq!(
                end_and_requests, expected,
                "SEED={seed}, program {program}, {options:?}, {gas} gas\n{}",
                written.0
            );
            let (kind, gas_left) = match end_and_requests.0 {
                End::Success { gas_left, .. } => (0, gas_left),
                End::Revert { gas_left, .. } => (1, gas_left),
                End::Halt => (2, 0),
            };
            ends[kind] += 1;
            gas - gas_left
        };
        let used = check(MOST_GAS);
        check(used);
        check(used.saturating_sub(1));
        for _ in 0..2 {
            check(random.below(used as usize + 1) as u64);
        }
    }
    println!("{programs} programs. Runs that succeeded, reverted and halted: {ends:?}. Calls and creations: {nested}");
    // A few programs may well all end the same way.
    assert!(programs < 100 || ends.iter().all(|&runs| runs > programs / 10), "too one-sided to mean much: {ends:?}");
}
