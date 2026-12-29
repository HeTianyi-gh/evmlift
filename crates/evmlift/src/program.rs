//! Compiled contracts, their deployments, and running them.

use crate::codegen::{self, NativeCode};
use crate::helpers::{self, Ctx, Status};
use crate::host::{CallResult, Frame, Host, Outcome};
use crate::lift::{
    DeployValue, FunctionInfo, Issues, Lifted, SOURCE_HASH_KEYS, first_source_hash, lift, lift_deployed,
    push32_operands,
};
use crate::memory::EvmMemory;
use crate::{Options, solc};
use ruint::aliases::U256;
use std::fmt;
use std::ops::Range;
use std::sync::Arc;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// solc could not run, rejected its input, or was not asked for via-IR.
    Solc(String),
    /// Not exactly one compiled contract has the name.
    ContractName { matches: usize },
    /// The verifier rejects the contract. An interpreter can still run it.
    NotLiftable(Issues),
    /// Cranelift failed.
    Codegen(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Error::Solc(message) => write!(f, "solc: {message}"),
            Error::ContractName { matches } => write!(f, "{matches} contracts have this name"),
            Error::NotLiftable(issues) => {
                write!(f, "not liftable")?;
                issues.iter().try_for_each(|(kind, details)| write!(f, "; {kind:?}: {}", details.join(", ")))
            }
            Error::Codegen(message) => write!(f, "code generation: {message}"),
        }
    }
}

impl std::error::Error for Error {}

/// Why deployed code is not a deployment of the contract. Offsets are in bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BindError {
    Length {
        expected: usize,
        found: usize,
    },
    /// Differs outside of deploy-time values and source hashes.
    Byte {
        offset: usize,
    },
    /// Another place holds a different value for the same immutable or library address.
    InconsistentValue {
        offset: usize,
    },
}

impl fmt::Display for BindError {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            BindError::Length { expected, found } => write!(f, "{found} bytes of code instead of {expected}"),
            BindError::Byte { offset } => write!(f, "different code at byte {offset}"),
            BindError::InconsistentValue { offset } => write!(f, "contradictory deploy-time value at byte {offset}"),
        }
    }
}

impl std::error::Error for BindError {}

/// A contract compiled for hosts of type `H`.
pub struct Artifact<H> {
    native: Arc<NativeCode<H>>,
    template: Vec<u8>,
    deploy_values: Vec<DeployValue>,
    source_hashes: Vec<Range<usize>>,
}

/// Run solc on standard JSON input, which must set `viaIR`, and compile the contract called `Name` or `path:Name`.
pub fn compile<H: Host>(solc_input: &str, contract: &str, options: &Options) -> Result<Artifact<H>, Error> {
    let (code, functions, deploy_values) = run_solc(solc_input, contract, options)?;
    Artifact::from_bytecode(&code, &functions, &deploy_values, options)
}

/// The arguments for `from_bytecode`.
type Bytecode = (Vec<u8>, Vec<FunctionInfo>, Vec<DeployValue>);

pub(crate) fn run_solc(solc_input: &str, contract: &str, options: &Options) -> Result<Bytecode, Error> {
    let input = solc::select_outputs(solc_input, contract).map_err(Error::Solc)?;
    let output = solc::run(&options.solc, &input).map_err(Error::Solc)?;
    let all = output.contracts.iter().flat_map(|(path, contracts)| contracts.iter().map(move |(n, c)| (path, n, c)));
    let found: Vec<_> = all.filter(|(path, n, _)| *n == contract || format!("{path}:{n}") == contract).collect();
    let [(_, _, found)] = found[..] else { return Err(Error::ContractName { matches: found.len() }) };
    let object = found.evm.deployed_bytecode.as_ref().ok_or(Error::Solc("no runtime bytecode".into()))?;
    let code = object.code().ok_or(Error::Solc("the bytecode is not hex".into()))?;
    Ok((code, object.functions(), object.deploy_values()))
}

impl<H: Host> Artifact<H> {
    /// Compile runtime bytecode that solc's via-IR pipeline produced earlier. `functions` and `deploy_values` are what
    /// solc reported for it. What `code` holds in place of deploy-time values does not matter.
    pub fn from_bytecode(
        code: &[u8],
        functions: &[FunctionInfo],
        deploy_values: &[DeployValue],
        options: &Options,
    ) -> Result<Artifact<H>, Error> {
        let lifted = lift(code, functions, deploy_values, options).map_err(Error::NotLiftable)?;
        Artifact::new(code, &lifted, deploy_values.to_vec(), options)
    }

    /// Compile deployed bytecode, with nothing else known about it. Every PUSH32 operand before the first source hash
    /// is a deploy-time value, because solc puts immutables there. If the code cannot be lifted that way, none is, and
    /// `bind` only accepts code with the same operands.
    pub fn from_deployed(code: &[u8], options: &Options) -> Result<Artifact<H>, Error> {
        let (lifted, deploy_values) = lift_deployed(code, options).map_err(Error::NotLiftable)?;
        Artifact::new(code, &lifted, deploy_values, options)
    }

    fn new(
        code: &[u8],
        lifted: &Lifted,
        deploy_values: Vec<DeployValue>,
        options: &Options,
    ) -> Result<Artifact<H>, Error> {
        let native = Arc::new(codegen::compile(lifted, options).map_err(Error::Codegen)?);
        // Before the end of the code, a difference could change an instruction or a jump destination. Code that reads
        // itself gets the deployed bytes, not these.
        let (template, source_hashes) = template(code, &deploy_values, lifted.code_end());
        Ok(Artifact { native, template, deploy_values, source_hashes })
    }

    /// Check that `deployed` is runtime code of this contract, and read its deploy-time values. All deployments share
    /// the native code.
    pub fn bind(&self, deployed: &[u8]) -> Result<Program<H>, BindError> {
        if deployed.len() != self.template.len() {
            return Err(BindError::Length { expected: self.template.len(), found: deployed.len() });
        }
        let mut template = deployed.to_vec();
        let mut values = vec![None; self.deploy_values.iter().map(|v| v.id as usize + 1).max().unwrap_or(0)];
        for v in &self.deploy_values {
            let value = U256::from_be_slice(&deployed[site(v)]);
            if *values[v.id as usize].get_or_insert(value) != value {
                return Err(BindError::InconsistentValue { offset: v.start as usize });
            }
            template[site(v)].fill(0);
        }
        self.source_hashes.iter().for_each(|r| template[r.clone()].fill(0));
        if let Some(offset) = (0..template.len()).find(|&i| template[i] != self.template[i]) {
            return Err(BindError::Byte { offset });
        }
        // An id without a place in the code is never read.
        let deploy_values = values.into_iter().map(Option::unwrap_or_default).collect();
        Ok(Program { native: self.native.clone(), code: deployed.to_vec(), deploy_values })
    }

    /// The compiled code, with zeros for deploy-time values and source hashes. `bind` accepts it.
    pub fn template(&self) -> &[u8] {
        &self.template
    }

    /// Keccak-256 of the code with zeros for deploy-time values and source hashes: the same for every deployment. A
    /// cache of artifacts must also distinguish `Options`.
    pub fn template_hash(&self) -> [u8; 32] {
        helpers::keccak(&self.template)
    }
}

fn site(v: &DeployValue) -> Range<usize> {
    v.start as usize..(v.start + v.len) as usize
}

/// A key to find an artifact that `Artifact::from_deployed` made from another deployment, with the same `Options`. Only
/// a hint: `bind` decides. If it refuses, the code needs an artifact of its own, so a key can have several. Deployments
/// that could share get different keys only if something before the metadata looks like the start of a source hash.
pub fn template_key(code: &[u8]) -> [u8; 32] {
    helpers::keccak(&template(code, &push32_operands(code), first_source_hash(code)).0)
}

/// The code with zeros for deploy-time values and source hashes, and the places of the latter: those after `end`, of
/// this contract and of ones it embeds.
fn template(code: &[u8], deploy_values: &[DeployValue], end: usize) -> (Vec<u8>, Vec<Range<usize>>) {
    let mut template = code.to_vec();
    deploy_values.iter().for_each(|v| template[site(v)].fill(0));
    let mut hashes = Vec::new();
    let mut i = end;
    while i < code.len() {
        match SOURCE_HASH_KEYS.iter().find(|key| template[i..].starts_with(key)) {
            Some(key) if i + key.len() + 32 <= code.len() => {
                let hash = i + key.len()..i + key.len() + 32;
                i = hash.end;
                hashes.push(hash);
            }
            _ => i += 1,
        }
    }
    hashes.iter().for_each(|r| template[r.clone()].fill(0));
    (template, hashes)
}

/// A deployment of a contract.
pub struct Program<H> {
    native: Arc<NativeCode<H>>,
    code: Vec<u8>,
    deploy_values: Vec<U256>,
}

impl<H: Host> Program<H> {
    /// Run the contract. The caller has already moved `frame.value`, and undoes all effects unless the outcome is
    /// success.
    ///
    /// A host that runs a nested call this way passes on the same `memory`.
    ///
    /// The outcome is `InternalError` if too little native stack is left, see `Options::host_native_stack`. On the main
    /// thread of a Linux process, how much is left is only an estimate, so an overflow could still abort the process:
    /// use a spawned thread. On Linux and macOS, the native stack of a fiber counts as full.
    ///
    /// # Panics
    /// If the host does. `self` and `memory` stay usable.
    pub fn call(&self, host: &mut H, memory: &EvmMemory, frame: &Frame) -> CallResult {
        let mut ctx = Ctx::new(host, memory.start_call(), &self.code, &self.deploy_values, frame);
        let gas_left = self.native.run(&mut ctx, frame.gas);
        let outcome = match ctx.status {
            Status::Success => Outcome::Success,
            Status::Revert => Outcome::Revert,
            Status::OutOfGas
            | Status::EvmStackOverflow
            | Status::InvalidOpcode
            | Status::StaticViolation
            | Status::ReturnDataOutOfBounds
            | Status::InitCodeTooLarge => Outcome::Halt,
            Status::OutOfMemory => Outcome::OutOfMemory,
            // Native code never returns while it is still running.
            Status::InternalError | Status::Running => Outcome::InternalError,
        };
        if !matches!(outcome, Outcome::Success | Outcome::Revert) {
            return CallResult { outcome, gas_left: 0, refund: 0, output: Vec::new() };
        }
        let output = ctx.output.clone();
        // SAFETY: the contract has ended, and so have the calls nested in it.
        let output = unsafe { ctx.memory.bytes() }[output].to_vec();
        CallResult { outcome, gas_left, refund: ctx.refund, output }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Issue;
    use crate::helpers::tests::{ADDRESS, ANSWER, Mock, mock};
    use crate::host::Env;
    use crate::opcode::{PUSH1, PUSH32};
    use crate::test_utils::{self, asm};

    const CALLER: [u8; 20] = [0xca; 20];

    fn frame(env: &Env) -> Frame<'_> {
        let input = b"input";
        Frame { gas: 100_000, address: ADDRESS, caller: CALLER, value: U256::from(7), input, is_static: false, env }
    }

    fn compile_code(code: &[u8], deploy_values: &[DeployValue]) -> Artifact<Mock> {
        Artifact::from_bytecode(code, &[], deploy_values, &test_utils::options()).unwrap()
    }

    fn run(program: &Program<Mock>, frame: &Frame) -> CallResult {
        program.call(&mut mock(), &EvmMemory::new(&mut [0xff; 4096]), frame)
    }

    /// Returns an immutable and a library address, or with input its own code. The immutable is there twice.
    fn deployment(immutable: [[u8; 32]; 2], library: [u8; 20], source_hash: [u8; 32]) -> Vec<u8> {
        let (mut code, _) = asm(&format!(
            "CALLDATASIZE @own JUMPI 0x{i} PUSH0 MSTORE 0x{a} 0x20 MSTORE 0x{i} POP 0x40 PUSH0 RETURN
            own: CODESIZE PUSH0 PUSH0 CODECOPY CODESIZE PUSH0 RETURN INVALID",
            i = "00".repeat(32),
            a = "00".repeat(20)
        ));
        code.extend(*b"\xa2\x64ipfs\x58\x22\x12\x20");
        code.extend(source_hash);
        code.extend(*b"\x64solc\x43\0\x08\x1e\0\x33");
        for (site, value) in SITES.iter().zip([&immutable[0][..], &library, &immutable[1]]) {
            code[super::site(site)].copy_from_slice(value);
        }
        code
    }

    const SITES: [DeployValue; 3] = [
        DeployValue { id: 0, start: 6, len: 32 },
        DeployValue { id: 1, start: 41, len: 20 },
        DeployValue { id: 0, start: 65, len: 32 },
    ];

    #[test]
    fn one_artifact_serves_every_deployment() {
        let artifact = compile_code(&deployment([[0; 32]; 2], [0; 20], [0; 32]), &SITES);
        let env = &Env::default();
        for x in [0x11, 0x22] {
            let deployed = deployment([[x; 32]; 2], [x + 1; 20], [x + 2; 32]);
            let program = artifact.bind(&deployed).unwrap();
            let values = [&[x; 32][..], &[0; 12], &[x + 1; 20]].concat();
            assert_eq!(run(&program, &Frame { input: b"", ..frame(env) }).output, values);
            assert_eq!(run(&program, &frame(env)).output, deployed);
            let recompiled = compile_code(&deployed, &SITES);
            assert_eq!(recompiled.template_hash(), artifact.template_hash());
            assert!(recompiled.bind(&deployment([[0; 32]; 2], [0; 20], [0; 32])).is_ok());
        }
    }

    #[test]
    fn other_code_does_not_bind() {
        let code = deployment([[1; 32]; 2], [2; 20], [3; 32]);
        let artifact = compile_code(&code, &SITES);
        for other in [&code[1..], &[&code[..], &[0]].concat()] {
            let error = BindError::Length { expected: code.len(), found: other.len() };
            assert_eq!(artifact.bind(other).err(), Some(error));
        }
        for offset in 0..code.len() {
            let mut other = code.clone();
            other[offset] ^= 1;
            let error = artifact.bind(&other).err();
            let is_at = |site: usize| super::site(&SITES[site]).contains(&offset);
            let source_hash = code.len() - 11 - 32..code.len() - 11;
            if is_at(0) || is_at(2) {
                assert_eq!(error, Some(BindError::InconsistentValue { offset: 65 }));
            } else if is_at(1) || source_hash.contains(&offset) {
                assert_eq!(error, None);
            } else {
                assert_eq!(error, Some(BindError::Byte { offset }));
                if let Ok(other) = Artifact::<Mock>::from_bytecode(&other, &[], &SITES, &test_utils::options()) {
                    assert_ne!(other.template_hash(), artifact.template_hash());
                }
            }
        }
    }

    #[test]
    fn source_hashes_before_the_end_of_the_code_must_match() {
        let (mut code, _) = asm("0x2d JUMP");
        code.extend(*b"\x65bzzr1\x58\x20");
        code.extend([0xaa; 34]);
        code.extend([0x5b, 0]); // JUMPDEST STOP
        assert_eq!(code[0x2d], 0x5b);
        let artifact = compile_code(&code, &[]);
        code[20] = 0xab;
        assert_eq!(artifact.bind(&code).err(), Some(BindError::Byte { offset: 20 }));
    }

    #[test]
    fn a_deploy_time_value_is_not_part_of_a_source_hash() {
        // In the data after the code, a value that looks like the start of a source hash.
        let code = [&[0][..], b"\x65bzzr1\x58\x20", &[1; 32]].concat();
        let site = [DeployValue { id: 0, start: 1, len: 8 }];
        let artifact = compile_code(&code, &site);
        let mut other = code.clone();
        other[20] = 2;
        assert_eq!(artifact.bind(&other).err(), Some(BindError::Byte { offset: 20 }));
        other = [&[0; 9][..], &[1; 32]].concat();
        assert_eq!(compile_code(&other, &site).template_hash(), artifact.template_hash());
    }

    /// Returns two words of the code, which end up in PUSH32. The metadata has a hash of the source.
    fn words_in_code(words: [[u8; 32]; 2], source_hash: [u8; 32]) -> Vec<u8> {
        let [x, y] = words.map(U256::from_be_bytes);
        let (mut code, _) = asm(&format!("0x{x:064x} PUSH0 MSTORE 0x{y:064x} 0x20 MSTORE 0x40 PUSH0 RETURN INVALID"));
        code.extend(*b"\xa2\x64ipfs\x58\x22\x12\x20");
        code.extend(source_hash);
        code.extend(*b"\x64solc\x43\0\x08\x1e\0\x33");
        code
    }

    fn compile_deployed(code: &[u8]) -> Artifact<Mock> {
        Artifact::from_deployed(code, &test_utils::options()).unwrap()
    }

    #[test]
    fn deployments_share_an_artifact_made_from_one_of_them() {
        // In the first two, both words are equal. Read as code, a source hash of 0x7f swallows what follows.
        let deployments = [([[1; 32]; 2], [2; 32]), ([[3; 32]; 2], [0x7f; 32]), ([[4; 32], [5; 32]], [0; 32])];
        let codes = deployments.map(|(words, source_hash)| words_in_code(words, source_hash));
        for made_from in &codes {
            let artifact = compile_deployed(made_from);
            for (code, (words, _)) in codes.iter().zip(deployments) {
                assert_eq!(template_key(code), template_key(made_from));
                let program = artifact.bind(code).unwrap();
                assert_eq!(run(&program, &frame(&Env::default())).output, words.concat());
            }
        }
        let artifact = compile_deployed(&codes[0]);
        for offset in (0..codes[0].len()).filter(|&i| artifact.template()[i] != 0) {
            let mut other = codes[0].clone();
            other[offset] ^= 0x80;
            assert_eq!(artifact.bind(&other).err(), Some(BindError::Byte { offset }));
            assert_ne!(template_key(&other), template_key(&codes[0]));
        }
    }

    /// The immutable holds the positions of an internal function in the creation code and in the runtime code.
    #[test]
    fn a_jump_target_is_not_a_deploy_time_value() {
        let (code, labels) = asm(&format!(
            "0x{:064x} 0xffffffff AND JUMP one: 0x1 PUSH0 MSTORE 0x20 PUSH0 RETURN
            two: 0x2 PUSH0 MSTORE 0x20 PUSH0 RETURN",
            0
        ));
        let artifacts = ["one", "two"].map(|name| {
            let mut code = code.clone();
            code[1..33].copy_from_slice(&U256::from(7 << 32 | labels[name] as u64).to_be_bytes::<32>());
            (compile_deployed(&code), code)
        });
        let [(one, code_one), (two, code_two)] = &artifacts;
        // The key leads to an artifact for other jumps. It refuses, and the code gets one of its own.
        assert_eq!(template_key(code_one), template_key(code_two));
        assert!(matches!(one.bind(code_two).err(), Some(BindError::Byte { .. })));
        assert!(matches!(two.bind(code_one).err(), Some(BindError::Byte { .. })));
        for ((artifact, code), result) in artifacts.iter().zip([1, 2]) {
            let output = run(&artifact.bind(code).unwrap(), &frame(&Env::default())).output;
            assert_eq!(U256::from_be_slice(&output), U256::from(result));
        }
    }

    /// f calls itself, but every call returns to `r`. Without f as a function, copying it would never end.
    #[test]
    fn a_single_return_label_can_need_a_function() {
        let (code, _) = asm("@end @r 0x5 @f JUMP end: PUSH0 MSTORE 0x20 PUSH0 RETURN
            f: DUP1 @more JUMPI SWAP1 JUMP more: @r SWAP1 0x1 SWAP1 SUB @f JUMP
            r: 0x1 ADD SWAP1 JUMP");
        let output = run(&compile_deployed(&code).bind(&code).unwrap(), &frame(&Env::default())).output;
        assert_eq!(U256::from_be_slice(&output), U256::from(5 + 1));
    }

    #[test]
    fn deployed_code_can_be_refused() {
        let word = "0x".to_string() + &"11".repeat(32);
        for src in ["CALLER JUMP", &format!("{word} POP CALLER JUMP"), "loop: PUSH0 @loop JUMP"] {
            let result = Artifact::<Mock>::from_deployed(&asm(src).0, &test_utils::options());
            assert!(matches!(result.err(), Some(Error::NotLiftable(_))), "{src}");
        }
    }

    /// In the data, `PUSH32` is just a byte, but whatever could be its operand may differ, up to the metadata.
    #[test]
    fn a_push32_right_before_the_metadata() {
        let code = |data: &[u8], source_hash: u8| {
            [&[0, PUSH32], data, SOURCE_HASH_KEYS[1], &[source_hash; 32], b"\0\x29"].concat()
        };
        let accepts = |code: &[u8], other: &[u8]| {
            let accepts = compile_deployed(code).bind(other).is_ok();
            assert_eq!(template_key(code) == template_key(other), accepts);
            accepts
        };
        assert!(accepts(&code(&[1; 32], 3), &code(&[2; 32], 4)));
        assert!(!accepts(&code(&[1; 31], 3), &code(&[2; 31], 3)));
        assert!(accepts(&code(&[1; 31], 3), &code(&[1; 31], 4)));
    }

    /// The key leaves out what follows, although it is code. `bind` must not.
    #[test]
    fn a_source_hash_in_the_code() {
        let code = |result: u8| {
            let (mut code, _) = asm(&format!("0x{result:02x} PUSH0 MSTORE 0x20 PUSH0 RETURN"));
            code.resize(32, 0);
            [&[PUSH1 + 7], SOURCE_HASH_KEYS[1], &code].concat()
        };
        let artifact = compile_deployed(&code(1));
        assert_eq!(template_key(&code(1)), template_key(&code(2)));
        assert_eq!(artifact.bind(&code(2)).err(), Some(BindError::Byte { offset: 10 }));
        let output = run(&artifact.bind(&code(1)).unwrap(), &frame(&Env::default())).output;
        assert_eq!(U256::from_be_slice(&output), U256::ONE);
    }

    /// Looks like the start of the metadata, although the code goes on.
    #[test]
    fn a_source_hash_in_an_immutable() {
        let mut immutable = [9; 32];
        immutable[..8].copy_from_slice(SOURCE_HASH_KEYS[1]);
        for words in [[immutable; 2], [[8; 32], immutable]] {
            let code = words_in_code(words, [7; 32]);
            let program = compile_deployed(&code).bind(&code).unwrap();
            assert_eq!(run(&program, &frame(&Env::default())).output, words.concat());
        }
    }

    #[test]
    fn a_call_reports_how_it_ended() {
        let env = &Env::default();
        let end = |src: &str, frame: &Frame, host: &mut Mock| {
            let code = asm(src).0;
            compile_code(&code, &[]).bind(&code).unwrap().call(host, &EvmMemory::new(&mut [0xff; 128]), frame)
        };
        let empty = |outcome| CallResult { outcome, gas_left: 0, refund: 0, output: Vec::new() };
        let store_word = "0x1234 PUSH0 MSTORE";
        let gas_left = 100_000 - (3 + 2 + 3 + 3) - (3 + 3);
        let output = vec![0x12, 0x34];
        let ends = [
            ("RETURN", CallResult { outcome: Outcome::Success, gas_left, refund: 0, output: output.clone() }),
            ("REVERT", CallResult { outcome: Outcome::Revert, gas_left, refund: 0, output }),
        ];
        for (instruction, expected) in ends {
            assert_eq!(end(&format!("{store_word} 0x2 0x1e {instruction}"), &frame(env), &mut mock()), expected);
        }
        assert_eq!(end("STOP", &frame(env), &mut mock()), CallResult { gas_left: 100_000, ..empty(Outcome::Success) });
        for src in ["INVALID", "0xffffff MLOAD STOP", "PUSH0 0x1 PUSH0 RETURNDATACOPY STOP"] {
            assert_eq!(end(src, &frame(env), &mut mock()), empty(Outcome::Halt), "{src}");
        }
        let static_call = Frame { is_static: true, ..frame(env) };
        assert_eq!(end("PUSH0 PUSH0 TSTORE STOP", &static_call, &mut mock()), empty(Outcome::Halt));
        assert_eq!(end("0x80 MLOAD STOP", &frame(env), &mut mock()), empty(Outcome::OutOfMemory));
        let failing = &mut Mock { fails_at: Some(0), ..mock() };
        assert_eq!(end("PUSH0 SLOAD STOP", &frame(env), failing), empty(Outcome::InternalError));
        let mut clearing = Mock { stored: (U256::ONE, U256::ONE), ..mock() };
        assert_eq!(end("PUSH0 PUSH0 SSTORE STOP", &frame(env), &mut clearing).refund, 4800);
    }

    #[test]
    fn the_contract_sees_its_frame() {
        let read = ["ADDRESS", "CALLER", "CALLVALUE", "PUSH0 CALLDATALOAD", "NUMBER", "GAS"];
        let store = read.iter().enumerate().map(|(i, src)| format!("{src} 0x{:x} MSTORE ", 32 * i));
        let code = asm(&format!("{} 0xc0 PUSH0 RETURN", store.collect::<String>())).0;
        let program = compile_code(&code, &[]).bind(&code).unwrap();
        let output = run(&program, &frame(&Env { number: ANSWER, ..Env::default() })).output;
        let words: Vec<_> = output.chunks(32).map(U256::from_be_slice).collect();
        let (address, caller) = (U256::from_be_slice(&ADDRESS), U256::from_be_slice(&CALLER));
        let input = U256::from_be_slice(b"input") << (27 * 8);
        assert_eq!(words[..5], [address, caller, U256::from(7), input, ANSWER]);
        assert!((99_000..100_000).contains(&words[5].to::<u64>()), "{}", words[5]);
    }

    #[test]
    fn evm_memory_can_be_used_again() {
        // Fills the region, and halts unless its EVM memory starts empty and with zeros.
        let code = asm("MSIZE @bad JUMPI 0x60 MLOAD @bad JUMPI PUSH0 NOT 0x60 MSTORE PUSH0 SLOAD STOP bad: INVALID").0;
        let program = compile_code(&code, &[]).bind(&code).unwrap();
        let (mut region, env) = ([0xff; 4 * 32 + 31], &Env::default());
        let memory = EvmMemory::new(&mut region);
        let mut end = |fails_at| program.call(&mut Mock { fails_at, ..mock() }, &memory, &frame(env)).outcome;
        assert_eq!([None, Some(0), None].map(&mut end), [Outcome::Success, Outcome::InternalError, Outcome::Success]);
        let mut panicking = Mock { fails_at: Some(0), panics: true, ..mock() };
        let call = std::panic::AssertUnwindSafe(|| program.call(&mut panicking, &memory, &frame(env)));
        assert!(std::panic::catch_unwind(call).is_err());
        assert_eq!(program.call(&mut mock(), &memory, &frame(env)).outcome, Outcome::Success);
    }

    /// Writes to three words of EVM memory, then runs `end`.
    fn fill_and(end: &str) -> Program<Mock> {
        let store = [0, 0x20, 0x40].map(|offset| format!("PUSH0 NOT 0x{offset:x} MSTORE "));
        let code = asm(&format!("{} {end}", store.concat())).0;
        compile_code(&code, &[]).bind(&code).unwrap()
    }

    /// Returns 0x100 bytes of EVM memory, which it grows without a helper.
    fn read_all() -> Program<Mock> {
        let code = asm("0xe0 MLOAD POP 0x100 PUSH0 RETURN").0;
        compile_code(&code, &[]).bind(&code).unwrap()
    }

    #[test]
    fn a_call_finds_zeros_however_the_one_before_ended() {
        let env = &Env::default();
        let refused = {
            let code = asm("PUSH0 MLOAD STOP").0;
            let options = Options { host_native_stack: usize::MAX, ..test_utils::options() };
            Artifact::from_bytecode(&code, &[], &[], &options).unwrap().bind(&code).unwrap()
        };
        let filled = CallResult { outcome: Outcome::Success, gas_left: 0, refund: 0, output: vec![0xff; 0x60] };
        let ends = [
            (fill_and("STOP"), 100_000, Outcome::Success),
            (fill_and("0x60 PUSH0 RETURN"), 100_000, Outcome::Success),
            (fill_and("0x60 PUSH0 REVERT"), 100_000, Outcome::Revert),
            (fill_and("INVALID"), 100_000, Outcome::Halt),
            // In the growth itself, without a helper and in one. The three words cost 3 * (2 + 3 + 3 + 3) + 9.
            (fill_and("0x80 MLOAD STOP"), 43 + 9, Outcome::Halt),
            (fill_and("0xffffffff MLOAD STOP"), 100_000, Outcome::Halt),
            (fill_and("0x20 0x80 LOG0 STOP"), 43 + 400, Outcome::Halt),
            (fill_and("0x1000 MLOAD STOP"), 100_000, Outcome::OutOfMemory),
            (fill_and("PUSH0 SLOAD STOP"), 100_000, Outcome::InternalError),
            (refused, 100_000, Outcome::InternalError),
        ];
        for (i, (program, gas, outcome)) in ends.iter().enumerate() {
            let mut region = [0xff; 0x200 + 31];
            let memory = EvmMemory::new(&mut region);
            // The second time, the region is as the first one left it.
            for _ in 0..2 {
                let host = &mut Mock { fails_at: Some(0), ..mock() };
                let result = program.call(host, &memory, &Frame { gas: *gas, ..frame(env) });
                assert_eq!(result.outcome, *outcome, "{i}");
                if i == 1 || i == 2 {
                    assert_eq!(result.output, filled.output);
                }
                let after = read_all().call(&mut mock(), &memory, &frame(env));
                assert_eq!((after.outcome, after.output), (Outcome::Success, vec![0; 0x100]), "{i}");
            }
        }
        // A host that panics.
        let mut region = [0xff; 0x200 + 31];
        let memory = EvmMemory::new(&mut region);
        let mut host = Mock { fails_at: Some(0), panics: true, ..mock() };
        let program = fill_and("PUSH0 SLOAD STOP");
        let call = std::panic::AssertUnwindSafe(|| program.call(&mut host, &memory, &frame(env)));
        assert!(std::panic::catch_unwind(call).is_err());
        assert_eq!(read_all().call(&mut mock(), &memory, &frame(env)).output, [0; 0x100]);
    }

    #[test]
    fn a_nested_call_leaves_its_caller_zeros() {
        // A host may run another contract whenever it is asked something.
        let questions = [
            "PUSH0 SLOAD",
            "PUSH0 PUSH0 SSTORE",
            "PUSH0 TLOAD",
            "PUSH0 PUSH0 TSTORE",
            "PUSH0 BALANCE",
            "SELFBALANCE",
            "PUSH0 EXTCODESIZE",
            "PUSH0 EXTCODEHASH",
            "PUSH0 PUSH0 PUSH0 PUSH0 EXTCODECOPY",
            "PUSH0 BLOCKHASH",
            "PUSH0 BLOBHASH",
            "PUSH0 PUSH0 LOG0",
            "PUSH0 PUSH0 PUSH0 PUSH0 PUSH0 PUSH0 PUSH0 CALL",
            "PUSH0 PUSH0 PUSH0 PUSH0 PUSH0 PUSH0 STATICCALL",
            "PUSH0 PUSH0 PUSH0 CREATE",
        ];
        let env: &Env = Box::leak(Box::default());
        for end in ["0x60 PUSH0 RETURN", "INVALID"] {
            let callee: &Program<Mock> = Box::leak(Box::new(fill_and(end)));
            for question in questions {
                let memory: &EvmMemory = Box::leak(Box::new(EvmMemory::new(vec![0xff; 0x400].leak())));
                let nested = move || {
                    callee.call(&mut mock(), memory, &frame(env));
                };
                let mut host = Mock { nested: Some(Box::new(nested)), ..mock() };
                let caller = fill_and(&format!("{question} 0x100 MLOAD POP 0x120 PUSH0 RETURN"));
                let output = caller.call(&mut host, memory, &frame(env)).output;
                assert!(!host.asked.is_empty());
                assert_eq!(output, [[0xff; 0x60].as_slice(), &[0; 0xc0]].concat(), "{question}, {end}");
            }
        }
    }

    #[test]
    #[should_panic(expected = "calls end innermost first")]
    fn a_nested_call_that_does_not_end_is_noticed() {
        let memory: &EvmMemory = Box::leak(Box::new(EvmMemory::new(vec![0; 0x400].leak())));
        let nested = move || {
            let mut call = memory.start_call();
            call.grow(1).unwrap();
            std::mem::forget(call);
        };
        let mut host = Mock { nested: Some(Box::new(nested)), ..mock() };
        fill_and("PUSH0 SLOAD STOP").call(&mut host, memory, &frame(&Env::default()));
    }

    #[test]
    fn threads_can_share_a_program() {
        let code = asm("CALLDATASIZE PUSH0 MSTORE 0x20 PUSH0 RETURN").0;
        let program = &compile_code(&code, &[]).bind(&code).unwrap();
        std::thread::scope(|s| {
            for len in 0..8 {
                s.spawn(move || {
                    let (input, env) = (&[1; 8][..len], &Env::default());
                    for _ in 0..1000 {
                        let output = run(program, &Frame { input, ..frame(env) }).output;
                        assert_eq!(U256::from_be_slice(&output), U256::from(len));
                    }
                });
            }
        });
    }

    #[test]
    fn errors_say_what_is_wrong() {
        let options = &Options { solc: "/does/not/exist".into(), ..Options::default() };
        let error = |input| compile::<Mock>(input, "C", options).err().unwrap().to_string();
        assert!(error(r#"{"settings": {}}"#).contains("viaIR"));
        assert!(error(r#"{"settings": {"viaIR": true}}"#).starts_with("solc: /does/not/exist: "));
        let error = Artifact::<Mock>::from_bytecode(&asm("CALLER JUMP").0, &[], &[], options).err().unwrap();
        assert!(matches!(&error, Error::NotLiftable(issues) if issues.contains_key(&Issue::UnresolvedJump)));
        assert!(error.to_string().starts_with("not liftable; UnresolvedJump: "), "{error}");
    }
}
