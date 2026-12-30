//! A host whose state is `revm`'s journal, and `revm`'s interpreter as the reference for native code.

use evmlift::Spec;
use evmlift::host::*;
use revm::Context;
use revm::bytecode::Bytecode;
use revm::context::result::EVMError;
use revm::context::{BlockEnv, CfgEnv, TxEnv};
use revm::context_interface::host::{Host as RevmHost, LoadError};
use revm::context_interface::journaled_state::AccountInfoLoad;
use revm::database::InMemoryDB;
use revm::database_interface::Database;
use revm::handler::{EthFrame, FrameResult};
use revm::interpreter::instructions::{gas_table_spec, instruction_table};
use revm::interpreter::interpreter::{EthInterpreter, ExtBytecode};
use revm::interpreter::{
    CallInput, CallOutcome, CallScheme, CreateOutcome, CreateScheme, FrameInput, Gas, InputsImpl, InstructionResult,
    Interpreter, InterpreterAction, InterpreterResult, SharedMemory,
};
use revm::primitives::hardfork::SpecId;
use revm::primitives::{Address as RevmAddress, B256, BLOCK_HASH_HISTORY, Log};
use revm::state::AccountInfo;
use ruint::aliases::U256;
use std::convert::Infallible;

/// SplitMix64.
pub struct Random(pub u64);

impl Random {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let z = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    pub fn one_in(&mut self, n: usize) -> bool {
        self.below(n) == 0
    }

    pub fn pick<T: Copy>(&mut self, from: &[T]) -> T {
        from[self.below(from.len())]
    }

    /// Often one at which carries, signs or limits change something.
    pub fn word(&mut self) -> U256 {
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

pub fn spec_id(spec: Spec) -> SpecId {
    match spec {
        Spec::Cancun => SpecId::CANCUN,
        Spec::Prague => SpecId::PRAGUE,
        Spec::Osaka => SpecId::OSAKA,
    }
}

/// Notes what is read, as text. The journal reads everything only once.
#[derive(Clone, Default)]
pub struct NotedDb {
    pub db: InMemoryDB,
    pub reads: Vec<String>,
}

impl Database for NotedDb {
    type Error = Infallible;

    fn basic(&mut self, address: RevmAddress) -> Result<Option<AccountInfo>, Infallible> {
        self.reads.push(format!("account {address}"));
        self.db.basic(address)
    }
    fn code_by_hash(&mut self, hash: B256) -> Result<Bytecode, Infallible> {
        self.reads.push(format!("code {hash}"));
        self.db.code_by_hash(hash)
    }
    fn storage(&mut self, address: RevmAddress, slot: U256) -> Result<U256, Infallible> {
        self.reads.push(format!("slot {slot} of {address}"));
        self.db.storage(address, slot)
    }
    fn block_hash(&mut self, number: u64) -> Result<B256, Infallible> {
        self.reads.push(format!("hash of block {number}"));
        self.db.block_hash(number)
    }
}

pub type Revm = Context<BlockEnv, TxEnv, CfgEnv, NotedDb>;

/// What a test does with nested calls and creations.
pub trait Nested: Sized {
    fn call(host: &mut HostOverRevm<Self>, request: &CallRequest) -> CallResult;
    fn create(host: &mut HostOverRevm<Self>, request: &CreateRequest) -> (CallResult, Option<Address>);
}

#[derive(Clone)]
pub struct HostOverRevm<N> {
    pub revm: Revm,
    pub nested: N,
}

/// What to tell evmlift, which is `skipped` if revm did not read what is cold. `None` if a read failed.
fn unless_skipped<T>(answer: Result<T, LoadError>, skipped: T) -> Option<T> {
    match answer {
        Ok(answer) => Some(answer),
        Err(LoadError::ColdLoadSkipped) => Some(skipped),
        Err(LoadError::DBError) => None,
    }
}

impl<N: Nested> Host for HostOverRevm<N> {
    type Callee = ();

    fn sload(&mut self, address: &Address, key: U256, skip_cold: bool) -> Option<(U256, bool)> {
        let slot = self.revm.sload_skip_cold_load(address.into(), key, skip_cold);
        unless_skipped(slot.map(|s| (s.data, s.is_cold)), (U256::ZERO, true))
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
    fn balance(&mut self, account: &Address, skip_cold: bool) -> Option<(U256, bool)> {
        let account = self.revm.load_account_info_skip_cold_load(account.into(), false, skip_cold);
        unless_skipped(account.map(|a| (a.balance, a.is_cold)), (U256::ZERO, true))
    }
    fn code_size(&mut self, account: &Address, skip_cold: bool) -> Option<(u64, bool)> {
        let account = self.revm.load_account_info_skip_cold_load(account.into(), true, skip_cold);
        let size = |a: AccountInfoLoad| (a.code.as_ref().map_or(0, |code| code.len() as u64), a.is_cold);
        unless_skipped(account.map(size), (0, true))
    }
    fn code_hash(&mut self, account: &Address, skip_cold: bool) -> Option<(U256, bool)> {
        let account = self.revm.load_account_info_skip_cold_load(account.into(), false, skip_cold);
        let hash = |a: AccountInfoLoad| (if a.is_empty { U256::ZERO } else { a.code_hash.into() }, a.is_cold);
        unless_skipped(account.map(hash), (U256::ZERO, true))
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
        let blocks_ago = self.revm.block_number().checked_sub(number).unwrap_or_default();
        if blocks_ago.is_zero() || blocks_ago > U256::from(BLOCK_HASH_HISTORY) {
            return Some(U256::ZERO);
        }
        RevmHost::block_hash(&mut self.revm, number.to()).map(Into::into)
    }
    fn blob_hash(&mut self, index: U256) -> U256 {
        RevmHost::blob_hash(&self.revm, index.saturating_to()).unwrap_or_default()
    }
    fn call_target(&mut self, code_address: &Address, skip_cold: bool) -> Option<(CallTarget, ())> {
        let account = self.revm.load_account_info_skip_cold_load(code_address.into(), true, skip_cold);
        let target = |a: AccountInfoLoad| {
            let delegate = a.code.as_ref().and_then(Bytecode::eip7702_address).map(Into::into);
            CallTarget { is_cold: a.is_cold, is_empty: a.is_empty, delegate }
        };
        let skipped = CallTarget { is_cold: true, is_empty: false, delegate: None };
        Some((unless_skipped(account.map(target), skipped)?, ()))
    }
    fn call(&mut self, request: &CallRequest, _: ()) -> CallResult {
        N::call(self, request)
    }
    fn create(&mut self, request: &CreateRequest) -> (CallResult, Option<Address>) {
        N::create(self, request)
    }
    fn selfdestruct(&mut self, address: &Address, target: &Address, skip_cold: bool) -> Option<Destroyed> {
        let destroyed = RevmHost::selfdestruct(&mut self.revm, address.into(), target.into(), skip_cold);
        let destroyed =
            destroyed.map(|d| Destroyed { is_cold: d.is_cold, had_value: d.had_value, target_exists: d.target_exists });
        unless_skipped(destroyed, Destroyed { is_cold: true, had_value: false, target_exists: false })
    }
}

pub fn env(revm: &Revm) -> Env {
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

/// Run the contract in `revm`'s interpreter, with nested calls and creations left to the host.
pub fn interpret<N: Nested>(host: &mut HostOverRevm<N>, spec: Spec, code: &[u8], call: &Frame) -> CallResult {
    let inputs = InputsImpl {
        target_address: call.address.into(),
        bytecode_address: None,
        caller_address: call.caller.into(),
        input: CallInput::Bytes(call.input.to_vec().into()),
        call_value: call.value,
    };
    let bytecode = ExtBytecode::new(Bytecode::new_raw(code.to_vec().into()));
    let mut frame = EthFrame::<EthInterpreter>::default();
    frame.interpreter =
        Interpreter::new(SharedMemory::new(), bytecode, inputs, call.is_static, spec_id(spec), call.gas);
    let result = loop {
        match frame.interpreter.run_plain(&instruction_table(), &gas_table_spec(spec_id(spec)), &mut host.revm) {
            InterpreterAction::Return(result) => break result,
            InterpreterAction::NewFrame(input) => {
                let result = match run_nested(host, &frame.interpreter.memory, input) {
                    Ok(result) => result,
                    Err(aborted) => return aborted,
                };
                // `return_result` ends it again.
                frame.interpreter.memory.new_child_context();
                frame.return_result::<_, EVMError<Infallible>>(&mut host.revm, result).unwrap();
            }
        }
    };
    let (gas_left, output) = (result.gas.remaining(), result.output.to_vec());
    match result.result {
        InstructionResult::Revert => CallResult { outcome: Outcome::Revert, gas_left, refund: 0, output },
        r if r.is_ok() => CallResult { outcome: Outcome::Success, gas_left, refund: result.gas.refunded(), output },
        r => {
            use InstructionResult::*;
            let is_out_of_gas = matches!(r, OutOfGas | MemoryOOG | InvalidOperandOOG | ReentrancySentryOOG);
            let outcome = if is_out_of_gas { Outcome::OutOfGas } else { Outcome::Halt };
            CallResult { outcome, gas_left: 0, refund: 0, output: Vec::new() }
        }
    }
}

/// `Err` if the whole execution is aborted.
fn run_nested<N: Nested>(
    host: &mut HostOverRevm<N>,
    memory: &SharedMemory,
    input: FrameInput,
) -> Result<FrameResult, CallResult> {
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
            let result = N::call(host, &request);
            let result = interpreter_result(request.gas, result)?;
            Ok(FrameResult::Call(CallOutcome::new(result, call.return_memory_offset)))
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
            let (result, created) = N::create(host, &request);
            let result = interpreter_result(request.gas, result)?;
            Ok(FrameResult::Create(CreateOutcome::new(result, created.map(Into::into))))
        }
        FrameInput::Empty => panic!("no request"),
    }
}

/// `Err` if the whole execution is aborted.
pub fn interpreter_result(gas: u64, result: CallResult) -> Result<InterpreterResult, CallResult> {
    let status = match result.outcome {
        Outcome::Success => InstructionResult::Return,
        Outcome::Revert => InstructionResult::Revert,
        Outcome::OutOfGas | Outcome::Halt => InstructionResult::OutOfGas,
        Outcome::OutOfMemory | Outcome::InternalError => return Err(result),
    };
    let mut left = Gas::new(gas);
    assert!(left.record_regular_cost(gas - result.gas_left));
    left.record_refund(result.refund);
    Ok(InterpreterResult::new(status, result.output.into(), left))
}
