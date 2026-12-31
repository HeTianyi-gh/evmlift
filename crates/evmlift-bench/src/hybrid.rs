//! The third stage, execution in hybrid mode: revm, except that calls of compiled contracts run natively, and
//! `ecrecover` is evmlift's.
//!
//! Code that has a [`Program`] runs without a frame of revm, and so without what revm prepares for its interpreter. A
//! call from native code to other code starts a nested loop over revm's frames.

use std::rc::Rc;
use std::sync::LazyLock;

use evmlift::host::{
    self, CallKind, CallRequest, CallResult, CallTarget, CreateRequest, Destroyed, Env, Outcome, Stored,
};
use evmlift::{EvmMemory, Program, ecrecover};
use revm::bytecode::Bytecode;
use revm::context::result::{EVMError, ExecutionResult};
use revm::context::{Context, ContextTr, FrameStack, JournalTr};
use revm::context_interface::CreateScheme;
use revm::context_interface::context::{ContextError, take_error};
use revm::context_interface::host::{Host as _, LoadError};
use revm::context_interface::journaled_state::AccountInfoLoad;
use revm::handler::evm::FrameInitResult;
use revm::handler::instructions::EthInstructions;
use revm::handler::{
    EthFrame, EthPrecompiles, EvmTr, FrameInitOrResult, FrameResult, Handler, ItemOrResult, MainnetContext, MainnetEvm,
    MainnetHandler,
};
use revm::interpreter::interpreter::EthInterpreter;
use revm::interpreter::interpreter_action::FrameInit;
use revm::interpreter::interpreter_types::MemoryTr;
use revm::interpreter::{
    CallInput, CallInputs, CallOutcome, CallScheme, CallValue, CreateInputs, FrameInput, Gas, InstructionResult,
    InterpreterResult, SharedMemory,
};
use revm::precompile::{
    EthPrecompileOutput, EthPrecompileResult, Precompile, PrecompileHalt, PrecompileId, Precompiles, eth_precompile_fn,
    u64_to_address,
};
use revm::primitives::constants::CALL_STACK_LIMIT;
use revm::primitives::hardfork::SpecId;
use revm::primitives::{Address, B256, B256Map, BLOCK_HASH_HISTORY, Bytes, Log, U256};
use revm::state::EvmState;
use revm::{MainBuilder, MainContext};

use crate::read::{NotCaptured, Prepared, Prestate};

type Ctx = MainnetContext<Prestate>;
type Error = ContextError<NotCaptured>;

/// By code hash.
pub type Programs = B256Map<Program<Hybrid>>;

/// More than a transaction can use. If its gas, which EIP-7825 limits to 2^24, were spread evenly over 1024 nested
/// calls, and all of it spent on EVM memory, that would be 70 MiB.
const EVM_MEMORY: usize = 128 << 20;

thread_local! {
    static MEMORY: EvmMemory<'static> = EvmMemory::new(vec![0; EVM_MEMORY].leak());
}

static PRECOMPILES: LazyLock<Precompiles> = LazyLock::new(|| {
    let mut precompiles = Precompiles::osaka().clone();
    precompiles.extend([Precompile::new(PrecompileId::EcRec, u64_to_address(1), ecrecover_precompile)]);
    precompiles
});

eth_precompile_fn!(ecrecover_precompile, run_ecrecover);

/// Does what revm does around the recovery.
fn run_ecrecover(input: &[u8], gas_limit: u64) -> EthPrecompileResult {
    const GAS: u64 = 3000;
    if gas_limit < GAS {
        return Err(PrecompileHalt::OutOfGas);
    }
    let mut padded = [0; 128];
    let len = input.len().min(128);
    padded[..len].copy_from_slice(&input[..len]);
    let (hash, signature) = (padded.first_chunk().unwrap(), padded.last_chunk().unwrap());
    let is_valid = padded[32..63] == [0; 31] && matches!(padded[63], 27 | 28);
    let signer = is_valid.then(|| ecrecover::recover(hash, signature, padded[63] == 28)).flatten();
    let output = signer.map_or(Bytes::new(), |signer| Address::from(signer).into_word().into());
    Ok(EthPrecompileOutput::new(GAS, output))
}

/// Calls and creations that ran code. Precompiled contracts have none.
#[derive(Clone, Copy, Default)]
pub struct Frames {
    pub all: u64,
    pub native: u64,
}

impl std::ops::AddAssign for Frames {
    fn add_assign(&mut self, other: Frames) {
        self.all += other.all;
        self.native += other.native;
    }
}

pub struct Execution {
    pub result: ExecutionResult,
    pub state: EvmState,
    pub frames: Frames,
}

pub fn run(transaction: &Prepared, programs: &Rc<Programs>) -> Result<Execution, String> {
    let Prepared { tx, block, cfg, prestate, .. } = transaction;
    let context = Context::mainnet().with_db(prestate.clone()).with_cfg(cfg.clone());
    let evm = context.with_block(block.clone()).with_tx(tx.clone()).build_mainnet();
    let mut hybrid = Hybrid::new(evm, programs.clone());
    let result =
        MainnetHandler::<_, EVMError<NotCaptured>, _>::default().run(&mut hybrid).map_err(|e| e.to_string())?;
    Ok(Execution { result, state: hybrid.evm.ctx.journal_mut().finalize(), frames: hybrid.frames })
}

pub struct Hybrid {
    evm: MainnetEvm<Ctx>,
    programs: Rc<Programs>,
    env: Rc<Env>,
    /// Of the innermost native call, which has no frame to keep them.
    depth: usize,
    memory: SharedMemory,
    frames: Frames,
}

impl Hybrid {
    fn new(mut evm: MainnetEvm<Ctx>, programs: Rc<Programs>) -> Hybrid {
        // Without programs, this is plain revm, for comparison.
        if !programs.is_empty() {
            assert_eq!(evm.precompiles.spec, SpecId::OSAKA);
            evm.precompiles.precompiles = &PRECOMPILES;
        }
        let ctx = &evm.ctx;
        let env = Env {
            origin: ctx.caller().into(),
            gas_price: ctx.effective_gas_price(),
            coinbase: ctx.beneficiary().into(),
            timestamp: ctx.timestamp(),
            number: ctx.block_number(),
            prevrandao: ctx.prevrandao().unwrap(),
            gas_limit: ctx.gas_limit(),
            chain_id: ctx.chain_id(),
            base_fee: ctx.basefee(),
            blob_base_fee: ctx.blob_gasprice(),
        };
        Hybrid {
            evm,
            programs,
            env: Rc::new(env),
            depth: 0,
            memory: SharedMemory::invalid(),
            frames: Frames::default(),
        }
    }

    /// Runs a call of compiled code at `self.depth`. Does what revm does for a call, except for looking for a
    /// precompiled contract: those have no code. `value` is what moves.
    fn call_native(
        &mut self,
        program: &Program<Hybrid>,
        value: Option<U256>,
        frame: &host::Frame,
    ) -> Result<CallResult, Error> {
        let not_started = CallResult { outcome: Outcome::Revert, gas_left: frame.gas, refund: 0, output: Vec::new() };
        if self.depth > CALL_STACK_LIMIT as usize {
            return Ok(not_started);
        }
        let journal = self.evm.ctx.journal_mut();
        let checkpoint = journal.checkpoint();
        // Also touches the account if the value is zero.
        if let Some(value) = value
            && journal.transfer_loaded(frame.caller.into(), frame.address.into(), value).is_some()
        {
            journal.checkpoint_revert(checkpoint);
            return Ok(not_started);
        }
        self.frames.all += 1;
        self.frames.native += 1;
        let result = MEMORY.with(|memory| program.call(self, memory, frame));

        take_error::<Error, _>(self.evm.ctx.error())?;
        let journal = self.evm.ctx.journal_mut();
        match result.outcome {
            Outcome::Success => journal.checkpoint_commit(),
            Outcome::Revert | Outcome::OutOfGas | Outcome::Halt => journal.checkpoint_revert(checkpoint),
            Outcome::InternalError | Outcome::OutOfMemory => {
                let contract = Address::from(frame.address);
                return Err(ContextError::Custom(format!("{:?} in native code of {contract}", result.outcome)));
            }
        }
        Ok(result)
    }

    /// Runs a call made by a transaction or by interpreted code.
    fn call_from_revm(
        &mut self,
        program: &Program<Hybrid>,
        depth: usize,
        memory: SharedMemory,
        inputs: &CallInputs,
    ) -> Result<FrameResult, Error> {
        let input = inputs.input.bytes_local(&self.evm.ctx.local);
        let env = self.env.clone();
        let frame = host::Frame {
            gas: inputs.gas_limit,
            address: inputs.target_address.into(),
            caller: inputs.caller.into(),
            value: inputs.value.get(),
            input: &input,
            is_static: inputs.is_static,
            env: &env,
        };
        let outer = (std::mem::replace(&mut self.depth, depth), std::mem::replace(&mut self.memory, memory));
        let result = self.call_native(program, inputs.value.transfer(), &frame)?;
        (self.depth, self.memory) = outer;
        let instruction_result = match result.outcome {
            Outcome::Success => InstructionResult::Return,
            Outcome::Revert => InstructionResult::Revert,
            // revm treats all halts alike.
            _ => InstructionResult::OutOfGas,
        };
        let mut gas = Gas::new(frame.gas);
        gas.set_remaining(result.gas_left);
        gas.record_refund(result.refund);
        let result = InterpreterResult::new(instruction_result, result.output.into(), gas);
        Ok(FrameResult::Call(CallOutcome::new(result, inputs.return_memory_offset.clone())))
    }

    /// Runs a call or creation that native code makes and that starts on revm.
    fn run_nested(&mut self, frame_input: FrameInput) -> Result<FrameResult, Error> {
        let memory = self.memory.new_child_context();
        let mut start = Some(FrameInit { depth: self.depth + 1, memory, frame_input });
        let caller = self.evm.frame_stack.index();
        let result = loop {
            let result = match start.take() {
                Some(init) => match self.frame_init(init)? {
                    ItemOrResult::Item(_) => continue,
                    ItemOrResult::Result(result) => result,
                },
                None => match self.frame_run()? {
                    ItemOrResult::Item(init) => {
                        start = Some(init);
                        continue;
                    }
                    ItemOrResult::Result(result) => {
                        self.evm.frame_stack.pop();
                        result
                    }
                },
            };
            if self.evm.frame_stack.index() == caller {
                break result;
            }
            self.evm.frame_stack.get().return_result::<_, Error>(&mut self.evm.ctx, result)?;
        };
        self.memory.free_child_context();
        Ok(result)
    }

    fn nested_result(&mut self, input: FrameInput) -> (CallResult, Option<host::Address>) {
        let result = match self.run_nested(input) {
            Ok(result) => result,
            Err(e) => return (self.abort(e), None),
        };
        let address = match &result {
            FrameResult::Create(create) if create.result.is_ok() => create.address.map(Into::into),
            _ => None,
        };
        let InterpreterResult { result, output, gas } = result.into_interpreter_result();
        let result = if result.is_ok() {
            let refund = gas.refunded();
            CallResult { outcome: Outcome::Success, gas_left: gas.remaining(), refund, output: output.into() }
        } else if result.is_revert() {
            CallResult { outcome: Outcome::Revert, gas_left: gas.remaining(), refund: 0, output: output.into() }
        } else {
            CallResult { outcome: Outcome::Halt, gas_left: 0, refund: 0, output: Vec::new() }
        };
        (result, address)
    }

    /// Native code cannot pass an error on, so the context keeps it until that code has ended.
    fn abort(&mut self, e: Error) -> CallResult {
        *self.evm.ctx.error() = Err(e);
        CallResult { outcome: Outcome::InternalError, gas_left: 0, refund: 0, output: Vec::new() }
    }
}

impl EvmTr for Hybrid {
    type Context = Ctx;
    type Instructions = EthInstructions<EthInterpreter, Ctx>;
    type Precompiles = EthPrecompiles;
    type Frame = EthFrame<EthInterpreter>;

    fn all(&self) -> (&Ctx, &Self::Instructions, &EthPrecompiles, &FrameStack<Self::Frame>) {
        self.evm.all()
    }

    fn all_mut(&mut self) -> (&mut Ctx, &mut Self::Instructions, &mut EthPrecompiles, &mut FrameStack<Self::Frame>) {
        self.evm.all_mut()
    }

    fn frame_init(&mut self, init: FrameInit) -> Result<FrameInitResult<'_, Self::Frame>, Error> {
        let FrameInit { depth, memory, frame_input } = init;
        if let FrameInput::Call(inputs) = &frame_input {
            let programs = self.programs.clone();
            if let Some(program) = programs.get(&inputs.known_bytecode.0) {
                return self.call_from_revm(program, depth, memory, inputs).map(ItemOrResult::Result);
            }
        }
        let result = self.evm.frame_init(FrameInit { depth, memory, frame_input })?;
        self.frames.all += matches!(result, ItemOrResult::Item(_)) as u64;
        Ok(result)
    }

    fn frame_run(&mut self) -> Result<FrameInitOrResult<Self::Frame>, Error> {
        self.evm.frame_run()
    }

    fn frame_return_result(&mut self, result: FrameResult) -> Result<Option<FrameResult>, Error> {
        self.evm.frame_return_result(result)
    }
}

/// What to tell evmlift, which is `skipped` if revm did not read what is cold. `None` if a read failed.
fn unless_skipped<T>(answer: Result<T, LoadError>, skipped: T) -> Option<T> {
    match answer {
        Ok(answer) => Some(answer),
        Err(LoadError::ColdLoadSkipped) => Some(skipped),
        Err(LoadError::DBError) => None,
    }
}

/// If a read fails, revm keeps the reason in the context, where `call_native` finds it.
impl host::Host for Hybrid {
    /// Code hash and code.
    type Callee = (B256, Bytecode);

    fn sload(&mut self, address: &host::Address, key: U256, skip_cold: bool) -> Option<(U256, bool)> {
        let slot = self.evm.ctx.sload_skip_cold_load(address.into(), key, skip_cold);
        unless_skipped(slot.map(|slot| (slot.data, slot.is_cold)), (U256::ZERO, true))
    }

    fn sstore(&mut self, address: &host::Address, key: U256, value: U256) -> Option<Stored> {
        let slot = self.evm.ctx.sstore(address.into(), key, value)?;
        Some(Stored { original: slot.original_value, previous: slot.present_value, is_cold: slot.is_cold })
    }

    fn tload(&mut self, address: &host::Address, key: U256) -> U256 {
        self.evm.ctx.tload(address.into(), key)
    }

    fn tstore(&mut self, address: &host::Address, key: U256, value: U256) {
        self.evm.ctx.tstore(address.into(), key, value);
    }

    fn log(&mut self, address: &host::Address, topics: &[U256], data: &[u8]) {
        let topics = topics.iter().map(|&topic| topic.into()).collect();
        self.evm.ctx.log(Log::new_unchecked(address.into(), topics, Bytes::copy_from_slice(data)));
    }

    fn balance(&mut self, account: &host::Address, skip_cold: bool) -> Option<(U256, bool)> {
        let account = self.evm.ctx.load_account_info_skip_cold_load(account.into(), false, skip_cold);
        unless_skipped(account.map(|account| (account.balance, account.is_cold)), (U256::ZERO, true))
    }

    fn code_size(&mut self, account: &host::Address, skip_cold: bool) -> Option<(u64, bool)> {
        let account = self.evm.ctx.load_account_info_skip_cold_load(account.into(), true, skip_cold);
        let size =
            |account: AccountInfoLoad| (account.code.as_ref().map_or(0, |code| code.len() as u64), account.is_cold);
        unless_skipped(account.map(size), (0, true))
    }

    fn code_hash(&mut self, account: &host::Address, skip_cold: bool) -> Option<(U256, bool)> {
        let account = self.evm.ctx.load_account_info_skip_cold_load(account.into(), false, skip_cold);
        let hash = |account: AccountInfoLoad| {
            (if account.is_empty { U256::ZERO } else { account.code_hash.into() }, account.is_cold)
        };
        unless_skipped(account.map(hash), (U256::ZERO, true))
    }

    fn code_copy(&mut self, account: &host::Address, offset: u64, to: &mut [u8]) -> Option<()> {
        let code = self.evm.ctx.load_account_code(account.into())?.data;
        let from = code.get(offset as usize..).unwrap_or_default();
        let len = from.len().min(to.len());
        to[..len].copy_from_slice(&from[..len]);
        to[len..].fill(0);
        Some(())
    }

    fn block_hash(&mut self, number: U256) -> Option<U256> {
        let current = self.env.number;
        if number >= current || current - number > U256::from(BLOCK_HASH_HISTORY) {
            return Some(U256::ZERO);
        }
        self.evm.ctx.block_hash(number.to()).map(|hash| hash.into())
    }

    fn blob_hash(&mut self, index: U256) -> U256 {
        self.evm.ctx.blob_hash(index.saturating_to()).unwrap_or_default()
    }

    fn call_target(&mut self, code_address: &host::Address, skip_cold: bool) -> Option<(CallTarget, Self::Callee)> {
        let account = self.evm.ctx.load_account_info_skip_cold_load(code_address.into(), true, skip_cold);
        let target = account.map(|account| {
            let code = account.code.clone().unwrap_or_default();
            let delegate = code.eip7702_address().map(Into::into);
            let target = CallTarget { is_cold: account.is_cold, is_empty: account.is_empty, delegate };
            (target, (account.code_hash(), code))
        });
        let skipped = CallTarget { is_cold: true, is_empty: false, delegate: None };
        unless_skipped(target, (skipped, Default::default()))
    }

    fn call(&mut self, request: &CallRequest, callee: Self::Callee) -> CallResult {
        let programs = self.programs.clone();
        if let Some(program) = programs.get(&callee.0) {
            let env = self.env.clone();
            let &CallRequest { gas, address, caller, value, input, is_static, .. } = request;
            let frame = host::Frame { gas, address, caller, value, input, is_static, env: &env };
            let moves = (request.kind != CallKind::DelegateCall).then_some(value);
            self.depth += 1;
            let result = self.call_native(program, moves, &frame);
            self.depth -= 1;
            return result.unwrap_or_else(|e| self.abort(e));
        }
        let (value, scheme) = match request.kind {
            CallKind::Call => (CallValue::Transfer(request.value), CallScheme::Call),
            CallKind::CallCode => (CallValue::Transfer(request.value), CallScheme::CallCode),
            CallKind::DelegateCall => (CallValue::Apparent(request.value), CallScheme::DelegateCall),
            CallKind::StaticCall => (CallValue::Transfer(U256::ZERO), CallScheme::StaticCall),
        };
        // Like revm's interpreter: `Bytes` would take two allocations.
        let start = self.memory.local_memory_offset();
        self.memory.resize(request.input.len());
        self.memory.set(0, request.input);
        let inputs = CallInputs {
            input: CallInput::SharedBuffer(start..start + request.input.len()),
            gas_limit: request.gas,
            target_address: request.address.into(),
            caller: request.caller.into(),
            bytecode_address: request.code_address.into(),
            known_bytecode: callee,
            value,
            scheme,
            is_static: request.is_static,
            return_memory_offset: 0..0,
            reservoir: 0,
            charged_new_account_state_gas: false,
        };
        let result = self.nested_result(FrameInput::Call(Box::new(inputs))).0;
        self.memory.resize(0);
        result
    }

    fn create(&mut self, request: &CreateRequest) -> (CallResult, Option<host::Address>) {
        let scheme = request.salt.map_or(CreateScheme::Create, |salt| CreateScheme::Create2 { salt });
        let init_code = Bytes::copy_from_slice(request.init_code);
        let inputs = CreateInputs::new(request.caller.into(), scheme, request.value, init_code, request.gas, 0);
        self.nested_result(FrameInput::Create(Box::new(inputs)))
    }

    fn selfdestruct(&mut self, address: &host::Address, target: &host::Address, skip_cold: bool) -> Option<Destroyed> {
        let destroyed = self.evm.ctx.selfdestruct(address.into(), target.into(), skip_cold);
        let destroyed =
            destroyed.map(|d| Destroyed { is_cold: d.is_cold, had_value: d.had_value, target_exists: d.target_exists });
        unless_skipped(destroyed, Destroyed { is_cold: true, had_value: false, target_exists: false })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::read::prepare;
    use crate::transaction::{Account, Transaction};
    use evmlift::{Artifact, Options};
    use revm::primitives::{address, hex, keccak256};

    const FIRST: Address = address!("0xdac17f958d2ee523a2206206994597c13d831ec7");
    const SECOND: Address = address!("0x2222222222222222222222222222222222222222");

    /// Runs a transaction that calls `FIRST`, whichever of the two contracts are compiled. The result must not depend
    /// on that.
    fn check(codes: [Vec<u8>; 2]) -> Execution {
        let file =
            include_bytes!("../tests/mainnet/0x4185cc159a3d5976cf3f9c3a1fb3f31e56a5a3c1607b7f72dbff5b083ba023c8.json");
        let mut data: Transaction = serde_json::from_slice(file).unwrap();
        for (address, code) in [FIRST, SECOND].into_iter().zip(&codes) {
            let storage = (0..3).map(|slot| (U256::from(slot), U256::ZERO)).collect();
            let account = Account { balance: U256::from(5), nonce: 1, code: code.clone().into(), storage };
            data.pre.insert(address, account);
        }
        let mut transaction = prepare("test", data, &mut Default::default()).unwrap();
        // Enough gas for 1024 nested calls, each of which gets 63/64 of what its caller has.
        transaction.cfg.tx_gas_limit_cap = Some(u64::MAX);
        (transaction.block.gas_limit, transaction.tx.gas_limit) = (u64::MAX, 1 << 45);
        (transaction.block.basefee, transaction.tx.gas_price, transaction.tx.gas_priority_fee) = (0, 0, None);

        let run_with = |compiled: &[&Vec<u8>]| {
            let program = |code: &&Vec<u8>| {
                let options = Options { verify_clif: true, ..Options::default() };
                let artifact = Artifact::from_bytecode(code, &[], &[], &options).unwrap();
                (keccak256(code), artifact.bind(code).unwrap())
            };
            run(&transaction, &Rc::new(compiled.iter().map(program).collect())).unwrap()
        };
        let [first, second] = &codes;
        let revm = run_with(&[]);
        for compiled in [&[first][..], &[second], &[first, second]] {
            let hybrid = run_with(compiled);
            assert!(hybrid.frames.native > 0);
            assert_eq!(hybrid.frames.all, revm.frames.all);
            assert_eq!(hybrid.result, revm.result);
            assert_eq!(hybrid.state, revm.state);
        }
        revm
    }

    fn slot(execution: &Execution, address: Address, slot: u64) -> U256 {
        execution.state[&address].storage[&U256::from(slot)].present_value
    }

    #[test]
    fn ecrecover_like_revm() {
        // The example of EIP-155.
        let valid = [
            &hex!("daf5a779ae972f972197303d7b574746c7ef83eadac0f2791ad23db92e4c8e53")[..],
            &U256::from(27).to_be_bytes::<32>(),
            &hex!("28ef61340bd939bc2195fe537567866003e1a15d3c71ff63e1590620aa636276"),
            &hex!("67cbe9d8997f761aecb703304b3800ccf555c9f3dc64214b297fb1966a3b6d83"),
        ]
        .concat();
        let with = |at: usize, byte: u8| {
            let mut input = valid.clone();
            input[at] = byte;
            input
        };
        let longer = [&valid[..], &[1]].concat();
        let inputs = [valid.clone(), longer, with(63, 28), with(63, 26), with(63, 29), with(32, 1), with(0, 0)];
        let shorter = [0, 31, 64, 127].map(|len| valid[..len].to_vec());
        for input in inputs.into_iter().chain(shorter) {
            for gas in [2999, 3000, 10_000] {
                let [ours, revms] = [&*PRECOMPILES, Precompiles::osaka()]
                    .map(|precompiles| precompiles.get(&u64_to_address(1)).unwrap().execute(&input, gas, 0));
                assert_eq!(ours, revms, "{} with {gas} gas", hex::encode(&input));
            }
        }
        let signer = address!("0x9d8a62f656a8d1615c1294fd71e9cfb3e4855a4f");
        assert_eq!(run_ecrecover(&valid, 3000).unwrap().bytes[..], signer.into_word()[..]);
    }

    #[test]
    fn calls_nest_1024_deep() {
        // Call the other contract, then the block's beneficiary, and store at 0 how many of the two calls succeeded.
        let code = |other: Address| {
            [&hex!("5f5f5f5f5f73")[..], other.as_slice(), &hex!("5af1 5f5f5f5f5f415af1 01 5f55 5f5ff3")].concat()
        };
        let work = move || check([code(SECOND), code(FIRST)]).frames.all;
        // The native code of both together needs more native stack than a test has.
        let calls = std::thread::Builder::new().stack_size(1 << 30).spawn(work).unwrap().join().unwrap();
        assert_eq!(calls, 1025);
    }

    #[test]
    fn a_call_that_fails_changes_nothing() {
        // Call with one more than the balance, then with 1, and store at 2 one more than how often that succeeded.
        let first = [
            &hex!("5f5f5f5f 47600101 73")[..],
            SECOND.as_slice(),
            &hex!("5af1 5f5f5f5f 6001 73"),
            SECOND.as_slice(),
            &hex!("5af1 01 6001 01 600255 5f5ff3"),
        ]
        .concat();
        // Store the value at 1, and revert.
        let execution = check([first, hex!("34600155 5f5ffd").to_vec()]);
        assert_eq!(slot(&execution, FIRST, 2), U256::ONE);
        assert_eq!(execution.state[&SECOND].info.balance, U256::from(5));
        assert_eq!(slot(&execution, SECOND, 1), U256::ZERO);
    }

    #[test]
    fn what_the_gas_cannot_pay_for_is_not_read() {
        // Neither this account nor the slot is in the prestate, so reading them would be an error.
        let with_account = |before: &[u8], after: &[u8]| [before, &[0x73], &[0x33; 20], after, &[0x00]].concat();
        for (second, gas) in [
            (hex!("6009 54 00").to_vec(), 2000_u16),
            (with_account(&[], &[0x31]), 2500),
            (with_account(&[], &[0x3b]), 2500),
            (with_account(&[], &[0x3f]), 2500),
            (with_account(&[0x5f; 3], &[0x3c]), 2500),
            (with_account(&[0x5f; 5], &hex!("5af1")), 2500),
            (with_account(&[], &[0xff]), 7500),
        ] {
            // Call `SECOND`, and store at 0 one more than whether that succeeded.
            let first = [&hex!("5f5f5f5f5f73")[..], SECOND.as_slice(), &[0x61], &gas.to_be_bytes()];
            let first = [&first.concat()[..], &hex!("f1 6001 01 5f55 5f5ff3")].concat();
            assert_eq!(slot(&check([first, second]), FIRST, 0), U256::ONE);
        }
    }
}
