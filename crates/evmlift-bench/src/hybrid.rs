//! The third stage, execution in hybrid mode: revm, except that calls of compiled contracts run natively.
//!
//! revm sets up every call: checkpoint, value transfer and precompiles. If the code has a [`Program`], that then runs
//! in place of revm's interpreter. A call made by native code starts a nested loop over revm's frames.

use std::rc::Rc;

use evmlift::host::{
    self, CallKind, CallRequest, CallResult, CallTarget, CreateRequest, Destroyed, Env, Outcome, Stored,
};
use evmlift::{EvmMemory, Program};
use revm::bytecode::Bytecode;
use revm::context::result::{EVMError, ExecutionResult};
use revm::context::{Context, ContextTr, FrameStack, JournalTr};
use revm::context_interface::CreateScheme;
use revm::context_interface::context::{ContextError, take_error};
use revm::context_interface::host::Host as _;
use revm::handler::evm::FrameInitResult;
use revm::handler::instructions::EthInstructions;
use revm::handler::{
    EthFrame, EthPrecompiles, EvmTr, FrameInitOrResult, FrameResult, Handler, ItemOrResult, MainnetContext, MainnetEvm,
    MainnetHandler,
};
use revm::interpreter::interpreter::EthInterpreter;
use revm::interpreter::interpreter_action::FrameInit;
use revm::interpreter::{
    CallInput, CallInputs, CallScheme, CallValue, CreateInputs, FrameInput, Gas, InstructionResult, InterpreterAction,
    InterpreterResult,
};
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
    /// Found by `call_target`, for the `call` that follows.
    target_code: (B256, Bytecode),
    frames: Frames,
}

impl Hybrid {
    fn new(evm: MainnetEvm<Ctx>, programs: Rc<Programs>) -> Hybrid {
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
        Hybrid { evm, programs, env: Rc::new(env), target_code: Default::default(), frames: Frames::default() }
    }

    /// Runs the frame that was just pushed and pops it, if its code is compiled.
    fn run_native(&mut self) -> Result<Option<FrameResult>, Error> {
        let FrameInput::Call(inputs) = &self.evm.frame_stack.get().input else { return Ok(None) };
        let programs = self.programs.clone();
        let Some(program) = programs.get(&inputs.known_bytecode.0) else { return Ok(None) };
        self.frames.native += 1;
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
        let result = MEMORY.with(|memory| program.call(self, memory, &frame));

        take_error::<Error, _>(self.evm.ctx.error())?;
        let instruction_result = match result.outcome {
            Outcome::Success => InstructionResult::Return,
            Outcome::Revert => InstructionResult::Revert,
            // revm treats all halts alike.
            Outcome::Halt => InstructionResult::OutOfGas,
            Outcome::InternalError | Outcome::OutOfMemory => {
                let contract = Address::from(frame.address);
                return Err(ContextError::Custom(format!("{:?} in native code of {contract}", result.outcome)));
            }
        };
        let mut gas = Gas::new(frame.gas);
        gas.set_remaining(result.gas_left);
        gas.record_refund(result.refund);
        let end = InterpreterAction::Return(InterpreterResult::new(instruction_result, result.output.into(), gas));
        // Commits or reverts the frame's effects.
        let result = self.evm.frame_stack.get().process_next_action::<_, Error>(&mut self.evm.ctx, end)?;
        self.evm.frame_stack.pop();
        let ItemOrResult::Result(result) = result else { unreachable!("the frame has returned") };
        Ok(Some(result))
    }

    /// Runs a call or creation made by the native code of the topmost frame.
    fn run_nested(&mut self, frame_input: FrameInput) -> Result<FrameResult, Error> {
        let caller = self.evm.frame_stack.get();
        let memory = caller.interpreter.memory.new_child_context();
        let mut start = Some(FrameInit { depth: caller.depth + 1, memory, frame_input });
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
        self.evm.frame_stack.get().interpreter.memory.free_child_context();
        Ok(result)
    }

    fn nested_result(&mut self, input: FrameInput) -> (CallResult, Option<host::Address>) {
        let failed = CallResult { outcome: Outcome::InternalError, gas_left: 0, refund: 0, output: Vec::new() };
        let result = match self.run_nested(input) {
            Ok(result) => result,
            Err(e) => {
                *self.evm.ctx.error() = Err(e);
                return (failed, None);
            }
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
            CallResult { outcome: Outcome::Halt, ..failed }
        };
        (result, address)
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
        if let ItemOrResult::Result(result) = self.evm.frame_init(init)? {
            return Ok(ItemOrResult::Result(result));
        }
        self.frames.all += 1;
        Ok(match self.run_native()? {
            Some(result) => ItemOrResult::Result(result),
            None => ItemOrResult::Item(self.evm.frame_stack.get()),
        })
    }

    fn frame_run(&mut self) -> Result<FrameInitOrResult<Self::Frame>, Error> {
        self.evm.frame_run()
    }

    fn frame_return_result(&mut self, result: FrameResult) -> Result<Option<FrameResult>, Error> {
        self.evm.frame_return_result(result)
    }
}

/// If a read fails, revm keeps the reason in the context, where `run_native` finds it.
impl host::Host for Hybrid {
    fn sload(&mut self, address: &host::Address, key: U256) -> Option<(U256, bool)> {
        self.evm.ctx.sload(address.into(), key).map(|slot| (slot.data, slot.is_cold))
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

    fn balance(&mut self, account: &host::Address) -> Option<(U256, bool)> {
        self.evm.ctx.balance(account.into()).map(|balance| (balance.data, balance.is_cold))
    }

    fn code_size(&mut self, account: &host::Address) -> Option<(u64, bool)> {
        self.evm.ctx.load_account_code(account.into()).map(|code| (code.data.len() as u64, code.is_cold))
    }

    fn code_hash(&mut self, account: &host::Address) -> Option<(U256, bool)> {
        self.evm.ctx.load_account_code_hash(account.into()).map(|hash| (hash.data.into(), hash.is_cold))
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

    fn call_target(&mut self, code_address: &host::Address) -> Option<CallTarget> {
        let account = self.evm.ctx.load_account_info_skip_cold_load(code_address.into(), true, false).ok()?;
        let mut target = CallTarget { is_cold: account.is_cold, is_empty: account.is_empty, delegate_is_cold: None };
        self.target_code = (account.code_hash(), account.code.clone().unwrap_or_default());
        if let Some(delegate) = self.target_code.1.eip7702_address() {
            let account = self.evm.ctx.load_account_info_skip_cold_load(delegate, true, false).ok()?;
            target.delegate_is_cold = Some(account.is_cold);
            self.target_code = (account.code_hash(), account.code.clone().unwrap_or_default());
        }
        Some(target)
    }

    fn call(&mut self, request: &CallRequest) -> CallResult {
        let (value, scheme) = match request.kind {
            CallKind::Call => (CallValue::Transfer(request.value), CallScheme::Call),
            CallKind::CallCode => (CallValue::Transfer(request.value), CallScheme::CallCode),
            CallKind::DelegateCall => (CallValue::Apparent(request.value), CallScheme::DelegateCall),
            CallKind::StaticCall => (CallValue::Transfer(U256::ZERO), CallScheme::StaticCall),
        };
        let inputs = CallInputs {
            input: CallInput::Bytes(Bytes::copy_from_slice(request.input)),
            gas_limit: request.gas,
            target_address: request.address.into(),
            caller: request.caller.into(),
            bytecode_address: request.code_address.into(),
            known_bytecode: std::mem::take(&mut self.target_code),
            value,
            scheme,
            is_static: request.is_static,
            return_memory_offset: 0..0,
            reservoir: 0,
            charged_new_account_state_gas: false,
        };
        self.nested_result(FrameInput::Call(Box::new(inputs))).0
    }

    fn create(&mut self, request: &CreateRequest) -> (CallResult, Option<host::Address>) {
        let scheme = request.salt.map_or(CreateScheme::Create, |salt| CreateScheme::Create2 { salt });
        let init_code = Bytes::copy_from_slice(request.init_code);
        let inputs = CreateInputs::new(request.caller.into(), scheme, request.value, init_code, request.gas, 0);
        self.nested_result(FrameInput::Create(Box::new(inputs)))
    }

    fn selfdestruct(&mut self, address: &host::Address, target: &host::Address) -> Option<Destroyed> {
        let d = self.evm.ctx.selfdestruct(address.into(), target.into(), false).ok()?;
        Some(Destroyed { is_cold: d.is_cold, had_value: d.had_value, target_exists: d.target_exists })
    }
}
