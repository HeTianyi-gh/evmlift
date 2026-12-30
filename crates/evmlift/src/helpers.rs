//! Functions that generated code calls for what it does not do inline.
//!
//! A helper that costs gas takes the gas left and returns what remains. If the contract must end, it sets
//! `Ctx::status`, which the caller checks, and the gas it returns means nothing. Operands, topmost first, are passed in
//! an array, where the result replaces the first. Where offsets and lengths come first, they are passed as numbers
//! instead, which spares storing and reloading 256 bits for each.
//!
//! The host may panic: "C-unwind" lets a panic pass through.

use crate::hash_cache::cached_keccak;
use crate::host::{
    Address, CallKind, CallRequest, CallResult, CallTarget, CreateRequest, Env, Frame, Host, Outcome, Stored,
};
#[cfg(target_arch = "x86_64")]
use crate::keccak_avx512;
use crate::memory::CallMemory;
use crate::native_stack::native_stack_left;
use crate::opcode::Instruction;
use keccak::Keccak;
use ruint::aliases::U256;
use std::marker::PhantomData;
use std::ops::{Deref, Range};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u64)]
pub enum Status {
    Running,
    Success,
    Revert,
    OutOfGas,
    EvmStackOverflow,
    InvalidOpcode,
    /// A change of state in a static call.
    StaticViolation,
    /// `RETURNDATACOPY` beyond the end.
    ReturnDataOutOfBounds,
    InitCodeTooLarge,
    OutOfMemory,
    /// The host failed.
    InternalError,
}

/// A `&[T]` for generated code to read. Rust does not say how it lays out a `&[T]` itself.
#[repr(C)]
pub struct FixedLayoutSlice<'a, T> {
    pub(crate) start: *const T,
    pub(crate) len: usize,
    slice: PhantomData<&'a [T]>,
}

impl<'a, T> From<&'a [T]> for FixedLayoutSlice<'a, T> {
    fn from(slice: &'a [T]) -> FixedLayoutSlice<'a, T> {
        FixedLayoutSlice { start: slice.as_ptr(), len: slice.len(), slice: PhantomData }
    }
}

impl<T> Deref for FixedLayoutSlice<'_, T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        // SAFETY: these are the parts of a `&'a [T]`.
        unsafe { std::slice::from_raw_parts(self.start, self.len) }
    }
}

/// What a running contract call consists of, besides the values that generated code holds itself.
#[repr(C)] // so that the host's type does not change the layout
pub struct Ctx<'a, H> {
    pub status: Status,
    /// Where a lifted function returns the gas left if its results take all registers.
    pub gas_left: u64,
    pub host: &'a mut H,
    pub memory: CallMemory<'a>,
    // Generated code often uses `operands`, `input`, `deploy_values` and `returndata_len`. They come early, because
    // offsets below 128 take one byte.
    /// Where generated code puts operands for helpers. `NativeCode::run` sets it. Outside `Ctx`, because helpers
    /// take references to both.
    pub operands: *mut Operands,
    pub input: FixedLayoutSlice<'a, u8>,
    /// Indexed by `DeployValue::id`.
    pub deploy_values: FixedLayoutSlice<'a, U256>,
    /// For generated code, since Rust does not say how it lays out a `Vec`.
    pub returndata_len: usize,
    /// Whose storage and balance the contract uses.
    pub address: Address,
    pub caller: Address,
    pub value: U256,
    pub is_static: bool,
    /// Gas refund so far, which may be negative.
    pub refund: i64,
    pub env: &'a Env,
    pub code: FixedLayoutSlice<'a, u8>,
    /// Of the last nested call or creation. Changes only with `returndata_len`.
    pub returndata: Vec<u8>,
    /// Where `RETURN` or `REVERT` found the output in EVM memory.
    pub output: Range<usize>,
    /// How much native stack must be free when a function checks it. `NativeCode::run` sets it.
    pub required_native_stack: usize,
}

/// 7 words for the operands of `CALL`, which has the most. Generated code stores them by 16 bytes.
#[repr(align(16))]
pub struct Operands(pub [U256; 7]);

impl<'a, H> Ctx<'a, H> {
    pub fn new(
        host: &'a mut H,
        memory: CallMemory<'a>,
        code: &'a [u8],
        deploy_values: &'a [U256],
        frame: &Frame<'a>,
    ) -> Ctx<'a, H> {
        Ctx {
            status: Status::Running,
            gas_left: 0,
            host,
            memory,
            address: frame.address,
            caller: frame.caller,
            value: frame.value,
            is_static: frame.is_static,
            refund: 0,
            env: frame.env,
            input: frame.input.into(),
            code: code.into(),
            deploy_values: deploy_values.into(),
            returndata: Vec::new(),
            returndata_len: 0,
            output: 0..0,
            required_native_stack: 0,
            operands: std::ptr::null_mut(),
        }
    }

    fn set_returndata(&mut self, data: Vec<u8>) {
        self.returndata_len = data.len();
        self.returndata = data;
    }

    fn require_non_static_call(&self) -> Result<(), Status> {
        if self.is_static { Err(Status::StaticViolation) } else { Ok(()) }
    }
}

fn run<H>(ctx: &mut Ctx<H>, mut gas: u64, helper: impl FnOnce(&mut Ctx<H>, &mut u64) -> Result<(), Status>) -> u64 {
    // Generated code may have grown EVM memory, and the host may run another contract in the same region.
    ctx.memory.start_nested_calls_at_end();
    if let Err(status) = helper(ctx, &mut gas) {
        ctx.status = status;
    }
    ctx.memory.check_nested_calls_ended();
    gas
}

/// Declares what generated code calls, so that no helper lacks "C-unwind". `a: 2` stands for two words. Only helpers
/// that take `gas` may end the contract: generated code does not check the others.
macro_rules! helpers {
    ($($(#[$doc:meta])* fn $name:ident $params:tt $body:block)*) => {
        $(helper! { $(#[$doc])* fn $name $params $body })*
    };
}

macro_rules! helper {
    ($(#[$doc:meta])* fn $name:ident($a:ident: $n:literal) $body:block) => {
        $(#[$doc])*
        pub extern "C-unwind" fn $name($a: &mut [U256; $n]) $body
    };
    ($(#[$doc:meta])* fn $name:ident($ctx:ident, $a:ident: $n:literal) $body:block) => {
        $(#[$doc])*
        pub extern "C-unwind" fn $name<H: Host>($ctx: &mut Ctx<H>, $a: &mut [U256; $n]) $body
    };
    ($(#[$doc:meta])* fn $name:ident($ctx:pat, $gas:pat, $a:ident: $n:literal) $body:block) => {
        $(#[$doc])*
        pub extern "C-unwind" fn $name<H: Host>(ctx: &mut Ctx<H>, gas: u64, $a: &mut [U256; $n]) -> u64 {
            run(ctx, gas, |$ctx, $gas| $body)
        }
    };
    ($(#[$doc:meta])* fn $name:ident($ctx:pat, $gas:pat, [$($number:ident),+]) $body:block) => {
        $(#[$doc])*
        pub extern "C-unwind" fn $name<H: Host>(ctx: &mut Ctx<H>, gas: u64, $($number: u64),+) -> u64 {
            run(ctx, gas, |$ctx, $gas| $body)
        }
    };
    ($(#[$doc:meta])* fn $name:ident($ctx:pat, $gas:pat, [$($number:ident),+], $a:ident: $n:literal) $body:block) => {
        $(#[$doc])*
        pub extern "C-unwind" fn $name<H: Host>(
            ctx: &mut Ctx<H>,
            gas: u64,
            $($number: u64,)+
            $a: &mut [U256; $n],
        ) -> u64 {
            run(ctx, gas, |$ctx, $gas| $body)
        }
    };
}

const WARM: u128 = 100;
const COLD_SLOT: u128 = 2100;
const COLD_ACCOUNT: u128 = 2600;
const NEW_ACCOUNT: u128 = 25_000;
/// SSTORE needs more gas than a plain transfer of value passes on (EIP-2200).
const SSTORE_SENTRY: u64 = 2300;
const VALUE_TRANSFER: u128 = 9000;
/// What the callee gets on top if value is sent.
const STIPEND: u64 = 2300;
const MAX_INIT_CODE: u64 = 49_152;

fn charge(gas: &mut u64, cost: u128) -> Result<(), Status> {
    *gas = u64::try_from(cost).ok().and_then(|cost| gas.checked_sub(cost)).ok_or(Status::OutOfGas)?;
    Ok(())
}

/// Charge for access to a slot or account, which costs `cold` if it is cold. `ask` gets `skip_cold`, and returns the
/// host's answer and whether it was cold.
fn access<T>(gas: &mut u64, cold: u128, ask: impl FnOnce(bool) -> Option<(T, bool)>) -> Result<T, Status> {
    let skip_cold = charge_warm(gas, cold)?;
    let (answer, is_cold) = ask(skip_cold).ok_or(Status::InternalError)?;
    charge_if_cold(gas, cold, is_cold)?;
    Ok(answer)
}

/// The part of `access` before the host is asked. Returns `skip_cold`. Neither part is inlined into `SLOAD` unless
/// forced, and that slows it down.
#[inline(always)]
fn charge_warm(gas: &mut u64, cold: u128) -> Result<bool, Status> {
    // Charged first, since the EVM reads nothing if the gas does not suffice, and what is warm may not have been read.
    charge(gas, WARM)?;
    Ok(u128::from(*gas) < cold - WARM)
}

/// The part of `access` after the host has answered.
#[inline(always)]
fn charge_if_cold(gas: &mut u64, cold: u128, is_cold: bool) -> Result<(), Status> {
    if is_cold { charge(gas, cold - WARM) } else { Ok(()) }
}

fn memory_cost(words: u64) -> u128 {
    3 * u128::from(words) + u128::from(words) * u128::from(words) / 512
}

/// Cost and refund: EIP-2200 with the changes of EIP-2929 and EIP-3529.
fn sstore_cost(Stored { original, previous, is_cold }: &Stored, new: &U256) -> (u128, i64) {
    const SET: u128 = 20_000;
    const RESET: u128 = 5000 - COLD_SLOT;
    const CLEARED: i64 = 4800;
    let cold = if *is_cold { COLD_SLOT } else { 0 };
    if new == previous {
        return (cold + WARM, 0);
    }
    if previous == original {
        // The slot holds what it did when the transaction started.
        return match (original.is_zero(), new.is_zero()) {
            (true, _) => (cold + SET, 0),
            (false, true) => (cold + RESET, CLEARED),
            (false, false) => (cold + RESET, 0),
        };
    }
    let mut refund = 0;
    if !original.is_zero() {
        if previous.is_zero() {
            refund -= CLEARED;
        } else if new.is_zero() {
            refund += CLEARED;
        }
    }
    if new == original {
        refund += (if original.is_zero() { SET } else { RESET } - WARM) as i64;
    }
    (cold + WARM, refund)
}

/// The most gas that can be passed on (EIP-150).
fn all_but_one_64th(gas: u64) -> u64 {
    gas - gas / 64
}

/// For offsets and lengths, like `clif::emit_u64_saturating`. The highest `u64` can stand for everything beyond: no gas
/// pays for that much EVM memory, and nothing that is copied from is that long.
fn saturated(v: &U256) -> u64 {
    let [low, a, b, c] = *v.as_limbs();
    if a | b | c == 0 { low } else { u64::MAX }
}

fn to_address(word: &U256) -> Address {
    let [low, middle, high, _] = *word.as_limbs();
    let mut address = [0; 20];
    address[..4].copy_from_slice(&(high as u32).to_be_bytes());
    address[4..12].copy_from_slice(&middle.to_be_bytes());
    address[12..].copy_from_slice(&low.to_be_bytes());
    address
}

/// The offset of an empty operand does not matter.
fn range(offset: u64, len: u64) -> Result<Range<usize>, Status> {
    if len == 0 {
        return Ok(0..0);
    }
    let end = offset.checked_add(len).ok_or(Status::OutOfGas)?;
    Ok(offset as usize..end as usize)
}

fn words(bytes: u64) -> u128 {
    bytes.div_ceil(32).into()
}

// A `U256` has no sign. The EVM's signed instructions read the same 256 bits as a two's complement number, which these
// functions call an i256.

fn is_negative_i256(x: U256) -> bool {
    x.bit(255)
}

/// The absolute value, unsigned: that of the lowest i256, 2^255, does not fit into an i256.
fn abs_i256(x: U256) -> U256 {
    if is_negative_i256(x) { x.wrapping_neg() } else { x }
}

/// Zero if `y` is. In most divisions, both values fit in 128 bits, which is faster.
fn quotient(x: &U256, y: &U256) -> U256 {
    match (u128::try_from(x), u128::try_from(y)) {
        (Ok(x), Ok(y)) => U256::from(x.checked_div(y).unwrap_or(0)),
        _ => x.checked_div(*y).unwrap_or(U256::ZERO),
    }
}

/// The contract's EVM memory. Takes only that part of `Ctx`, so that the host can be used meanwhile.
fn bytes<'c>(memory: &'c mut CallMemory) -> &'c mut [u8] {
    // SAFETY: generated code waits while a helper has it. A nested call may run while a helper still holds it, since
    // that call only uses what comes after it.
    unsafe { memory.bytes() }
}

/// Grow EVM memory to at least `end` bytes.
#[inline(always)]
fn grow(memory: &mut CallMemory, gas: &mut u64, end: u64) -> Result<(), Status> {
    // Paid first, so that a call which cannot pay ends as in the EVM, however small the region is.
    let cost = growth_cost(memory, end);
    charge(gas, cost)?;
    grow_paid(memory, end, cost)
}

/// The cost of growing EVM memory to at least `end` bytes.
#[inline(always)]
fn growth_cost(memory: &CallMemory, end: u64) -> u128 {
    // The size is a multiple of a word, so this compares whole words.
    if end <= memory.size() as u64 { 0 } else { memory_cost(end.div_ceil(32)) - u128::from(memory.gas) }
}

/// Grow EVM memory to at least `end` bytes, for which `cost` has been charged.
#[inline(always)]
fn grow_paid(memory: &mut CallMemory, end: u64, cost: u128) -> Result<(), Status> {
    if end > memory.size() as u64 {
        memory.grow(end.div_ceil(32) as usize).ok_or(Status::OutOfMemory)?;
        memory.gas += cost as u64;
    }
    Ok(())
}

/// Grow EVM memory to cover an operand.
#[inline(always)]
fn operand(memory: &mut CallMemory, gas: &mut u64, offset: u64, len: u64) -> Result<Range<usize>, Status> {
    let range = range(offset, len)?;
    grow(memory, gas, range.end as u64)?;
    Ok(range)
}

/// Fill `to` from `source`, which reads as zero beyond its end.
fn read(source: &[u8], from: u64, to: &mut [u8]) {
    let source = source.get(from as usize..).unwrap_or(&[]);
    let (copied, rest) = to.split_at_mut(source.len().min(to.len()));
    copied.copy_from_slice(&source[..copied.len()]);
    rest.fill(0);
}

/// Copy from `source` to EVM memory.
fn copy(memory: &mut CallMemory, gas: &mut u64, source: &[u8], [to, from, len]: [u64; 3]) -> Result<(), Status> {
    charge(gas, 3 * words(len))?;
    let to = operand(memory, gas, to, len)?;
    read(source, from, &mut bytes(memory)[to]);
    Ok(())
}

/// Keccak-256. The input goes straight into the state, not through a hasher's buffer, which takes a noticeable share of
/// the time for the one or two words that contracts usually hash.
pub fn keccak(bytes: &[u8]) -> [u8; 32] {
    /// In bytes. The rest of the state never meets the input.
    const RATE: usize = 136;
    fn add(state: &mut [u64; 25], lanes: &[[u8; 8]]) {
        for (lane, bytes) in state.iter_mut().zip(lanes) {
            *lane ^= u64::from_le_bytes(*bytes);
        }
    }

    let mut state = [0; 25];
    with_permutation(|permute| {
        let (blocks, end) = bytes.as_chunks::<RATE>();
        for block in blocks {
            add(&mut state, block.as_chunks().0);
            permute(&mut state);
        }
        let (lanes, rest) = end.as_chunks();
        add(&mut state, lanes);
        let padded = rest.iter().rfold(1, |lane, byte| lane << 8 | u64::from(*byte));
        state[lanes.len()] ^= padded;
        state[RATE / 8 - 1] ^= 1 << 63;
        permute(&mut state);
    });
    let mut hash = [0; 32];
    for (bytes, lane) in hash.as_chunks_mut().0.iter_mut().zip(state) {
        *bytes = lane.to_le_bytes();
    }
    hash
}

fn with_permutation(hash: impl FnOnce(fn(&mut [u64; 25]))) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512vl") {
        // SAFETY: the CPU has the features.
        return hash(|state| unsafe { keccak_avx512::permute(state) });
    }
    Keccak::new().with_f1600(hash)
}

fn log<H: Host>(ctx: &mut Ctx<H>, gas: &mut u64, offset: u64, len: u64, topics: &[U256]) -> Result<(), Status> {
    ctx.require_non_static_call()?;
    charge(gas, 8 * u128::from(len))?;
    let data = operand(&mut ctx.memory, gas, offset, len)?;
    ctx.host.log(&ctx.address, topics, &bytes(&mut ctx.memory)[data]);
    Ok(())
}

/// Take back what a callee left, and return whether it succeeded.
fn settle<H>(ctx: &mut Ctx<H>, gas: &mut u64, result: &CallResult) -> Result<bool, Status> {
    let refund = match result.outcome {
        Outcome::Success => result.refund,
        Outcome::Revert | Outcome::OutOfGas | Outcome::Halt => 0,
        Outcome::OutOfMemory => return Err(Status::OutOfMemory),
        Outcome::InternalError => return Err(Status::InternalError),
    };
    // Only wrong numbers from the host can overflow.
    ctx.refund = ctx.refund.checked_add(refund).ok_or(Status::InternalError)?;
    *gas = gas.checked_add(result.gas_left).ok_or(Status::InternalError)?;
    Ok(result.outcome == Outcome::Success)
}

/// Charge for the account that a call has looked up. Fails if the host did.
fn charge_target<C>(gas: &mut u64, found: &Option<(CallTarget, C)>) -> Result<CallTarget, Status> {
    let (target, _) = found.as_ref().ok_or(Status::InternalError)?;
    charge_if_cold(gas, COLD_ACCOUNT, target.is_cold)?;
    Ok(*target)
}

/// `a`: gas and whose code first, offset and length of the input and of the output last. Returns whether the call
/// succeeded.
fn call_with<H: Host>(
    ctx: &mut Ctx<H>,
    gas: &mut u64,
    kind: CallKind,
    value: U256,
    a: &[U256],
) -> Result<bool, Status> {
    let ([requested_gas, code_address, ..], [.., input_offset, input_len, output_offset, output_len]) = (a, a) else {
        unreachable!("a call has at least six operands")
    };
    let sends = !value.is_zero();
    if kind == CallKind::Call && sends {
        ctx.require_non_static_call()?;
    }
    let input = range(saturated(input_offset), saturated(input_len))?;
    let output = range(saturated(output_offset), saturated(output_len))?;
    let memory_end = input.end.max(output.end) as u64;
    let growth = growth_cost(&ctx.memory, memory_end);
    // Like the EVM, before it knows whether the target is cold.
    charge(gas, growth + if sends { VALUE_TRANSFER } else { 0 })?;
    let code_address = to_address(code_address);
    let skip_cold = charge_warm(gas, COLD_ACCOUNT)?;
    // Not through `access`, so that the answer stays where the host writes it. It is large, and CPUs are slow to read
    // what was just written if they read it in other pieces, as a move does.
    let mut found = ctx.host.call_target(&code_address, skip_cold);
    let target = charge_target(gas, &found)?;
    if let Some(delegate) = target.delegate {
        let skip_cold = charge_warm(gas, COLD_ACCOUNT)?;
        found = ctx.host.call_target(&delegate, skip_cold);
        charge_target(gas, &found)?;
    }
    if kind == CallKind::Call && sends && target.is_empty {
        charge(gas, NEW_ACCOUNT)?;
    }
    // Last, since out of gas goes before out of memory.
    grow_paid(&mut ctx.memory, memory_end, growth)?;

    let passed = all_but_one_64th(*gas).min(saturated(requested_gas));
    *gas -= passed;
    let (address, caller, value) = match kind {
        CallKind::Call | CallKind::StaticCall => (code_address, ctx.address, value),
        CallKind::CallCode => (ctx.address, ctx.address, value),
        CallKind::DelegateCall => (ctx.address, ctx.caller, ctx.value),
    };
    let request = CallRequest {
        kind,
        gas: passed + if sends { STIPEND } else { 0 },
        code_address,
        address,
        caller,
        value,
        input: &bytes(&mut ctx.memory)[input],
        is_static: ctx.is_static || kind == CallKind::StaticCall,
    };
    // `charge_target` returned if there was no answer.
    let (_, callee) = found.unwrap();
    let result = ctx.host.call(&request, callee);
    let succeeded = settle(ctx, gas, &result)?;
    let len = output.len().min(result.output.len());
    bytes(&mut ctx.memory)[output.start..][..len].copy_from_slice(&result.output[..len]);
    ctx.set_returndata(result.output);
    Ok(succeeded)
}

/// Returns what the instruction pushes.
fn create_with<H: Host>(ctx: &mut Ctx<H>, gas: &mut u64, a: [U256; 3], salt: Option<U256>) -> Result<U256, Status> {
    ctx.require_non_static_call()?;
    let (value, offset, len) = (a[0], saturated(&a[1]), saturated(&a[2]));
    if len > MAX_INIT_CODE {
        return Err(Status::InitCodeTooLarge);
    }
    // EIP-3860, and hashing the code for CREATE2.
    charge(gas, words(len) * if salt.is_some() { 2 + 6 } else { 2 })?;
    let init_code = operand(&mut ctx.memory, gas, offset, len)?;
    let passed = all_but_one_64th(*gas);
    *gas -= passed;
    let init_code = &bytes(&mut ctx.memory)[init_code];
    let request = CreateRequest { gas: passed, caller: ctx.address, value, init_code, salt };
    let (result, address) = ctx.host.create(&request);
    let created = address.filter(|_| result.outcome == Outcome::Success);
    settle(ctx, gas, &result)?;
    // The output of a creation that succeeded is the contract's code.
    ctx.set_returndata(if created.is_some() { Vec::new() } else { result.output });
    Ok(created.map_or(U256::ZERO, |address| U256::from_be_slice(&address)))
}

helpers! {
    fn grow_memory(ctx, gas, [end]) {
        grow(&mut ctx.memory, gas, end)
    }

    /// Ends the contract if less than `required` bytes of native stack are left.
    fn check_native_stack(_, _, [required]) {
        if native_stack_left() < required as usize { Err(Status::InternalError) } else { Ok(()) }
    }

    fn keccak256(ctx, gas, [offset, len], a: 1) {
        charge(gas, 6 * words(len))?;
        let data = operand(&mut ctx.memory, gas, offset, len)?;
        a[0] = U256::from_be_bytes(cached_keccak(&bytes(&mut ctx.memory)[data]));
        Ok(())
    }

    fn exp(_, gas, a: 2) {
        charge(gas, 50 * a[1].byte_len() as u128)?;
        a[0] = a[0].wrapping_pow(a[1]);
        Ok(())
    }

    fn calldatacopy(ctx, gas, [to, from, len]) {
        copy(&mut ctx.memory, gas, &ctx.input, [to, from, len])
    }

    fn codecopy(ctx, gas, [to, from, len]) {
        copy(&mut ctx.memory, gas, &ctx.code, [to, from, len])
    }

    fn returndatacopy(ctx, gas, [to, from, len]) {
        // Unlike other sources, this one does not read as zero beyond its end (EIP-211).
        if from.checked_add(len).is_none_or(|end| end > ctx.returndata.len() as u64) {
            return Err(Status::ReturnDataOutOfBounds);
        }
        copy(&mut ctx.memory, gas, &ctx.returndata, [to, from, len])
    }

    fn mcopy(ctx, gas, [to, from, len]) {
        charge(gas, 3 * words(len))?;
        // Growing for the higher one covers both.
        let len = operand(&mut ctx.memory, gas, to.max(from), len)?.len();
        if len > 0 {
            let (to, from) = (to as usize, from as usize);
            bytes(&mut ctx.memory).copy_within(from..from + len, to);
        }
        Ok(())
    }

    /// The operands of `RETURN` and `REVERT`.
    fn output(ctx, gas, [offset, len]) {
        ctx.output = operand(&mut ctx.memory, gas, offset, len)?;
        Ok(())
    }

    fn sload(ctx, gas, a: 1) {
        a[0] = access(gas, COLD_SLOT, |skip_cold| ctx.host.sload(&ctx.address, a[0], skip_cold))?;
        Ok(())
    }

    fn sstore(ctx, gas, a: 2) {
        ctx.require_non_static_call()?;
        // What is left is enough for a cold slot, so the host never has to skip it.
        if *gas <= SSTORE_SENTRY {
            return Err(Status::OutOfGas);
        }
        let stored = ctx.host.sstore(&ctx.address, a[0], a[1]);
        let (cost, refund) = sstore_cost(stored.as_ref().ok_or(Status::InternalError)?, &a[1]);
        ctx.refund += refund;
        charge(gas, cost)
    }

    fn tload(ctx, _, a: 1) {
        a[0] = ctx.host.tload(&ctx.address, a[0]);
        Ok(())
    }

    fn tstore(ctx, _, a: 2) {
        ctx.require_non_static_call()?;
        ctx.host.tstore(&ctx.address, a[0], a[1]);
        Ok(())
    }

    fn log0(ctx, gas, [offset, len]) {
        log(ctx, gas, offset, len, &[])
    }

    fn log1(ctx, gas, [offset, len], topics: 1) {
        log(ctx, gas, offset, len, topics)
    }

    fn log2(ctx, gas, [offset, len], topics: 2) {
        log(ctx, gas, offset, len, topics)
    }

    fn log3(ctx, gas, [offset, len], topics: 3) {
        log(ctx, gas, offset, len, topics)
    }

    fn log4(ctx, gas, [offset, len], topics: 4) {
        log(ctx, gas, offset, len, topics)
    }

    fn balance(ctx, gas, a: 1) {
        a[0] = access(gas, COLD_ACCOUNT, |skip_cold| ctx.host.balance(&to_address(&a[0]), skip_cold))?;
        Ok(())
    }

    fn selfbalance(ctx, _, a: 1) {
        a[0] = ctx.host.balance(&ctx.address, false).ok_or(Status::InternalError)?.0;
        Ok(())
    }

    fn extcodesize(ctx, gas, a: 1) {
        let size = access(gas, COLD_ACCOUNT, |skip_cold| ctx.host.code_size(&to_address(&a[0]), skip_cold))?;
        a[0] = U256::from(size);
        Ok(())
    }

    fn extcodehash(ctx, gas, a: 1) {
        a[0] = access(gas, COLD_ACCOUNT, |skip_cold| ctx.host.code_hash(&to_address(&a[0]), skip_cold))?;
        Ok(())
    }

    fn extcodecopy(ctx, gas, a: 4) {
        let account = to_address(&a[0]);
        let [to, from, len] = [&a[1], &a[2], &a[3]].map(saturated);
        let to = range(to, len)?;
        let growth = growth_cost(&ctx.memory, to.end as u64);
        // Like the EVM, before it knows whether the account is cold.
        charge(gas, 3 * words(len) + growth)?;
        access(gas, COLD_ACCOUNT, |skip_cold| ctx.host.code_size(&account, skip_cold))?;
        // Last, since out of gas goes before out of memory.
        grow_paid(&mut ctx.memory, to.end as u64, growth)?;
        ctx.host.code_copy(&account, from, &mut bytes(&mut ctx.memory)[to]).ok_or(Status::InternalError)
    }

    fn blockhash(ctx, _, a: 1) {
        a[0] = ctx.host.block_hash(a[0]).ok_or(Status::InternalError)?;
        Ok(())
    }

    fn blobhash(ctx, _, a: 1) {
        a[0] = ctx.host.blob_hash(a[0]);
        Ok(())
    }

    fn call(ctx, gas, a: 7) {
        a[0] = U256::from(call_with(ctx, gas, CallKind::Call, a[2], a)?);
        Ok(())
    }

    fn callcode(ctx, gas, a: 7) {
        a[0] = U256::from(call_with(ctx, gas, CallKind::CallCode, a[2], a)?);
        Ok(())
    }

    fn delegatecall(ctx, gas, a: 6) {
        a[0] = U256::from(call_with(ctx, gas, CallKind::DelegateCall, U256::ZERO, a)?);
        Ok(())
    }

    fn staticcall(ctx, gas, a: 6) {
        a[0] = U256::from(call_with(ctx, gas, CallKind::StaticCall, U256::ZERO, a)?);
        Ok(())
    }

    fn create(ctx, gas, a: 3) {
        a[0] = create_with(ctx, gas, *a, None)?;
        Ok(())
    }

    fn create2(ctx, gas, a: 4) {
        a[0] = create_with(ctx, gas, [a[0], a[1], a[2]], Some(a[3]))?;
        Ok(())
    }

    fn selfdestruct(ctx, gas, a: 1) {
        ctx.require_non_static_call()?;
        let target = to_address(&a[0]);
        let skip_cold = u128::from(*gas) < COLD_ACCOUNT;
        let destroyed = ctx.host.selfdestruct(&ctx.address, &target, skip_cold).ok_or(Status::InternalError)?;
        let cold = if destroyed.is_cold { COLD_ACCOUNT } else { 0 };
        let creates = destroyed.had_value && !destroyed.target_exists;
        charge(gas, cold + if creates { NEW_ACCOUNT } else { 0 })
    }

    fn div(a: 2) {
        a[0] = quotient(&a[0], &a[1]);
    }

    /// `MOD`, which is a keyword in Rust.
    fn rem(a: 2) {
        a[0] = a[0].checked_rem(a[1]).unwrap_or(U256::ZERO);
    }

    fn sdiv(a: 2) {
        let magnitude = quotient(&abs_i256(a[0]), &abs_i256(a[1]));
        a[0] = if is_negative_i256(a[0]) != is_negative_i256(a[1]) { magnitude.wrapping_neg() } else { magnitude };
    }

    /// The result has the sign of the dividend.
    fn smod(a: 2) {
        let remainder = abs_i256(a[0]).checked_rem(abs_i256(a[1])).unwrap_or(U256::ZERO);
        a[0] = if is_negative_i256(a[0]) { remainder.wrapping_neg() } else { remainder };
    }

    fn addmod(a: 3) {
        // For a modulus of zero, ruint's `add_mod` and `mul_mod` give zero, like the EVM.
        a[0] = a[0].add_mod(a[1], a[2]);
    }

    fn mulmod(a: 3) {
        a[0] = a[0].mul_mod(a[1], a[2]);
    }

    /// `a`: index of the byte that holds the sign, counted from the lowest, then the number.
    fn signextend(a: 2) {
        a[0] = match u64::try_from(a[0]) {
            Ok(byte @ 0..31) => {
                let bits_above_sign = 8 * (31 - byte as usize);
                (a[1] << bits_above_sign).arithmetic_shr(bits_above_sign)
            }
            _ => a[1],
        };
    }

    fn calldataload(ctx, a: 1) {
        let mut word = [0; 32];
        read(&ctx.input, saturated(&a[0]), &mut word);
        a[0] = U256::from_be_bytes(word);
    }
}

/// What generated code calls a helper for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Purpose {
    Instruction(Instruction),
    NativeStackCheck,
}

impl From<Instruction> for Purpose {
    fn from(instruction: Instruction) -> Purpose {
        Purpose::Instruction(instruction)
    }
}

pub struct Helper {
    pub purpose: Purpose,
    pub address: *const u8,
    /// How many of the operands, topmost first, are passed as numbers. The highest `u64` stands for all beyond.
    pub numbers: usize,
    /// Words that the last argument points to: the other operands, or one for the result if there are none. If zero,
    /// there is no such argument.
    pub words: usize,
    pub takes_ctx: bool,
    /// Takes the gas left, and returns the gas left. It may end the contract.
    pub takes_gas: bool,
}

pub fn table<H: Host>() -> Vec<Helper> {
    // The types make sure that a `Helper` describes its function.
    fn pure<const N: usize>(instruction: Instruction, f: extern "C-unwind" fn(&mut [U256; N])) -> Helper {
        let purpose = instruction.into();
        Helper { purpose, address: f as *const u8, numbers: 0, words: N, takes_ctx: false, takes_gas: false }
    }
    fn with_ctx<H, const N: usize>(
        instruction: Instruction,
        f: extern "C-unwind" fn(&mut Ctx<H>, &mut [U256; N]),
    ) -> Helper {
        let purpose = instruction.into();
        Helper { purpose, address: f as *const u8, numbers: 0, words: N, takes_ctx: true, takes_gas: false }
    }
    fn with_gas<H, const N: usize>(
        instruction: Instruction,
        f: extern "C-unwind" fn(&mut Ctx<H>, u64, &mut [U256; N]) -> u64,
    ) -> Helper {
        on_numbers(instruction, f as *const u8, 0, N)
    }
    fn on_numbers(purpose: impl Into<Purpose>, address: *const u8, numbers: usize, words: usize) -> Helper {
        Helper { purpose: purpose.into(), address, numbers, words, takes_ctx: true, takes_gas: true }
    }
    type Numbers1<H> = extern "C-unwind" fn(&mut Ctx<H>, u64, u64) -> u64;
    fn with_number<H>(purpose: impl Into<Purpose>, f: Numbers1<H>) -> Helper {
        on_numbers(purpose, f as *const u8, 1, 0)
    }
    type Numbers2<H> = extern "C-unwind" fn(&mut Ctx<H>, u64, u64, u64) -> u64;
    fn with_2_numbers<H>(instruction: Instruction, f: Numbers2<H>) -> Helper {
        on_numbers(instruction, f as *const u8, 2, 0)
    }
    type Numbers3<H> = extern "C-unwind" fn(&mut Ctx<H>, u64, u64, u64, u64) -> u64;
    fn with_3_numbers<H>(instruction: Instruction, f: Numbers3<H>) -> Helper {
        on_numbers(instruction, f as *const u8, 3, 0)
    }
    type Numbers2AndWords<H, const N: usize> = extern "C-unwind" fn(&mut Ctx<H>, u64, u64, u64, &mut [U256; N]) -> u64;
    fn with_2_numbers_and_words<H, const N: usize>(instruction: Instruction, f: Numbers2AndWords<H, N>) -> Helper {
        on_numbers(instruction, f as *const u8, 2, N)
    }
    vec![
        pure(Instruction::DIV, div),
        pure(Instruction::SDIV, sdiv),
        pure(Instruction::MOD, rem),
        pure(Instruction::SMOD, smod),
        pure(Instruction::ADDMOD, addmod),
        pure(Instruction::MULMOD, mulmod),
        pure(Instruction::SIGNEXTEND, signextend),
        with_ctx(Instruction::CALLDATALOAD, calldataload::<H>),
        with_number(Instruction::MLOAD, grow_memory::<H>),
        with_number(Instruction::MSTORE, grow_memory::<H>),
        with_number(Instruction::MSTORE8, grow_memory::<H>),
        with_number(Purpose::NativeStackCheck, check_native_stack::<H>),
        with_gas(Instruction::EXP, exp::<H>),
        with_gas(Instruction::SLOAD, sload::<H>),
        with_gas(Instruction::SSTORE, sstore::<H>),
        with_2_numbers_and_words(Instruction::KECCAK256, keccak256::<H>),
        with_gas(Instruction::BALANCE, balance::<H>),
        with_gas(Instruction::SELFBALANCE, selfbalance::<H>),
        with_3_numbers(Instruction::CALLDATACOPY, calldatacopy::<H>),
        with_3_numbers(Instruction::CODECOPY, codecopy::<H>),
        with_3_numbers(Instruction::RETURNDATACOPY, returndatacopy::<H>),
        with_3_numbers(Instruction::MCOPY, mcopy::<H>),
        with_gas(Instruction::EXTCODESIZE, extcodesize::<H>),
        with_gas(Instruction::EXTCODECOPY, extcodecopy::<H>),
        with_gas(Instruction::EXTCODEHASH, extcodehash::<H>),
        with_gas(Instruction::BLOCKHASH, blockhash::<H>),
        with_gas(Instruction::BLOBHASH, blobhash::<H>),
        with_gas(Instruction::TLOAD, tload::<H>),
        with_gas(Instruction::TSTORE, tstore::<H>),
        with_2_numbers(Instruction::LOG0, log0::<H>),
        with_2_numbers_and_words(Instruction::LOG1, log1::<H>),
        with_2_numbers_and_words(Instruction::LOG2, log2::<H>),
        with_2_numbers_and_words(Instruction::LOG3, log3::<H>),
        with_2_numbers_and_words(Instruction::LOG4, log4::<H>),
        with_gas(Instruction::CREATE, create::<H>),
        with_gas(Instruction::CREATE2, create2::<H>),
        with_gas(Instruction::CALL, call::<H>),
        with_gas(Instruction::CALLCODE, callcode::<H>),
        with_gas(Instruction::DELEGATECALL, delegatecall::<H>),
        with_gas(Instruction::STATICCALL, staticcall::<H>),
        with_gas(Instruction::SELFDESTRUCT, selfdestruct::<H>),
        with_2_numbers(Instruction::RETURN, output::<H>),
        with_2_numbers(Instruction::REVERT, output::<H>),
    ]
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::EvmMemory;
    use crate::host::*;
    use ruint::aliases::U512;

    #[derive(Clone, Debug, PartialEq)]
    pub(crate) enum Asked {
        Sload(Address, U256),
        Sstore(Address, U256, U256),
        Tload(Address, U256),
        Tstore(Address, U256, U256),
        Log(Address, Vec<U256>, Vec<u8>),
        Balance(Address),
        CodeSize(Address),
        CodeHash(Address),
        /// Offset, and how many bytes.
        CodeCopy(Address, u64, usize),
        BlockHash(U256),
        BlobHash(U256),
        Selfdestruct(Address, Address),
        CallTarget(Address),
        /// Gas, then whose code, ADDRESS and CALLER in the called code, value, input, whether it is static.
        Call(CallKind, u64, [Address; 3], U256, Vec<u8>, bool),
        /// Gas, caller, value, init code, salt.
        Create(u64, Address, U256, Vec<u8>, Option<U256>),
    }

    /// Gives the answers it was set up with, and records what it was asked.
    pub(crate) struct Mock {
        pub(crate) is_cold: bool,
        /// `had_value` and `target_exists` of `Destroyed`.
        pub(crate) destroyed: (bool, bool),
        /// `original` and `previous` of `Stored`.
        pub(crate) stored: (U256, U256),
        /// `is_empty` of `CallTarget`, and whether it has a delegate, which then is cold or not.
        pub(crate) target: (bool, Option<bool>),
        /// How calls and creations end.
        pub(crate) result: CallResult,
        pub(crate) created: Option<Address>,
        /// Index of the question that the host fails to answer.
        pub(crate) fails_at: Option<usize>,
        /// Then it panics instead.
        pub(crate) panics: bool,
        /// Least native stack left when asked.
        pub(crate) native_stack: usize,
        pub(crate) asked: Vec<Asked>,
        /// Runs whenever the mock is asked something.
        pub(crate) nested: Option<Box<dyn FnMut()>>,
    }

    /// The value of everything that is read, except code sizes and code.
    pub(crate) const ANSWER: U256 = U256::from_limbs([1, 2, 3, 4]);
    const CODE_SIZE: u64 = 0xc0de;
    const CODE_BYTE: u8 = 0xc0;

    impl Mock {
        fn ask(&mut self, asked: Asked) {
            self.asked.push(asked);
            if let Some(run) = &mut self.nested {
                run();
            }
        }

        fn answer<T>(&mut self, asked: Asked, answer: T) -> Option<T> {
            self.ask(asked);
            self.native_stack = self.native_stack.min(native_stack_left());
            if self.fails_at != Some(self.asked.len() - 1) {
                return Some(answer);
            }
            if self.panics {
                std::panic::resume_unwind(Box::new("the host panics")); // prints nothing, unlike `panic!`
            }
            None
        }
    }

    impl Host for Mock {
        type Callee = Address;

        fn sload(&mut self, address: &Address, key: U256, _: bool) -> Option<(U256, bool)> {
            self.answer(Asked::Sload(*address, key), (ANSWER, self.is_cold))
        }
        fn sstore(&mut self, address: &Address, key: U256, value: U256) -> Option<Stored> {
            let stored = Stored { original: self.stored.0, previous: self.stored.1, is_cold: self.is_cold };
            self.answer(Asked::Sstore(*address, key, value), stored)
        }
        fn tload(&mut self, address: &Address, key: U256) -> U256 {
            self.ask(Asked::Tload(*address, key));
            ANSWER
        }
        fn tstore(&mut self, address: &Address, key: U256, value: U256) {
            self.ask(Asked::Tstore(*address, key, value));
        }
        fn log(&mut self, address: &Address, topics: &[U256], data: &[u8]) {
            self.ask(Asked::Log(*address, topics.to_vec(), data.to_vec()));
        }
        fn balance(&mut self, account: &Address, _: bool) -> Option<(U256, bool)> {
            self.answer(Asked::Balance(*account), (ANSWER, self.is_cold))
        }
        fn code_size(&mut self, account: &Address, _: bool) -> Option<(u64, bool)> {
            self.answer(Asked::CodeSize(*account), (CODE_SIZE, self.is_cold))
        }
        fn code_hash(&mut self, account: &Address, _: bool) -> Option<(U256, bool)> {
            self.answer(Asked::CodeHash(*account), (ANSWER, self.is_cold))
        }
        fn code_copy(&mut self, account: &Address, offset: u64, to: &mut [u8]) -> Option<()> {
            to.fill(CODE_BYTE);
            self.answer(Asked::CodeCopy(*account, offset, to.len()), ())
        }
        fn block_hash(&mut self, number: U256) -> Option<U256> {
            self.answer(Asked::BlockHash(number), ANSWER)
        }
        fn blob_hash(&mut self, index: U256) -> U256 {
            self.ask(Asked::BlobHash(index));
            ANSWER
        }
        fn call_target(&mut self, account: &Address, _: bool) -> Option<(CallTarget, Address)> {
            let (is_empty, delegate_is_cold) = self.target;
            let target = if *account == DELEGATE {
                CallTarget { is_cold: delegate_is_cold.unwrap(), is_empty: false, delegate: None }
            } else {
                CallTarget { is_cold: self.is_cold, is_empty, delegate: delegate_is_cold.map(|_| DELEGATE) }
            };
            self.answer(Asked::CallTarget(*account), (target, *account))
        }
        fn call(&mut self, r: &CallRequest, callee: Address) -> CallResult {
            assert_eq!(self.asked.last(), Some(&Asked::CallTarget(callee)));
            let accounts = [r.code_address, r.address, r.caller];
            self.ask(Asked::Call(r.kind, r.gas, accounts, r.value, r.input.to_vec(), r.is_static));
            self.result.clone()
        }
        fn create(&mut self, r: &CreateRequest) -> (CallResult, Option<Address>) {
            self.ask(Asked::Create(r.gas, r.caller, r.value, r.init_code.to_vec(), r.salt));
            (self.result.clone(), self.created)
        }
        fn selfdestruct(&mut self, address: &Address, target: &Address, _: bool) -> Option<Destroyed> {
            let (had_value, target_exists) = self.destroyed;
            let destroyed = Destroyed { is_cold: self.is_cold, had_value, target_exists };
            self.answer(Asked::Selfdestruct(*address, *target), destroyed)
        }
    }

    const GAS: u64 = 1_000_000;
    /// Words in the region for EVM memory.
    const REGION: usize = 64;
    pub(crate) const ADDRESS: Address = [0xad; 20];
    pub(crate) const CALLER: Address = [0xca; 20];
    const DELEGATE: Address = [0xde; 20];

    const NONE: U256 = U256::ZERO;
    const ALL: U256 = U256::MAX;
    // Operands use all 256 bits, so that a lost part shows.
    const KEY: U256 = U256::from_limbs([5, 6, 7, 8]);
    const VALUE: U256 = U256::from_limbs([9, 10, 11, 12]);

    /// `ACCOUNT`, with bits above the address that do not count.
    const ACCOUNT_WORD: U256 =
        U256::from_limbs([0x0102030405060708, 0x090a0b0c0d0e0f10, 0xffffffff_11121314, u64::MAX]);
    const ACCOUNT: Address = [0x11, 0x12, 0x13, 0x14, 9, 10, 11, 12, 13, 14, 15, 16, 1, 2, 3, 4, 5, 6, 7, 8];

    fn word(n: u64) -> U256 {
        U256::from(n)
    }

    pub(crate) fn with_ctx(f: impl FnOnce(&mut Ctx<Mock>)) {
        let mut region = vec![0xff; 32 * (REGION + 1)];
        let aligned = region.as_ptr().align_offset(32);
        let memory = EvmMemory::new(&mut region[aligned..][..32 * REGION]);
        let frame = Frame {
            gas: GAS,
            address: ADDRESS,
            caller: CALLER,
            value: ANSWER,
            input: b"input",
            is_static: false,
            env: &Env::default(),
        };
        f(&mut Ctx::new(&mut mock(), memory.start_call(), b"code", &[], &frame));
    }

    pub(crate) fn mock() -> Mock {
        Mock {
            is_cold: false,
            destroyed: (false, false),
            stored: (U256::ZERO, U256::ZERO),
            target: (false, None),
            result: CallResult { outcome: Outcome::Success, gas_left: 0, refund: 0, output: Vec::new() },
            created: None,
            fails_at: None,
            panics: false,
            native_stack: usize::MAX,
            asked: Vec::new(),
            nested: None,
        }
    }

    type Call = fn(&mut Ctx<Mock>, u64) -> (u64, U256);

    /// Calls a helper with the operands, and returns its result with the gas.
    macro_rules! on {
        ($helper:expr, $($operand:expr),*) => {
            (|ctx, gas| {
                let mut a = [$($operand),*];
                ($helper(ctx, gas, &mut a), a[0])
            }) as Call
        };
    }

    /// The same for helpers that take numbers first.
    macro_rules! on_range {
        ($helper:expr, $offset:expr, $len:expr $(, $topics:expr)?) => {
            (|ctx, gas| ($helper(ctx, gas, $offset, $len $(, &mut $topics)?), NONE)) as Call
        };
    }

    /// Runs with exactly the gas it costs, and with one less.
    fn costs(call: Call, cost: u64, set_up: impl Fn(&mut Ctx<Mock>)) {
        with_ctx(|ctx| {
            set_up(ctx);
            assert_eq!((call(ctx, cost).0, ctx.status), (0, Status::Running));
        });
        if cost > 0 {
            with_ctx(|ctx| {
                set_up(ctx);
                call(ctx, cost - 1);
                assert_eq!(ctx.status, Status::OutOfGas);
            });
        }
    }

    #[test]
    fn growing_costs_what_the_evm_charges() {
        with_ctx(|ctx| {
            assert_eq!(grow_memory(ctx, GAS, 1), GAS - 3);
            assert_eq!(grow_memory(ctx, GAS, 32), GAS);
            assert_eq!(grow_memory(ctx, GAS, 33), GAS - 3);
            assert_eq!(grow_memory(ctx, GAS, 0), GAS);
            // 3 * 64 + 64 * 64 / 512, less the 6 paid.
            assert_eq!(grow_memory(ctx, GAS, 2048), GAS - 194);
            assert_eq!((ctx.status, ctx.memory.size()), (Status::Running, 2048));
        });
    }

    #[test]
    fn out_of_gas_comes_before_out_of_memory() {
        let end = 32 * REGION as u64 + 1;
        let cost = 3 * 65 + 65 * 65 / 512;
        with_ctx(|ctx| {
            grow_memory(ctx, cost - 1, end);
            assert_eq!((ctx.status, ctx.memory.size()), (Status::OutOfGas, 0));
        });
        with_ctx(|ctx| {
            grow_memory(ctx, cost, end);
            assert_eq!((ctx.status, ctx.memory.size()), (Status::OutOfMemory, 0));
        });
    }

    #[test]
    fn copies_read_zero_beyond_the_source() {
        with_ctx(|ctx| {
            // Two words of memory, one word copied.
            assert_eq!(calldatacopy(ctx, GAS, 30, 2, 10), GAS - 6 - 3);
            assert_eq!(bytes(&mut ctx.memory)[28..42], *b"\0\0put\0\0\0\0\0\0\0\0\0");
            grow_memory(ctx, GAS, 96);
            for from in [4, 5, 1 << 32, u64::MAX] {
                bytes(&mut ctx.memory).fill(7);
                assert_eq!(codecopy(ctx, GAS, 1, from, 70), GAS - 9);
                assert_eq!(bytes(&mut ctx.memory)[..72], [&[7][..], &[0; 70], &[7]].concat());
            }
            assert_eq!(codecopy(ctx, GAS, 0, 1, 2), GAS - 3);
            assert_eq!(bytes(&mut ctx.memory)[..3], *b"od\0");
        });
    }

    #[test]
    fn returndatacopy_stays_within_the_data() {
        for (from, len, status) in [
            (0, 40, Status::Running),
            (7, 33, Status::Running),
            (40, 0, Status::Running),
            (41, 0, Status::ReturnDataOutOfBounds),
            (8, 33, Status::ReturnDataOutOfBounds),
            (u64::MAX, 0, Status::ReturnDataOutOfBounds),
            (u64::MAX, 1, Status::ReturnDataOutOfBounds),
            (1, u64::MAX, Status::ReturnDataOutOfBounds),
        ] {
            with_ctx(|ctx| {
                let data: Vec<u8> = (0..40).collect();
                ctx.set_returndata(data.clone());
                let gas = returndatacopy(ctx, GAS, 1, from, len);
                assert_eq!((ctx.status, &ctx.returndata), (status, &data));
                if status == Status::Running {
                    let words = len.div_ceil(32);
                    // The copy starts at byte 1, but still ends in the same word.
                    assert_eq!(GAS - gas, 3 * words + 3 * words);
                    if len > 0 {
                        let (from, len) = (from as usize, len as usize);
                        assert_eq!(bytes(&mut ctx.memory)[1..][..len], data[from..][..len]);
                    }
                }
            });
        }
    }

    #[test]
    fn mcopy_ranges_may_overlap() {
        with_ctx(|ctx| {
            calldatacopy(ctx, GAS, 0, 0, 5);
            assert_eq!(mcopy(ctx, GAS, 2, 0, 5), GAS - 3);
            assert_eq!(bytes(&mut ctx.memory)[..8], *b"ininput\0");
            assert_eq!(mcopy(ctx, GAS, 0, 2, 5), GAS - 3);
            assert_eq!(bytes(&mut ctx.memory)[..8], *b"inputut\0");
            // Reading grows memory too.
            assert_eq!(mcopy(ctx, GAS, 30, 40, 1), GAS - 3 - 3);
            assert_eq!((bytes(&mut ctx.memory)[30], ctx.memory.size()), (0, 64));
        });
    }

    #[test]
    fn output_covers_the_named_bytes() {
        with_ctx(|ctx| {
            assert_eq!(output(ctx, GAS, 31, 2), GAS - 6);
            assert_eq!((ctx.output.clone(), ctx.memory.size()), (31..33, 64));
            output(ctx, GAS, u64::MAX, 0);
            assert_eq!((ctx.output.clone(), ctx.status), (0..0, Status::Running));
        });
    }

    #[test]
    fn hashes_inputs_of_any_length() {
        // Up to two whole blocks: a block has 136 bytes.
        let input: Vec<u8> = (0..=272).map(|i| i as u8).collect();
        for len in 0..=input.len() {
            assert_eq!(keccak(&input[..len]), revm::primitives::keccak256(&input[..len]).0, "{len}");
        }
    }

    #[test]
    fn keccak256_and_exp() {
        with_ctx(|ctx| {
            let empty = "0xc5d2460186f7233c927e7db2dcc703c0e500b653ca82273b7bfad8045d85a470".parse().unwrap();
            let mut a = [NONE];
            assert_eq!(keccak256(ctx, GAS, u64::MAX, 0, &mut a), GAS);
            assert_eq!((a[0], ctx.memory.size()), (empty, 0));
            calldatacopy(ctx, GAS, 0, 0, 5);
            assert_eq!(keccak256(ctx, GAS, 2, 33, &mut a), GAS - 12 - 3);
            let hashed = [&b"put"[..], &[0; 30]].concat();
            assert_eq!((a[0], ctx.memory.size()), (U256::from_be_bytes(keccak(&hashed)), 64));
            for (base, exponent, result, cost) in
                [(3, 0, word(1), 0), (3, 5, word(243), 50), (2, 256, word(0), 100), (0, 0, word(1), 0)]
            {
                let mut a = [word(base), word(exponent)];
                assert_eq!((exp(ctx, GAS, &mut a), a[0]), (GAS - cost, result));
            }
            let mut a = [word(2), U256::from(1u128 << 64)];
            assert_eq!((exp(ctx, GAS, &mut a), a[0]), (GAS - 450, word(0)));
            exp(ctx, 49, &mut [word(3), word(5)]);
            assert_eq!(ctx.status, Status::OutOfGas);
        });
    }

    type Arithmetic<const N: usize> = extern "C-unwind" fn(&mut [U256; N]);

    fn compute<const N: usize>(helper: Arithmetic<N>, mut a: [U256; N]) -> U256 {
        helper(&mut a);
        a[0]
    }

    /// Numbers whose limbs, signs and sizes differ.
    fn numbers() -> Vec<U256> {
        let powers = [0_usize, 1, 2, 63, 64, 65, 127, 128, 192, 254, 255].into_iter().map(|n| word(1) << n);
        let around = powers.flat_map(|p| [p - word(1), p, p + word(1), p.wrapping_neg()]);
        around.chain([word(10), KEY, VALUE, KEY << 190, ACCOUNT_WORD]).collect()
    }

    #[test]
    fn division() {
        for a in numbers() {
            assert_eq!((compute(div, [a, NONE]), compute(rem, [a, NONE])), (NONE, NONE));
            assert_eq!((compute(sdiv, [a, NONE]), compute(smod, [a, NONE])), (NONE, NONE));
            for b in numbers().into_iter().filter(|b| !b.is_zero()) {
                let (quotient, remainder) = (compute(div, [a, b]), compute(rem, [a, b]));
                assert!(remainder < b);
                assert_eq!(quotient.checked_mul(b).unwrap().checked_add(remainder), Some(a), "{a} {b}");

                let (quotient, remainder) = (compute(sdiv, [a, b]), compute(smod, [a, b]));
                // The second check alone leaves room for wrong quotients: multiplying by an even `b` loses high bits.
                let magnitude = compute(div, [abs_i256(a), abs_i256(b)]);
                let expected = if a.bit(255) == b.bit(255) { magnitude } else { magnitude.wrapping_neg() };
                assert_eq!(quotient, expected, "{a} {b}");
                assert_eq!(quotient.wrapping_mul(b).wrapping_add(remainder), a, "{a} {b}");
            }
        }
    }

    #[test]
    fn signed_division_rounds_towards_zero() {
        let signed = |n: i64| if n < 0 { word(n.unsigned_abs()).wrapping_neg() } else { word(n as u64) };
        for (a, b, quotient, remainder) in
            [(7, 2, 3, 1), (-7, 2, -3, -1), (7, -2, -3, 1), (-7, -2, 3, -1), (-6, 2, -3, 0)]
        {
            let operands = [signed(a), signed(b)];
            assert_eq!((compute(sdiv, operands), compute(smod, operands)), (signed(quotient), signed(remainder)));
        }
        // The only quotient that does not fit.
        let lowest = word(1) << 255;
        assert_eq!((compute(sdiv, [lowest, ALL]), compute(smod, [lowest, ALL])), (lowest, NONE));
    }

    #[test]
    fn addmod_and_mulmod_do_not_overflow() {
        for a in numbers() {
            for b in numbers() {
                assert_eq!((compute(addmod, [a, b, NONE]), compute(mulmod, [a, b, NONE])), (NONE, NONE));
                for m in numbers().into_iter().filter(|m| !m.is_zero()) {
                    let [x, y, z] = [a, b, m].map(U512::from);
                    assert_eq!(U512::from(compute(addmod, [a, b, m])), (x + y) % z, "{a} {b} {m}");
                    assert_eq!(U512::from(compute(mulmod, [a, b, m])), x * y % z, "{a} {b} {m}");
                }
            }
        }
    }

    #[test]
    fn signextend_copies_the_sign_upwards() {
        for x in numbers() {
            for byte in 0..32 {
                let mut extended = x.to_le_bytes::<32>();
                let sign = if extended[byte] >= 0x80 { 0xff } else { 0 };
                extended[byte + 1..].fill(sign);
                assert_eq!(compute(signextend, [word(byte as u64), x]), U256::from_le_bytes(extended));
            }
            for byte in [word(32), word(1 << 32), word(1) << 64, word(1) << 255, ALL] {
                assert_eq!(compute(signextend, [byte, x]), x);
            }
        }
    }

    #[test]
    fn calldataload_reads_zero_beyond_the_input() {
        const INPUT: &[u8] = b"an input that is a little longer than a word";
        let padded = [INPUT, &[0; 64]].concat();
        let end = INPUT.len();
        let near = (0..=end + 32).map(|offset| (word(offset as u64), &padded[offset..][..32]));
        let far = [word(u64::MAX), word(1) << 64, word(1) << 255, ALL].map(|offset| (offset, &padded[end..][..32]));
        for (offset, expected) in near.chain(far) {
            with_ctx(|ctx| {
                ctx.input = INPUT.into();
                let mut a = [offset];
                calldataload(ctx, &mut a);
                assert_eq!((a[0], ctx.status), (U256::from_be_slice(expected), Status::Running));
            });
        }
    }

    /// Calls a helper on the first `len` bytes of EVM memory.
    type OnBytes = fn(&mut Ctx<Mock>, u64, u64) -> u64;
    /// With the cost of each word.
    const PER_WORD: [(OnBytes, u64); 4] = [
        (|ctx, gas, len| calldatacopy(ctx, gas, 0, 0, len), 3),
        (|ctx, gas, len| codecopy(ctx, gas, 0, 0, len), 3),
        (|ctx, gas, len| mcopy(ctx, gas, 0, 0, len), 3),
        (|ctx, gas, len| keccak256(ctx, gas, 0, len, &mut [NONE]), 6),
    ];

    #[test]
    fn every_word_costs_gas() {
        let region = 32 * REGION as u64;
        for (helper, per_word) in PER_WORD {
            for len in [0, 1, 31, 32, 33, 64, 65, region] {
                let cost = per_word * len.div_ceil(32);
                with_ctx(|ctx| {
                    grow_memory(ctx, GAS, region);
                    assert_eq!((helper(ctx, cost, len), ctx.status), (0, Status::Running));
                    if cost > 0 {
                        helper(ctx, cost - 1, len);
                        assert_eq!(ctx.status, Status::OutOfGas);
                    }
                });
            }
            // Out of gas comes before out of memory, whichever cost is short.
            let cost = 65 * per_word + 3 * 65 + 65 * 65 / 512;
            for (gas, status) in [(cost - 1, Status::OutOfGas), (cost, Status::OutOfMemory)] {
                with_ctx(|ctx| {
                    helper(ctx, gas, region + 1);
                    assert_eq!(ctx.status, status);
                });
            }
        }
    }

    #[test]
    fn offsets_of_empty_operands_do_not_matter() {
        with_ctx(|ctx| {
            for f in [calldatacopy, codecopy, mcopy] {
                assert_eq!(f(ctx, 0, u64::MAX, u64::MAX, 0), 0);
            }
            assert_eq!((ctx.status, ctx.memory.size()), (Status::Running, 0));
        });
    }

    #[test]
    fn huge_operands_run_out_of_gas() {
        let fails = |f: &dyn Fn(&mut Ctx<Mock>)| {
            with_ctx(|ctx| {
                f(ctx);
                assert_eq!((ctx.status, ctx.memory.size()), (Status::OutOfGas, 0));
            })
        };
        for h in [u64::MAX, u64::MAX - 31] {
            for (offset, len) in [(h, 1), (0, h), (1, h)] {
                fails(&|ctx| _ = keccak256(ctx, u64::MAX, offset, len, &mut [NONE]));
                fails(&|ctx| _ = output(ctx, u64::MAX, offset, len));
                for f in [calldatacopy, codecopy, mcopy] {
                    fails(&|ctx| _ = f(ctx, u64::MAX, offset, 0, len));
                }
            }
            fails(&|ctx| _ = mcopy(ctx, u64::MAX, 0, h, 1));
        }
    }

    /// What reads one word: cost if warm and if cold, what the host is asked, and the result.
    fn all_reads() -> [(Call, u64, u64, Asked, U256); 8] {
        [
            (on!(sload, KEY), 100, 2100, Asked::Sload(ADDRESS, KEY), ANSWER),
            (on!(balance, ACCOUNT_WORD), 100, 2600, Asked::Balance(ACCOUNT), ANSWER),
            (on!(extcodesize, ACCOUNT_WORD), 100, 2600, Asked::CodeSize(ACCOUNT), word(CODE_SIZE)),
            (on!(extcodehash, ACCOUNT_WORD), 100, 2600, Asked::CodeHash(ACCOUNT), ANSWER),
            (on!(selfbalance, KEY), 0, 0, Asked::Balance(ADDRESS), ANSWER),
            (on!(tload, KEY), 0, 0, Asked::Tload(ADDRESS, KEY), ANSWER),
            (on!(blockhash, KEY), 0, 0, Asked::BlockHash(KEY), ANSWER),
            (on!(blobhash, KEY), 0, 0, Asked::BlobHash(KEY), ANSWER),
        ]
    }

    /// What changes state: cost if warm and if cold, and what the host is asked.
    fn all_writes() -> [(Call, u64, u64, Asked); 7] {
        let three = on_range!(log3, 0, 0, [KEY, VALUE, word(3)]);
        let four = on_range!(log4, u64::MAX, 0, [KEY, VALUE, word(3), word(4)]);
        [
            (on!(sstore, KEY, VALUE), 20_000, 22_100, Asked::Sstore(ADDRESS, KEY, VALUE)),
            (on!(tstore, KEY, VALUE), 0, 0, Asked::Tstore(ADDRESS, KEY, VALUE)),
            (on_range!(log0, 0, 2), 19, 19, Asked::Log(ADDRESS, vec![], vec![0, 0])),
            (on_range!(log2, 0, 0, [KEY, VALUE]), 0, 0, Asked::Log(ADDRESS, vec![KEY, VALUE], vec![])),
            (three, 0, 0, Asked::Log(ADDRESS, vec![KEY, VALUE, word(3)], vec![])),
            (four, 0, 0, Asked::Log(ADDRESS, vec![KEY, VALUE, word(3), word(4)], vec![])),
            (on!(selfdestruct, ACCOUNT_WORD), 0, 2600, Asked::Selfdestruct(ADDRESS, ACCOUNT)),
        ]
    }

    #[test]
    fn reads() {
        for (call, warm, cold, asked, result) in all_reads() {
            for (is_cold, cost) in [(false, warm), (true, cold)] {
                costs(call, cost, |ctx| ctx.host.is_cold = is_cold);
            }
            with_ctx(|ctx| {
                // Allowed in a static call.
                ctx.is_static = true;
                assert_eq!((call(ctx, 5000).1, ctx.status), (result, Status::Running));
                assert_eq!(ctx.host.asked, [asked]);
            });
        }
    }

    #[test]
    fn writes() {
        for (call, warm, cold, asked) in all_writes() {
            for (is_cold, cost) in [(false, warm), (true, cold)] {
                costs(call, cost, |ctx| ctx.host.is_cold = is_cold);
            }
            with_ctx(|ctx| {
                call(ctx, 50_000);
                assert_eq!((ctx.status, &ctx.host.asked[..]), (Status::Running, &[asked][..]));
            });
            with_ctx(|ctx| {
                ctx.is_static = true;
                call(ctx, 50_000);
                assert_eq!((ctx.status, ctx.host.asked.len()), (Status::StaticViolation, 0));
            });
        }
    }

    #[test]
    fn a_failing_host_ends_the_execution() {
        let copy = on!(extcodecopy, ACCOUNT_WORD, word(0), word(0), word(1));
        let calls = all_reads().map(|r| r.0).into_iter().chain(all_writes().map(|w| w.0));
        for (call, question) in calls.map(|call| (call, 0)).chain([(copy, 0), (copy, 1)]) {
            with_ctx(|ctx| {
                ctx.host.fails_at = Some(question);
                call(ctx, 50_000);
                let status = match ctx.host.asked[question] {
                    // These cannot fail.
                    Asked::Tload(..) | Asked::Tstore(..) | Asked::Log(..) | Asked::BlobHash(_) => Status::Running,
                    _ => Status::InternalError,
                };
                assert_eq!((ctx.status, ctx.host.asked.len()), (status, question + 1));
            });
        }
    }

    /// Every combination of zero and different values: cost and refund.
    #[test]
    fn sstore_costs_and_refunds() {
        for (original, previous, new, cost, refund) in [
            (0, 0, 0, 100, 0),
            (0, 0, 1, 20_000, 0),
            (0, 1, 0, 100, 19_900),
            (0, 1, 1, 100, 0),
            (0, 1, 2, 100, 0),
            (1, 0, 0, 100, 0),
            (1, 0, 1, 100, -2000),
            (1, 0, 2, 100, -4800),
            (1, 1, 0, 2900, 4800),
            (1, 1, 1, 100, 0),
            (1, 1, 2, 2900, 0),
            (1, 2, 0, 100, 4800),
            (1, 2, 1, 100, 2800),
            (1, 2, 2, 100, 0),
            (1, 2, 3, 100, 0),
        ] {
            // The values differ only in their highest bits.
            let value = |n: u64| word(n) << 192;
            for (is_cold, cost) in [(false, cost), (true, cost + 2100)] {
                with_ctx(|ctx| {
                    (ctx.host.is_cold, ctx.refund) = (is_cold, 7);
                    ctx.host.stored = (value(original), value(previous));
                    let gas = sstore(ctx, 50_000, &mut [KEY, value(new)]);
                    assert_eq!((50_000 - gas, ctx.refund), (cost, 7 + refund), "{original} {previous} {new}");
                });
            }
        }
    }

    #[test]
    fn sstore_needs_more_than_the_stipend() {
        for (gas, status, asked) in [(2300, Status::OutOfGas, 0), (2301, Status::Running, 1)] {
            with_ctx(|ctx| {
                sstore(ctx, gas, &mut [word(1), word(0)]);
                assert_eq!((ctx.status, ctx.host.asked.len()), (status, asked));
            });
        }
    }

    #[test]
    fn logs_carry_the_named_bytes() {
        with_ctx(|ctx| {
            grow_memory(ctx, 1000, 64);
            bytes(&mut ctx.memory)[30..34].copy_from_slice(b"data");
            // The second word was paid for already.
            assert_eq!(log1(ctx, 1000, 30, 4, &mut [word(9)]), 1000 - 32);
            assert_eq!(ctx.host.asked, [Asked::Log(ADDRESS, vec![word(9)], b"data".to_vec())]);
        });
    }

    #[test]
    fn extcodecopy_costs() {
        for (is_cold, access) in [(false, 100), (true, 2600)] {
            for (call, cost) in [
                (on!(extcodecopy, ACCOUNT_WORD, U256::MAX, word(0), word(0)), 0),
                (on!(extcodecopy, ACCOUNT_WORD, word(0), word(0), word(64)), 6 + 6),
                (on!(extcodecopy, ACCOUNT_WORD, word(0), word(0), word(65)), 9 + 9),
            ] {
                costs(call, access + cost, |ctx| ctx.host.is_cold = is_cold);
            }
        }
    }

    #[test]
    fn extcodecopy_writes_only_the_named_bytes() {
        for (from, offset) in [(word(9), 9), (U256::from(1u128 << 64), u64::MAX), (U256::MAX, u64::MAX)] {
            with_ctx(|ctx| {
                extcodecopy(ctx, 5000, &mut [ACCOUNT_WORD, word(1), from, word(33)]);
                let expected = [&[0][..], &[CODE_BYTE; 33], &[0; 30]].concat();
                assert_eq!(bytes(&mut ctx.memory), expected);
                assert_eq!(ctx.host.asked, [Asked::CodeSize(ACCOUNT), Asked::CodeCopy(ACCOUNT, offset, 33)]);
            });
        }
    }

    #[test]
    fn logs_and_extcodecopy_run_out_of_gas_before_memory() {
        const LEN: u64 = 32 * REGION as u64 + 1;
        let growing = 3 * 65 + 65 * 65 / 512;
        let calls: [(Call, u64); 2] = [
            (on!(extcodecopy, ACCOUNT_WORD, word(0), word(0), word(LEN)), 3 * 65 + 100 + growing),
            (on_range!(log0, 0, LEN), 8 * LEN + growing),
        ];
        for (call, cost) in calls {
            for (gas, status) in [(cost - 1, Status::OutOfGas), (cost, Status::OutOfMemory)] {
                with_ctx(|ctx| {
                    call(ctx, gas);
                    assert_eq!(ctx.status, status);
                });
            }
        }
    }

    #[test]
    fn huge_operands_of_logs_and_extcodecopy_run_out_of_gas() {
        for h in [word(u64::MAX), U256::from(1u128 << 64), U256::MAX] {
            for (a, b) in [(h, word(1)), (word(0), h)] {
                with_ctx(|ctx| {
                    log0(ctx, u64::MAX, saturated(&a), saturated(&b));
                    assert_eq!((ctx.status, ctx.host.asked.len()), (Status::OutOfGas, 0));
                });
                with_ctx(|ctx| {
                    extcodecopy(ctx, u64::MAX, &mut [ACCOUNT_WORD, a, word(0), b]);
                    assert_eq!((ctx.status, ctx.memory.size()), (Status::OutOfGas, 0));
                });
            }
        }
    }

    #[test]
    fn selfdestruct_pays_for_a_new_account() {
        for (had_value, target_exists, cost) in
            [(false, false, 0), (false, true, 0), (true, true, 0), (true, false, 25_000)]
        {
            for (is_cold, cost) in [(false, cost), (true, cost + 2600)] {
                costs(on!(selfdestruct, ACCOUNT_WORD), cost, |ctx| {
                    (ctx.host.is_cold, ctx.host.destroyed) = (is_cold, (had_value, target_exists));
                });
            }
        }
    }

    #[test]
    fn calls_cost_what_the_target_and_the_value_ask_for() {
        let calls = [
            (on!(call, ALL, ACCOUNT_WORD, NONE, NONE, NONE, NONE, NONE), false, false),
            (on!(call, ALL, ACCOUNT_WORD, VALUE, NONE, NONE, NONE, NONE), true, true),
            (on!(callcode, ALL, ACCOUNT_WORD, NONE, NONE, NONE, NONE, NONE), false, false),
            (on!(callcode, ALL, ACCOUNT_WORD, VALUE, NONE, NONE, NONE, NONE), true, false),
            (on!(delegatecall, ALL, ACCOUNT_WORD, NONE, NONE, NONE, NONE), false, false),
            (on!(staticcall, ALL, ACCOUNT_WORD, NONE, NONE, NONE, NONE), false, false),
        ];
        for (call, sends, may_create) in calls {
            for (is_cold, access) in [(false, 100), (true, 2600)] {
                for (delegate, more) in [(None, 0), (Some(false), 100), (Some(true), 2600)] {
                    for is_empty in [false, true] {
                        let transfer = if sends { 9000 } else { 0 };
                        let creation = if may_create && is_empty { 25_000 } else { 0 };
                        costs(call, access + more + transfer + creation, |ctx| {
                            (ctx.host.is_cold, ctx.host.target) = (is_cold, (is_empty, delegate));
                        });
                    }
                }
            }
        }
    }

    #[test]
    fn calls_request_what_the_evm_would_run() {
        let input = |ctx: &mut Ctx<Mock>| {
            grow_memory(ctx, GAS, 32);
            bytes(&mut ctx.memory)[3..8].copy_from_slice(b"input");
        };
        let calls = [
            (
                on!(call, word(500), ACCOUNT_WORD, VALUE, word(3), word(5), NONE, NONE),
                Asked::Call(CallKind::Call, 2800, [ACCOUNT, ACCOUNT, ADDRESS], VALUE, b"input".to_vec(), false),
            ),
            (
                on!(callcode, word(500), ACCOUNT_WORD, VALUE, word(3), word(5), NONE, NONE),
                Asked::Call(CallKind::CallCode, 2800, [ACCOUNT, ADDRESS, ADDRESS], VALUE, b"input".to_vec(), false),
            ),
            (
                on!(call, word(500), ACCOUNT_WORD, NONE, word(3), word(5), NONE, NONE),
                Asked::Call(CallKind::Call, 500, [ACCOUNT, ACCOUNT, ADDRESS], NONE, b"input".to_vec(), false),
            ),
            (
                on!(delegatecall, word(500), ACCOUNT_WORD, word(3), word(5), NONE, NONE),
                Asked::Call(CallKind::DelegateCall, 500, [ACCOUNT, ADDRESS, CALLER], ANSWER, b"input".to_vec(), false),
            ),
            (
                on!(staticcall, word(500), ACCOUNT_WORD, word(3), word(5), NONE, NONE),
                Asked::Call(CallKind::StaticCall, 500, [ACCOUNT, ACCOUNT, ADDRESS], NONE, b"input".to_vec(), true),
            ),
        ];
        for (n, (call, mut asked)) in calls.into_iter().enumerate() {
            for in_static in [false, true] {
                with_ctx(|ctx| {
                    input(ctx);
                    ctx.is_static = in_static;
                    let (gas, _) = call(ctx, GAS);
                    // Only CALL sends value to another account.
                    if in_static && n == 0 {
                        assert_eq!((ctx.status, ctx.host.asked.len()), (Status::StaticViolation, 0));
                        return;
                    }
                    if let Asked::Call(.., is_static) = &mut asked {
                        *is_static |= in_static;
                    }
                    assert_eq!(ctx.status, Status::Running);
                    assert_eq!(ctx.host.asked, [Asked::CallTarget(ACCOUNT), asked.clone()]);
                    // The first two send value. The caller does not pay the stipend, except through the 9,000.
                    assert_eq!(GAS - gas, 100 + 500 + if n < 2 { 9000 } else { 0 });
                });
            }
        }
    }

    #[test]
    fn a_64th_of_the_gas_stays() {
        for (left, requested, passed) in [
            (6400, ALL, 6300),
            (6400, U256::from(1u128 << 64), 6300),
            (6400, word(6301), 6300),
            (1 << 63, ALL, (1 << 63) - (1 << 57)),
            (6400, word(6299), 6299),
            (127, ALL, 126),
            (63, ALL, 63),
            (0, ALL, 0),
        ] {
            with_ctx(|ctx| {
                ctx.host.result.gas_left = 10;
                let gas = staticcall(ctx, 100 + left, &mut [requested, ACCOUNT_WORD, NONE, NONE, NONE, NONE]);
                assert_eq!(gas, left - passed + 10);
                assert!(matches!(ctx.host.asked[1], Asked::Call(_, gas, ..) if gas == passed));
            });
            with_ctx(|ctx| {
                ctx.host.result.gas_left = 10;
                // A creation gets as much as possible.
                let gas = create(ctx, left, &mut [NONE; 3]);
                assert_eq!(gas, left / 64 + 10);
                assert!(matches!(ctx.host.asked[0], Asked::Create(gas, ..) if gas == left - left / 64));
            });
        }
    }

    /// The host's result, what the instruction pushes, and the refund, which was 7.
    fn endings() -> [(CallResult, bool, i64); 5] {
        let result = |outcome, gas_left, output: &[u8]| {
            let output = output.to_vec();
            CallResult { outcome, gas_left, refund: -3, output }
        };
        [
            (result(Outcome::Success, 5, &[8; 40]), true, 4),
            (result(Outcome::Revert, 5, &[8; 40]), false, 7),
            (result(Outcome::Revert, 5, b""), false, 7),
            (result(Outcome::OutOfGas, 0, b""), false, 7),
            (result(Outcome::Halt, 0, b""), false, 7),
        ]
    }

    #[test]
    fn calls_take_back_what_the_callee_left() {
        for (result, succeeded, refund) in endings() {
            // Room for less than was returned, and for more.
            for len in [0, 36, 60] {
                with_ctx(|ctx| {
                    grow_memory(ctx, GAS, 64);
                    bytes(&mut ctx.memory).fill(9);
                    (ctx.host.result, ctx.refund) = (result.clone(), 7);
                    ctx.set_returndata(b"old".to_vec());
                    let mut a = [NONE, ACCOUNT_WORD, NONE, NONE, word(2), word(len)];
                    let gas = staticcall(ctx, 1000, &mut a);
                    assert_eq!((gas, a[0]), (900 + result.gas_left, U256::from(succeeded)));
                    assert_eq!((ctx.refund, &ctx.returndata), (refund, &result.output));
                    assert_eq!(ctx.returndata_len, ctx.returndata.len());
                    let mut expected = [9; 64];
                    let written = result.output.len().min(len as usize);
                    expected[2..][..written].copy_from_slice(&result.output[..written]);
                    assert_eq!(*bytes(&mut ctx.memory), expected);
                });
            }
        }
    }

    #[test]
    fn calls_grow_memory_for_input_and_output() {
        const END: U256 = U256::from_limbs([32 * REGION as u64, 0, 0, 0]);
        for (call, words) in [
            (on!(staticcall, NONE, ACCOUNT_WORD, word(0), word(33), word(64), word(1)), 3),
            (on!(staticcall, NONE, ACCOUNT_WORD, word(64), word(1), word(0), word(33)), 3),
            (on!(staticcall, NONE, ACCOUNT_WORD, ALL, NONE, ALL, NONE), 0),
        ] {
            costs(call, 100 + 3 * words, |_| ());
            with_ctx(|ctx| {
                call(ctx, GAS);
                assert_eq!(ctx.memory.size() as u64, 32 * words);
            });
        }
        // Paid before the gas is divided.
        with_ctx(|ctx| {
            staticcall(ctx, 100 + 3 + 6400, &mut [ALL, ACCOUNT_WORD, NONE, word(1), NONE, NONE]);
            assert!(matches!(ctx.host.asked[1], Asked::Call(_, 6300, ..)));
        });
        // Too large for the region, but first of all too expensive.
        for call in [
            on!(staticcall, NONE, ACCOUNT_WORD, END, word(1), NONE, NONE),
            on!(staticcall, NONE, ACCOUNT_WORD, NONE, NONE, END, word(1)),
            on!(staticcall, NONE, ACCOUNT_WORD, END, word(1), word(32), END),
        ] {
            for (gas, status) in [(202, Status::OutOfGas), (100 + 3 * 65 + 65 * 65 / 512 - 1, Status::OutOfGas)] {
                with_ctx(|ctx| {
                    call(ctx, gas);
                    assert_eq!(ctx.status, status);
                });
            }
        }
        with_ctx(|ctx| {
            staticcall(ctx, 100 + 3 * 65 + 65 * 65 / 512, &mut [NONE, ACCOUNT_WORD, END, word(1), NONE, NONE]);
            assert_eq!(ctx.status, Status::OutOfMemory);
        });
        for (offset, len) in [(ALL, word(1)), (word(u64::MAX), word(1)), (NONE, U256::from(1u128 << 64))] {
            for a in [[ALL, KEY, offset, len, NONE, NONE], [ALL, KEY, NONE, NONE, offset, len]] {
                with_ctx(|ctx| {
                    staticcall(ctx, u64::MAX, &mut a.clone());
                    assert_eq!(ctx.status, Status::OutOfGas);
                });
            }
        }
    }

    #[test]
    fn creations_request_what_the_evm_would_run() {
        for (call, salt, per_word) in [
            (on!(create, VALUE, word(3), word(33)), None, 2),
            (on!(create2, VALUE, word(3), word(33), KEY), Some(KEY), 8),
        ] {
            costs(call, 2 * per_word, |ctx| assert_eq!(grow_memory(ctx, 6, 64), 0));
            with_ctx(|ctx| {
                grow_memory(ctx, GAS, 64);
                bytes(&mut ctx.memory)[3..36].fill(9);
                call(ctx, 2 * per_word);
                assert_eq!(ctx.host.asked, [Asked::Create(0, ADDRESS, VALUE, vec![9; 33], salt)]);
            });
            with_ctx(|ctx| {
                ctx.is_static = true;
                call(ctx, GAS);
                assert_eq!((ctx.status, ctx.host.asked.len()), (Status::StaticViolation, 0));
            });
        }
        // Unlike a call, also without value.
        with_ctx(|ctx| {
            ctx.is_static = true;
            create(ctx, GAS, &mut [NONE; 3]);
            assert_eq!(ctx.status, Status::StaticViolation);
        });
    }

    #[test]
    fn creations_take_back_what_the_init_code_left() {
        for (result, succeeded, refund) in endings() {
            with_ctx(|ctx| {
                (ctx.host.result, ctx.refund) = (result.clone(), 7);
                ctx.set_returndata(b"old".to_vec());
                // Even if the host names an address after a failure.
                ctx.host.created = Some(ACCOUNT);
                let mut a = [NONE; 3];
                assert_eq!(create(ctx, 0, &mut a), result.gas_left);
                assert_eq!(a[0], if succeeded { ACCOUNT_WORD << 96 >> 96 } else { NONE });
                let returndata = if succeeded { &[][..] } else { &result.output };
                assert_eq!((ctx.refund, &ctx.returndata[..]), (refund, returndata));
                assert_eq!(ctx.returndata_len, ctx.returndata.len());
            });
        }
    }

    #[test]
    fn creations_run_out_of_gas_before_memory() {
        let growing = 3 * 65 + 65 * 65 / 512;
        for (gas, status) in [(2 * 65 + growing - 1, Status::OutOfGas), (2 * 65 + growing, Status::OutOfMemory)] {
            with_ctx(|ctx| {
                create(ctx, gas, &mut [NONE, NONE, word(32 * 65)]);
                assert_eq!(ctx.status, status);
            });
        }
    }

    #[test]
    fn init_code_has_a_limit() {
        for (len, status) in [
            // More than the region holds.
            (word(49_152), Status::OutOfMemory),
            (word(49_153), Status::InitCodeTooLarge),
            (ALL, Status::InitCodeTooLarge),
        ] {
            with_ctx(|ctx| {
                create(ctx, GAS, &mut [NONE, NONE, len]);
                assert_eq!((ctx.status, ctx.host.asked.len()), (status, 0));
            });
        }
    }

    #[test]
    fn a_nested_abort_ends_the_whole_execution() {
        let calls = [
            on!(call, ALL, ACCOUNT_WORD, NONE, NONE, NONE, NONE, NONE),
            on!(callcode, ALL, ACCOUNT_WORD, NONE, NONE, NONE, NONE, NONE),
            on!(delegatecall, ALL, ACCOUNT_WORD, NONE, NONE, NONE, NONE),
            on!(staticcall, ALL, ACCOUNT_WORD, NONE, NONE, NONE, NONE),
            on!(create, NONE, NONE, NONE),
            on!(create2, NONE, NONE, NONE, NONE),
        ];
        for (n, call) in calls.into_iter().enumerate() {
            for (outcome, status) in
                [(Outcome::OutOfMemory, Status::OutOfMemory), (Outcome::InternalError, Status::InternalError)]
            {
                with_ctx(|ctx| {
                    ctx.host.result.outcome = outcome;
                    call(ctx, GAS);
                    assert_eq!(ctx.status, status);
                });
            }
            // Numbers that no callee can leave.
            for (gas_left, refund) in [(u64::MAX, 0), (0, i64::MAX)] {
                with_ctx(|ctx| {
                    (ctx.host.result.gas_left, ctx.host.result.refund, ctx.refund) = (gas_left, refund, 1);
                    call(ctx, GAS);
                    assert_eq!(ctx.status, Status::InternalError);
                });
            }
            if n < 4 {
                with_ctx(|ctx| {
                    ctx.host.fails_at = Some(0);
                    call(ctx, GAS);
                    assert_eq!((ctx.status, ctx.host.asked.len()), (Status::InternalError, 1));
                });
            }
        }
    }
}
