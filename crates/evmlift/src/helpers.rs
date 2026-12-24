//! Functions that generated code calls for what it does not do inline.
//!
//! A helper that costs gas takes the gas left and returns what remains. If the contract must end, it sets
//! `Ctx::status`, which the caller checks, and the gas it returns means nothing. Operands, topmost first, are passed in
//! an array, where the result replaces the first.
//!
//! The host may panic: "C-unwind" lets a panic pass through where generated code supports that.

use crate::host::{Address, Host, Stored};
use crate::memory::CallMemory;
use ruint::aliases::U256;
use std::ops::Range;
use tiny_keccak::{Hasher, Keccak};

/// Whether a contract goes on, or why it ends other than by its own choice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u64)]
pub enum Status {
    Running,
    OutOfGas,
    /// A change of state in a static call.
    StaticViolation,
    OutOfMemory,
    /// The host failed.
    InternalError,
}

/// What a running contract call consists of, besides the values that generated code holds itself.
pub struct Ctx<'a, H> {
    pub status: Status,
    pub host: &'a mut H,
    pub memory: CallMemory<'a>,
    /// Whose storage and balance the contract uses.
    pub address: Address,
    pub is_static: bool,
    /// Gas refund so far, which may be negative.
    pub refund: i64,
    pub input: &'a [u8],
    pub code: &'a [u8],
    /// Where `RETURN` or `REVERT` found the output in EVM memory.
    pub output: Range<usize>,
}

type Step<T> = Result<T, Status>;

fn run<H>(ctx: &mut Ctx<H>, mut gas: u64, helper: impl FnOnce(&mut Ctx<H>, &mut u64) -> Step<()>) -> u64 {
    if let Err(status) = helper(ctx, &mut gas) {
        ctx.status = status;
    }
    gas
}

fn charge(gas: &mut u64, cost: u128) -> Step<()> {
    *gas = u64::try_from(cost).ok().and_then(|cost| gas.checked_sub(cost)).ok_or(Status::OutOfGas)?;
    Ok(())
}

/// For offsets and lengths: no gas can pay for more than `u64`.
fn to_u64(v: U256) -> Step<u64> {
    u64::try_from(v).map_err(|_| Status::OutOfGas)
}

fn words(bytes: u64) -> u128 {
    bytes.div_ceil(32).into()
}

fn memory_cost(words: u128) -> u128 {
    3 * words + words * words / 512
}

/// The contract's EVM memory. Takes only that part of `Ctx`, so that the host can be used meanwhile.
fn bytes<'c>(memory: &'c mut CallMemory) -> &'c mut [u8] {
    // SAFETY: generated code waits while a helper has it, and whoever runs a nested call must keep it borrowed.
    unsafe { memory.bytes() }
}

impl<H> Ctx<'_, H> {
    /// Grow EVM memory to at least `end` bytes.
    fn grow(&mut self, gas: &mut u64, end: u64) -> Step<()> {
        let (old, new) = (words(self.memory.size() as u64), words(end));
        if new <= old {
            return Ok(());
        }
        // Paid first, so that a call which cannot pay ends as in the EVM, however small the region is.
        charge(gas, memory_cost(new) - memory_cost(old))?;
        self.memory.grow(new as usize).ok_or(Status::OutOfMemory)
    }

    /// Grow EVM memory to cover an operand. The offset of an empty one does not matter.
    fn operand(&mut self, gas: &mut u64, offset: U256, len: U256) -> Step<Range<usize>> {
        if len.is_zero() {
            return Ok(0..0);
        }
        let (offset, len) = (to_u64(offset)?, to_u64(len)?);
        let end = offset.checked_add(len).ok_or(Status::OutOfGas)?;
        self.grow(gas, end)?;
        Ok(offset as usize..end as usize)
    }

    /// Copy from `source`, which reads as zero beyond its end.
    fn copy(&mut self, gas: &mut u64, source: &[u8], [to, from, len]: [U256; 3]) -> Step<()> {
        charge(gas, 3 * words(to_u64(len)?))?;
        let to = self.operand(gas, to, len)?;
        let source = usize::try_from(from).ok().and_then(|from| source.get(from..)).unwrap_or(&[]);
        let (copied, rest) = bytes(&mut self.memory)[to.clone()].split_at_mut(source.len().min(to.len()));
        copied.copy_from_slice(&source[..copied.len()]);
        rest.fill(0);
        Ok(())
    }
}

pub fn keccak(bytes: &[u8]) -> [u8; 32] {
    let (mut hasher, mut hash) = (Keccak::v256(), [0; 32]);
    hasher.update(bytes);
    hasher.finalize(&mut hash);
    hash
}

pub extern "C" fn grow_memory<H: Host>(ctx: &mut Ctx<H>, gas: u64, end: u64) -> u64 {
    run(ctx, gas, |ctx, gas| ctx.grow(gas, end))
}

pub extern "C" fn keccak256<H: Host>(ctx: &mut Ctx<H>, gas: u64, a: &mut [U256; 2]) -> u64 {
    run(ctx, gas, |ctx, gas| {
        charge(gas, 6 * words(to_u64(a[1])?))?;
        let data = ctx.operand(gas, a[0], a[1])?;
        a[0] = U256::from_be_bytes(keccak(&bytes(&mut ctx.memory)[data]));
        Ok(())
    })
}

pub extern "C" fn exp<H: Host>(ctx: &mut Ctx<H>, gas: u64, a: &mut [U256; 2]) -> u64 {
    run(ctx, gas, |_, gas| {
        charge(gas, 50 * a[1].byte_len() as u128)?;
        a[0] = a[0].wrapping_pow(a[1]);
        Ok(())
    })
}

pub extern "C" fn calldatacopy<H: Host>(ctx: &mut Ctx<H>, gas: u64, a: &mut [U256; 3]) -> u64 {
    run(ctx, gas, |ctx, gas| ctx.copy(gas, ctx.input, *a))
}

pub extern "C" fn codecopy<H: Host>(ctx: &mut Ctx<H>, gas: u64, a: &mut [U256; 3]) -> u64 {
    run(ctx, gas, |ctx, gas| ctx.copy(gas, ctx.code, *a))
}

pub extern "C" fn mcopy<H: Host>(ctx: &mut Ctx<H>, gas: u64, a: &mut [U256; 3]) -> u64 {
    run(ctx, gas, |ctx, gas| {
        let [to, from, len] = *a;
        charge(gas, 3 * words(to_u64(len)?))?;
        // Growing for the higher one covers both.
        let len = ctx.operand(gas, to.max(from), len)?.len();
        if len > 0 {
            let (to, from) = (to_u64(to)? as usize, to_u64(from)? as usize);
            bytes(&mut ctx.memory).copy_within(from..from + len, to);
        }
        Ok(())
    })
}

/// The operands of `RETURN` and `REVERT`.
pub extern "C" fn output<H: Host>(ctx: &mut Ctx<H>, gas: u64, a: &mut [U256; 2]) -> u64 {
    run(ctx, gas, |ctx, gas| {
        ctx.output = ctx.operand(gas, a[0], a[1])?;
        Ok(())
    })
}

// Storage, logs and accounts.

const WARM: u128 = 100;
const COLD_ACCOUNT: u128 = 2600;
const COLD_SLOT: u128 = 2100;
const NEW_ACCOUNT: u128 = 25_000;
/// SSTORE needs more gas than a plain transfer of value passes on (EIP-2200).
const SSTORE_SENTRY: u64 = 2300;

/// The host reports a failure as `None`.
fn known<T>(answer: Option<T>) -> Step<T> {
    answer.ok_or(Status::InternalError)
}

fn to_address(word: U256) -> Address {
    word.to_be_bytes::<32>()[12..].try_into().unwrap()
}

fn account_access(is_cold: bool) -> u128 {
    if is_cold { COLD_ACCOUNT } else { WARM }
}

/// Cost and refund: EIP-2200 with the changes of EIP-2929 and EIP-3529.
fn sstore_cost(Stored { original, previous, is_cold }: Stored, new: U256) -> (u128, i64) {
    const SET: u128 = 20_000;
    const RESET: u128 = 5000 - COLD_SLOT;
    const CLEARED: i64 = 4800;
    let cold = if is_cold { COLD_SLOT } else { 0 };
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

impl<H> Ctx<'_, H> {
    fn require_mutable(&self) -> Step<()> {
        if self.is_static { Err(Status::StaticViolation) } else { Ok(()) }
    }
}

pub extern "C-unwind" fn sload<H: Host>(ctx: &mut Ctx<H>, gas: u64, a: &mut [U256; 1]) -> u64 {
    run(ctx, gas, |ctx, gas| {
        let (value, is_cold) = known(ctx.host.sload(&ctx.address, a[0]))?;
        a[0] = value;
        charge(gas, if is_cold { COLD_SLOT } else { WARM })
    })
}

pub extern "C-unwind" fn sstore<H: Host>(ctx: &mut Ctx<H>, gas: u64, a: &mut [U256; 2]) -> u64 {
    run(ctx, gas, |ctx, gas| {
        ctx.require_mutable()?;
        if *gas <= SSTORE_SENTRY {
            return Err(Status::OutOfGas);
        }
        let stored = known(ctx.host.sstore(&ctx.address, a[0], a[1]))?;
        let (cost, refund) = sstore_cost(stored, a[1]);
        ctx.refund += refund;
        charge(gas, cost)
    })
}

pub extern "C-unwind" fn tload<H: Host>(ctx: &mut Ctx<H>, gas: u64, a: &mut [U256; 1]) -> u64 {
    a[0] = ctx.host.tload(&ctx.address, a[0]);
    gas
}

pub extern "C-unwind" fn tstore<H: Host>(ctx: &mut Ctx<H>, gas: u64, a: &mut [U256; 2]) -> u64 {
    run(ctx, gas, |ctx, _| {
        ctx.require_mutable()?;
        ctx.host.tstore(&ctx.address, a[0], a[1]);
        Ok(())
    })
}

/// `LOG0` to `LOG4`: `N` operands, of which the last `N - 2` are topics.
pub extern "C-unwind" fn log<H: Host, const N: usize>(ctx: &mut Ctx<H>, gas: u64, a: &mut [U256; N]) -> u64 {
    run(ctx, gas, |ctx, gas| {
        ctx.require_mutable()?;
        charge(gas, 8 * u128::from(to_u64(a[1])?))?;
        let data = ctx.operand(gas, a[0], a[1])?;
        ctx.host.log(&ctx.address, &a[2..], &bytes(&mut ctx.memory)[data]);
        Ok(())
    })
}

pub extern "C-unwind" fn balance<H: Host>(ctx: &mut Ctx<H>, gas: u64, a: &mut [U256; 1]) -> u64 {
    run(ctx, gas, |ctx, gas| {
        let (balance, is_cold) = known(ctx.host.balance(&to_address(a[0])))?;
        a[0] = balance;
        charge(gas, account_access(is_cold))
    })
}

pub extern "C-unwind" fn selfbalance<H: Host>(ctx: &mut Ctx<H>, gas: u64, a: &mut [U256; 1]) -> u64 {
    run(ctx, gas, |ctx, _| {
        a[0] = known(ctx.host.balance(&ctx.address))?.0;
        Ok(())
    })
}

pub extern "C-unwind" fn extcodesize<H: Host>(ctx: &mut Ctx<H>, gas: u64, a: &mut [U256; 1]) -> u64 {
    run(ctx, gas, |ctx, gas| {
        let (size, is_cold) = known(ctx.host.code_size(&to_address(a[0])))?;
        a[0] = U256::from(size);
        charge(gas, account_access(is_cold))
    })
}

pub extern "C-unwind" fn extcodehash<H: Host>(ctx: &mut Ctx<H>, gas: u64, a: &mut [U256; 1]) -> u64 {
    run(ctx, gas, |ctx, gas| {
        let (hash, is_cold) = known(ctx.host.code_hash(&to_address(a[0])))?;
        a[0] = hash;
        charge(gas, account_access(is_cold))
    })
}

pub extern "C-unwind" fn extcodecopy<H: Host>(ctx: &mut Ctx<H>, gas: u64, a: &mut [U256; 4]) -> u64 {
    run(ctx, gas, |ctx, gas| {
        let [account, to, from, len] = *a;
        let account = to_address(account);
        charge(gas, 3 * words(to_u64(len)?))?;
        // Growing EVM memory comes last, since out of gas goes before out of memory.
        let (_, is_cold) = known(ctx.host.code_size(&account))?;
        charge(gas, account_access(is_cold))?;
        let to = ctx.operand(gas, to, len)?;
        known(ctx.host.code_copy(&account, from.saturating_to(), &mut bytes(&mut ctx.memory)[to]))
    })
}

pub extern "C-unwind" fn blockhash<H: Host>(ctx: &mut Ctx<H>, gas: u64, a: &mut [U256; 1]) -> u64 {
    run(ctx, gas, |ctx, _| {
        a[0] = known(ctx.host.block_hash(a[0]))?;
        Ok(())
    })
}

pub extern "C-unwind" fn blobhash<H: Host>(ctx: &mut Ctx<H>, gas: u64, a: &mut [U256; 1]) -> u64 {
    a[0] = ctx.host.blob_hash(a[0]);
    gas
}

pub extern "C-unwind" fn selfdestruct<H: Host>(ctx: &mut Ctx<H>, gas: u64, a: &mut [U256; 1]) -> u64 {
    run(ctx, gas, |ctx, gas| {
        ctx.require_mutable()?;
        let destroyed = known(ctx.host.selfdestruct(&ctx.address, &to_address(a[0])))?;
        let cold = if destroyed.is_cold { COLD_ACCOUNT } else { 0 };
        let creates = destroyed.had_value && !destroyed.target_exists;
        charge(gas, cold + if creates { NEW_ACCOUNT } else { 0 })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::EvmMemory;
    use crate::host::*;

    #[derive(Clone, Debug, PartialEq)]
    enum Asked {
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
    }

    /// Gives the answers it was set up with, and records what it was asked.
    struct Mock {
        is_cold: bool,
        /// `had_value` and `target_exists` of `Destroyed`.
        destroyed: (bool, bool),
        /// `original` and `previous` of `Stored`.
        stored: (U256, U256),
        /// Index of the question that the host fails to answer.
        fails_at: Option<usize>,
        asked: Vec<Asked>,
    }

    /// The value of everything that is read, except code sizes and code.
    const ANSWER: U256 = U256::from_limbs([1, 2, 3, 4]);
    const CODE_SIZE: u64 = 0xc0de;
    const CODE_BYTE: u8 = 0xc0;
    const ADDRESS: Address = [0xad; 20];
    /// Words in the region for EVM memory.
    const REGION: usize = 64;

    fn word(n: u64) -> U256 {
        U256::from(n)
    }

    fn with_ctx(f: impl FnOnce(&mut Ctx<Mock>)) {
        let mut region = vec![0xff; 32 * (REGION + 1)];
        let aligned = region.as_ptr().align_offset(32);
        let memory = EvmMemory::new(&mut region[aligned..][..32 * REGION]);
        let stored = (U256::ZERO, U256::ZERO);
        let host = &mut Mock { is_cold: false, destroyed: (false, false), stored, fails_at: None, asked: Vec::new() };
        f(&mut Ctx {
            status: Status::Running,
            host,
            memory: memory.start_call(),
            address: ADDRESS,
            is_static: false,
            refund: 0,
            input: b"input",
            code: b"code",
            output: 0..0,
        });
    }

    impl Mock {
        fn answer<T>(&mut self, asked: Asked, answer: T) -> Option<T> {
            self.asked.push(asked);
            (self.fails_at != Some(self.asked.len() - 1)).then_some(answer)
        }
    }

    impl Host for Mock {
        fn sload(&mut self, address: &Address, key: U256) -> Option<(U256, bool)> {
            self.answer(Asked::Sload(*address, key), (ANSWER, self.is_cold))
        }
        fn sstore(&mut self, address: &Address, key: U256, value: U256) -> Option<Stored> {
            let stored = Stored { original: self.stored.0, previous: self.stored.1, is_cold: self.is_cold };
            self.answer(Asked::Sstore(*address, key, value), stored)
        }
        fn tload(&mut self, address: &Address, key: U256) -> U256 {
            self.asked.push(Asked::Tload(*address, key));
            ANSWER
        }
        fn tstore(&mut self, address: &Address, key: U256, value: U256) {
            self.asked.push(Asked::Tstore(*address, key, value));
        }
        fn log(&mut self, address: &Address, topics: &[U256], data: &[u8]) {
            self.asked.push(Asked::Log(*address, topics.to_vec(), data.to_vec()));
        }
        fn balance(&mut self, account: &Address) -> Option<(U256, bool)> {
            self.answer(Asked::Balance(*account), (ANSWER, self.is_cold))
        }
        fn code_size(&mut self, account: &Address) -> Option<(u64, bool)> {
            self.answer(Asked::CodeSize(*account), (CODE_SIZE, self.is_cold))
        }
        fn code_hash(&mut self, account: &Address) -> Option<(U256, bool)> {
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
            self.asked.push(Asked::BlobHash(index));
            ANSWER
        }
        fn call_target(&mut self, _: &Address) -> Option<CallTarget> {
            unimplemented!()
        }
        fn call(&mut self, _: &CallRequest) -> CallResult {
            unimplemented!()
        }
        fn create(&mut self, _: &CreateRequest) -> (CallResult, Option<Address>) {
            unimplemented!()
        }
        fn selfdestruct(&mut self, address: &Address, target: &Address) -> Option<Destroyed> {
            let (had_value, target_exists) = self.destroyed;
            let destroyed = Destroyed { is_cold: self.is_cold, had_value, target_exists };
            self.answer(Asked::Selfdestruct(*address, *target), destroyed)
        }
    }

    const GAS: u64 = 1_000_000;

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
            assert_eq!(calldatacopy(ctx, GAS, &mut [word(30), word(2), word(10)]), GAS - 6 - 3);
            assert_eq!(bytes(&mut ctx.memory)[28..42], *b"\0\0put\0\0\0\0\0\0\0\0\0");
            grow_memory(ctx, GAS, 96);
            for from in [word(4), word(5), word(1 << 32), word(u64::MAX), U256::MAX] {
                bytes(&mut ctx.memory).fill(7);
                assert_eq!(codecopy(ctx, GAS, &mut [word(1), from, word(70)]), GAS - 9);
                assert_eq!(bytes(&mut ctx.memory)[..72], [&[7][..], &[0; 70], &[7]].concat());
            }
            assert_eq!(codecopy(ctx, GAS, &mut [word(0), word(1), word(2)]), GAS - 3);
            assert_eq!(bytes(&mut ctx.memory)[..3], *b"od\0");
        });
    }

    #[test]
    fn mcopy_ranges_may_overlap() {
        with_ctx(|ctx| {
            calldatacopy(ctx, GAS, &mut [word(0), word(0), word(5)]);
            assert_eq!(mcopy(ctx, GAS, &mut [word(2), word(0), word(5)]), GAS - 3);
            assert_eq!(bytes(&mut ctx.memory)[..8], *b"ininput\0");
            assert_eq!(mcopy(ctx, GAS, &mut [word(0), word(2), word(5)]), GAS - 3);
            assert_eq!(bytes(&mut ctx.memory)[..8], *b"inputut\0");
            // Reading grows memory too.
            assert_eq!(mcopy(ctx, GAS, &mut [word(30), word(40), word(1)]), GAS - 3 - 3);
            assert_eq!((bytes(&mut ctx.memory)[30], ctx.memory.size()), (0, 64));
        });
    }

    #[test]
    fn keccak256_and_exp() {
        with_ctx(|ctx| {
            let empty = "0xc5d2460186f7233c927e7db2dcc703c0e500b653ca82273b7bfad8045d85a470".parse().unwrap();
            let mut a = [U256::MAX, U256::ZERO];
            assert_eq!(keccak256(ctx, GAS, &mut a), GAS);
            assert_eq!((a[0], ctx.memory.size()), (empty, 0));
            calldatacopy(ctx, GAS, &mut [word(0), word(0), word(5)]);
            let mut a = [word(2), word(33)];
            assert_eq!(keccak256(ctx, GAS, &mut a), GAS - 12 - 3);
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

    #[test]
    fn output_covers_the_named_bytes() {
        with_ctx(|ctx| {
            assert_eq!(output(ctx, GAS, &mut [word(31), word(2)]), GAS - 6);
            assert_eq!((ctx.output.clone(), ctx.memory.size()), (31..33, 64));
            output(ctx, GAS, &mut [U256::MAX, word(0)]);
            assert_eq!((ctx.output.clone(), ctx.status), (0..0, Status::Running));
        });
    }

    /// Calls a helper on the first `len` bytes of EVM memory.
    type OnBytes = fn(&mut Ctx<Mock>, u64, U256) -> u64;
    /// With the cost of each word.
    const PER_WORD: [(OnBytes, u64); 4] = [
        (|ctx, gas, len| calldatacopy(ctx, gas, &mut [word(0), word(0), len]), 3),
        (|ctx, gas, len| codecopy(ctx, gas, &mut [word(0), word(0), len]), 3),
        (|ctx, gas, len| mcopy(ctx, gas, &mut [word(0), word(0), len]), 3),
        (|ctx, gas, len| keccak256(ctx, gas, &mut [word(0), len]), 6),
    ];

    #[test]
    fn every_word_costs_gas() {
        let region = 32 * REGION as u64;
        for (helper, per_word) in PER_WORD {
            for len in [0, 1, 31, 32, 33, 64, 65, region] {
                let cost = per_word * len.div_ceil(32);
                with_ctx(|ctx| {
                    grow_memory(ctx, GAS, region);
                    assert_eq!((helper(ctx, cost, word(len)), ctx.status), (0, Status::Running));
                    if cost > 0 {
                        helper(ctx, cost - 1, word(len));
                        assert_eq!(ctx.status, Status::OutOfGas);
                    }
                });
            }
            // Out of gas comes before out of memory, whichever cost is short.
            let cost = 65 * per_word + 3 * 65 + 65 * 65 / 512;
            for (gas, status) in [(cost - 1, Status::OutOfGas), (cost, Status::OutOfMemory)] {
                with_ctx(|ctx| {
                    helper(ctx, gas, word(region + 1));
                    assert_eq!(ctx.status, status);
                });
            }
        }
    }

    #[test]
    fn offsets_of_empty_operands_do_not_matter() {
        with_ctx(|ctx| {
            let (far, none) = (U256::MAX, U256::ZERO);
            for f in [calldatacopy, codecopy, mcopy] {
                assert_eq!(f(ctx, 0, &mut [far, far, none]), 0);
            }
            assert_eq!((ctx.status, ctx.memory.size()), (Status::Running, 0));
        });
    }

    #[test]
    fn huge_operands_run_out_of_gas() {
        let huge = [word(u64::MAX), word(u64::MAX - 31), U256::from(1u128 << 64), U256::MAX];
        type Helper<const N: usize> = extern "C" fn(&mut Ctx<Mock>, u64, &mut [U256; N]) -> u64;
        let fails = |f: &dyn Fn(&mut Ctx<Mock>)| {
            with_ctx(|ctx| {
                f(ctx);
                assert_eq!((ctx.status, ctx.memory.size()), (Status::OutOfGas, 0));
            })
        };
        for h in huge {
            for f in [keccak256, output] as [Helper<2>; 2] {
                fails(&|ctx| _ = f(ctx, u64::MAX, &mut [h, word(1)]));
                fails(&|ctx| _ = f(ctx, u64::MAX, &mut [word(1), h]));
            }
            for f in [calldatacopy, codecopy, mcopy] as [Helper<3>; 3] {
                fails(&|ctx| _ = f(ctx, u64::MAX, &mut [h, word(0), word(1)]));
                fails(&|ctx| _ = f(ctx, u64::MAX, &mut [word(0), word(0), h]));
            }
            fails(&|ctx| _ = mcopy(ctx, u64::MAX, &mut [word(0), h, word(1)]));
        }
    }

    type Call = fn(&mut Ctx<Mock>, u64) -> (u64, U256);
    // Operands use all 256 bits, so that a lost part shows.
    const KEY: U256 = U256::from_limbs([5, 6, 7, 8]);
    const VALUE: U256 = U256::from_limbs([9, 10, 11, 12]);
    /// `ACCOUNT`, with bits above the address that do not count.
    const ACCOUNT_WORD: U256 =
        U256::from_limbs([0x0102030405060708, 0x090a0b0c0d0e0f10, 0xffffffff_11121314, u64::MAX]);
    const ACCOUNT: Address = [0x11, 0x12, 0x13, 0x14, 9, 10, 11, 12, 13, 14, 15, 16, 1, 2, 3, 4, 5, 6, 7, 8];

    /// Calls a helper with the operands, and returns its result with the gas.
    macro_rules! on {
        ($helper:expr, $($operand:expr),*) => {
            (|ctx, gas| {
                let mut a = [$($operand),*];
                ($helper(ctx, gas, &mut a), a[0])
            }) as Call
        };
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
    fn all_writes() -> [(Call, u64, u64, Asked); 5] {
        let four = on!(log, U256::MAX, word(0), KEY, VALUE, word(3), word(4));
        [
            (on!(sstore, KEY, VALUE), 20_000, 22_100, Asked::Sstore(ADDRESS, KEY, VALUE)),
            (on!(tstore, KEY, VALUE), 0, 0, Asked::Tstore(ADDRESS, KEY, VALUE)),
            (on!(log, word(0), word(2)), 19, 19, Asked::Log(ADDRESS, vec![], vec![0, 0])),
            (four, 0, 0, Asked::Log(ADDRESS, vec![KEY, VALUE, word(3), word(4)], vec![])),
            (on!(selfdestruct, ACCOUNT_WORD), 0, 2600, Asked::Selfdestruct(ADDRESS, ACCOUNT)),
        ]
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
    fn logs_carry_the_named_bytes() {
        with_ctx(|ctx| {
            grow_memory(ctx, 1000, 64);
            bytes(&mut ctx.memory)[30..34].copy_from_slice(b"data");
            // The second word was paid for already.
            assert_eq!(log(ctx, 1000, &mut [word(30), word(4), word(9)]), 1000 - 32);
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
            (on!(log, word(0), word(LEN)), 8 * LEN + growing),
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
                    log(ctx, u64::MAX, &mut [a, b]);
                    assert_eq!((ctx.status, ctx.host.asked.len()), (Status::OutOfGas, 0));
                });
                with_ctx(|ctx| {
                    extcodecopy(ctx, u64::MAX, &mut [ACCOUNT_WORD, a, word(0), b]);
                    assert_eq!((ctx.status, ctx.memory.size()), (Status::OutOfGas, 0));
                });
            }
        }
    }
}
