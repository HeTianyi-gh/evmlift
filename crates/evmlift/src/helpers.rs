//! Functions that generated code calls for what it does not do inline.
//!
//! A helper that costs gas takes the gas left and returns what remains. If the contract must end, it sets
//! `Ctx::status`, which the caller checks, and the gas it returns means nothing. Operands, topmost first, are passed in
//! an array, where the result replaces the first.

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
    OutOfMemory,
}

/// What a running contract call consists of, besides the values that generated code holds itself.
pub struct Ctx<'a> {
    pub status: Status,
    pub memory: CallMemory<'a>,
    pub input: &'a [u8],
    pub code: &'a [u8],
    /// Where `RETURN` or `REVERT` found the output in EVM memory.
    pub output: Range<usize>,
}

type Step<T> = Result<T, Status>;

fn run(ctx: &mut Ctx, mut gas: u64, helper: impl FnOnce(&mut Ctx, &mut u64) -> Step<()>) -> u64 {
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

impl Ctx<'_> {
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

    fn bytes(&mut self) -> &mut [u8] {
        // SAFETY: generated code waits while a helper has `self`, and whoever runs a nested call must keep it
        // borrowed.
        unsafe { self.memory.bytes() }
    }

    /// Copy from `source`, which reads as zero beyond its end.
    fn copy(&mut self, gas: &mut u64, source: &[u8], [to, from, len]: [U256; 3]) -> Step<()> {
        charge(gas, 3 * words(to_u64(len)?))?;
        let to = self.operand(gas, to, len)?;
        let source = usize::try_from(from).ok().and_then(|from| source.get(from..)).unwrap_or(&[]);
        let (copied, rest) = self.bytes()[to.clone()].split_at_mut(source.len().min(to.len()));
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

pub extern "C" fn grow_memory(ctx: &mut Ctx, gas: u64, end: u64) -> u64 {
    run(ctx, gas, |ctx, gas| ctx.grow(gas, end))
}

pub extern "C" fn keccak256(ctx: &mut Ctx, gas: u64, a: &mut [U256; 2]) -> u64 {
    run(ctx, gas, |ctx, gas| {
        charge(gas, 6 * words(to_u64(a[1])?))?;
        let data = ctx.operand(gas, a[0], a[1])?;
        a[0] = U256::from_be_bytes(keccak(&ctx.bytes()[data]));
        Ok(())
    })
}

pub extern "C" fn exp(ctx: &mut Ctx, gas: u64, a: &mut [U256; 2]) -> u64 {
    run(ctx, gas, |_, gas| {
        charge(gas, 50 * a[1].byte_len() as u128)?;
        a[0] = a[0].wrapping_pow(a[1]);
        Ok(())
    })
}

pub extern "C" fn calldatacopy(ctx: &mut Ctx, gas: u64, a: &mut [U256; 3]) -> u64 {
    run(ctx, gas, |ctx, gas| ctx.copy(gas, ctx.input, *a))
}

pub extern "C" fn codecopy(ctx: &mut Ctx, gas: u64, a: &mut [U256; 3]) -> u64 {
    run(ctx, gas, |ctx, gas| ctx.copy(gas, ctx.code, *a))
}

pub extern "C" fn mcopy(ctx: &mut Ctx, gas: u64, a: &mut [U256; 3]) -> u64 {
    run(ctx, gas, |ctx, gas| {
        let [to, from, len] = *a;
        charge(gas, 3 * words(to_u64(len)?))?;
        // Growing for the higher one covers both.
        let len = ctx.operand(gas, to.max(from), len)?.len();
        if len > 0 {
            let (to, from) = (to_u64(to)? as usize, to_u64(from)? as usize);
            ctx.bytes().copy_within(from..from + len, to);
        }
        Ok(())
    })
}

/// The operands of `RETURN` and `REVERT`.
pub extern "C" fn output(ctx: &mut Ctx, gas: u64, a: &mut [U256; 2]) -> u64 {
    run(ctx, gas, |ctx, gas| {
        ctx.output = ctx.operand(gas, a[0], a[1])?;
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::EvmMemory;

    const GAS: u64 = 1_000_000;
    /// Words in the region.
    const REGION: usize = 64;

    fn word(n: u64) -> U256 {
        U256::from(n)
    }

    fn with_ctx(f: impl FnOnce(&mut Ctx)) {
        let mut region = vec![0xff; 32 * (REGION + 1)];
        let aligned = region.as_ptr().align_offset(32);
        let memory = EvmMemory::new(&mut region[aligned..][..32 * REGION]);
        let output = 0..0;
        f(&mut Ctx { status: Status::Running, memory: memory.start_call(), input: b"input", code: b"code", output });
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
            assert_eq!(calldatacopy(ctx, GAS, &mut [word(30), word(2), word(10)]), GAS - 6 - 3);
            assert_eq!(ctx.bytes()[28..42], *b"\0\0put\0\0\0\0\0\0\0\0\0");
            grow_memory(ctx, GAS, 96);
            for from in [word(4), word(5), word(1 << 32), word(u64::MAX), U256::MAX] {
                ctx.bytes().fill(7);
                assert_eq!(codecopy(ctx, GAS, &mut [word(1), from, word(70)]), GAS - 9);
                assert_eq!(ctx.bytes()[..72], [&[7][..], &[0; 70], &[7]].concat());
            }
            assert_eq!(codecopy(ctx, GAS, &mut [word(0), word(1), word(2)]), GAS - 3);
            assert_eq!(ctx.bytes()[..3], *b"od\0");
        });
    }

    #[test]
    fn mcopy_ranges_may_overlap() {
        with_ctx(|ctx| {
            calldatacopy(ctx, GAS, &mut [word(0), word(0), word(5)]);
            assert_eq!(mcopy(ctx, GAS, &mut [word(2), word(0), word(5)]), GAS - 3);
            assert_eq!(ctx.bytes()[..8], *b"ininput\0");
            assert_eq!(mcopy(ctx, GAS, &mut [word(0), word(2), word(5)]), GAS - 3);
            assert_eq!(ctx.bytes()[..8], *b"inputut\0");
            // Reading grows memory too.
            assert_eq!(mcopy(ctx, GAS, &mut [word(30), word(40), word(1)]), GAS - 3 - 3);
            assert_eq!((ctx.bytes()[30], ctx.memory.size()), (0, 64));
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
    type OnBytes = fn(&mut Ctx, u64, U256) -> u64;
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
        type Helper<const N: usize> = extern "C" fn(&mut Ctx, u64, &mut [U256; N]) -> u64;
        let fails = |f: &dyn Fn(&mut Ctx)| {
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
}
