//! Emits CLIF for what generated code does inline. `emit_u256_mul`, for example, does not multiply: it adds
//! instructions to the function being built that will, and returns the SSA values that will hold the product.
//!
//! `emit_u256_*` take their operands in the EVM's order, topmost first. Only `emit_u256_signextend` needs one of them
//! to be constant. The others have no special version for that, since Cranelift folds constants.

use crate::lift::Limbs;
use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{InstBuilder, MemFlagsData, Value, types::*};
use cranelift_frontend::FunctionBuilder;

/// A 256-bit word in generated code: four `I64`, least significant first.
pub type Word = [Value; 4];
type Builder<'a, 'b> = &'a mut FunctionBuilder<'b>;

pub fn emit_u256_constant(b: Builder, limbs: Limbs) -> Word {
    limbs.map(|limb| b.ins().iconst(I64, limb as i64))
}

pub fn emit_u256_from_flag(b: Builder, flag: Value) -> Word {
    let low = b.ins().uextend(I64, flag);
    emit_u256_from_u64(b, low)
}

pub fn emit_u256_from_u64(b: Builder, low: Value) -> Word {
    let zero = b.ins().iconst(I64, 0);
    [low, zero, zero, zero]
}

pub fn emit_u256_and(b: Builder, x: Word, y: Word) -> Word {
    std::array::from_fn(|i| b.ins().band(x[i], y[i]))
}

pub fn emit_u256_or(b: Builder, x: Word, y: Word) -> Word {
    std::array::from_fn(|i| b.ins().bor(x[i], y[i]))
}

pub fn emit_u256_xor(b: Builder, x: Word, y: Word) -> Word {
    std::array::from_fn(|i| b.ins().bxor(x[i], y[i]))
}

pub fn emit_u256_not(b: Builder, x: Word) -> Word {
    x.map(|x| b.ins().bnot(x))
}

pub fn emit_u256_add(b: Builder, x: Word, y: Word) -> Word {
    let (r0, c) = b.ins().uadd_overflow(x[0], y[0]);
    let (r1, c) = b.ins().uadd_overflow_cin(x[1], y[1], c);
    let (r2, c) = b.ins().uadd_overflow_cin(x[2], y[2], c);
    let (r3, _) = b.ins().uadd_overflow_cin(x[3], y[3], c);
    [r0, r1, r2, r3]
}

/// The difference, and whether `x < y`.
fn emit_u256_sub_borrow(b: Builder, x: Word, y: Word) -> (Word, Value) {
    let (r0, c) = b.ins().usub_overflow(x[0], y[0]);
    let (r1, c) = b.ins().usub_overflow_bin(x[1], y[1], c);
    let (r2, c) = b.ins().usub_overflow_bin(x[2], y[2], c);
    let (r3, c) = b.ins().usub_overflow_bin(x[3], y[3], c);
    ([r0, r1, r2, r3], c)
}

pub fn emit_u256_sub(b: Builder, x: Word, y: Word) -> Word {
    emit_u256_sub_borrow(b, x, y).0
}

/// Both halves of the product, the low one first.
fn emit_u64_mul_wide(b: Builder, x: Value, y: Value) -> (Value, Value) {
    let (x, y) = (b.ins().uextend(I128, x), b.ins().uextend(I128, y));
    let product = b.ins().imul(x, y);
    b.ins().isplit(product)
}

pub fn emit_u256_mul(b: Builder, x: Word, y: Word) -> Word {
    // Schoolbook multiplication, one limb of `y` after the other. What only affects bits above 256 is left out.
    let (r0, h0) = emit_u64_mul_wide(b, x[0], y[0]);
    let (l1, h1) = emit_u64_mul_wide(b, x[1], y[0]);
    let (l2, h2) = emit_u64_mul_wide(b, x[2], y[0]);
    let l3 = b.ins().imul(x[3], y[0]);
    let (r1, c) = b.ins().uadd_overflow(l1, h0);
    let (r2, c) = b.ins().uadd_overflow_cin(l2, h1, c);
    let (r3, _) = b.ins().uadd_overflow_cin(l3, h2, c);

    let (l0, h0) = emit_u64_mul_wide(b, x[0], y[1]);
    let (l1, h1) = emit_u64_mul_wide(b, x[1], y[1]);
    let l2 = b.ins().imul(x[2], y[1]);
    let (r1, c) = b.ins().uadd_overflow(r1, l0);
    let (r2, c) = b.ins().uadd_overflow_cin(r2, l1, c);
    let (r3, _) = b.ins().uadd_overflow_cin(r3, l2, c);
    let (r2, c) = b.ins().uadd_overflow(r2, h0);
    let (r3, _) = b.ins().uadd_overflow_cin(r3, h1, c);

    let (l0, h0) = emit_u64_mul_wide(b, x[0], y[2]);
    let l1 = b.ins().imul(x[1], y[2]);
    let (r2, c) = b.ins().uadd_overflow(r2, l0);
    let (r3, _) = b.ins().uadd_overflow_cin(r3, l1, c);
    let r3 = b.ins().iadd(r3, h0);

    let l0 = b.ins().imul(x[0], y[3]);
    [r0, r1, r2, b.ins().iadd(r3, l0)]
}

// Comparisons return an `I8`, 0 or 1, which a branch can use directly.

pub fn emit_u256_lt(b: Builder, x: Word, y: Word) -> Value {
    emit_u256_sub_borrow(b, x, y).1
}

pub fn emit_u256_slt(b: Builder, mut x: Word, mut y: Word) -> Value {
    // With the sign bits flipped, unsigned order is the signed order.
    x[3] = b.ins().bxor_imm_u(x[3], 1 << 63);
    y[3] = b.ins().bxor_imm_u(y[3], 1 << 63);
    emit_u256_lt(b, x, y)
}

pub fn emit_u256_eq(b: Builder, x: Word, y: Word) -> Value {
    let difference = emit_u256_xor(b, x, y);
    emit_u256_iszero(b, difference)
}

pub fn emit_u256_iszero(b: Builder, x: Word) -> Value {
    let any = emit_any_bit(b, x);
    b.ins().icmp_imm_s(IntCC::Equal, any, 0)
}

/// Not zero if any bit of the four values is set.
pub fn emit_any_bit(b: Builder, v: [Value; 4]) -> Value {
    let (low, high) = (b.ins().bor(v[0], v[1]), b.ins().bor(v[2], v[3]));
    b.ins().bor(low, high)
}

pub fn emit_u256_shl(b: Builder, n: Word, x: Word) -> Word {
    let zero = b.ins().iconst(I64, 0);
    emit_u256_shift(b, n, x, zero, |b, x, n| b.ins().ishl(x, n), |b, x, n| b.ins().ushr(x, n))
}

pub fn emit_u256_shr(b: Builder, n: Word, x: Word) -> Word {
    let zero = b.ins().iconst(I64, 0);
    emit_u256_shift_right(b, n, x, zero)
}

pub fn emit_u256_sar(b: Builder, n: Word, x: Word) -> Word {
    let sign = b.ins().sshr_imm_u(x[3], 63);
    emit_u256_shift_right(b, n, x, sign)
}

fn emit_u256_shift_right(b: Builder, n: Word, mut x: Word, fill: Value) -> Word {
    x.reverse();
    let mut r = emit_u256_shift(b, n, x, fill, |b, x, n| b.ins().ushr(x, n), |b, x, n| b.ins().ishl(x, n));
    r.reverse();
    r
}

/// Shift by `n`, where the limbs of `x` are in the order in which bits move through them. `forth` shifts a limb in that
/// direction, `back` in the other. Limbs of `fill` move in, and are all that is left from 256 on.
fn emit_u256_shift(
    b: Builder,
    n: Word,
    x: Word,
    fill: Value,
    forth: impl Fn(Builder, Value, Value) -> Value,
    back: impl Fn(Builder, Value, Value) -> Value,
) -> Word {
    // By whole limbs: by 2 if bit 7 of `n` is set, and by 1 if bit 6 is.
    let mut r = x;
    for limbs in [2, 1] {
        let moves = b.ins().band_imm_u(n[0], 64 * limbs as i64);
        r = std::array::from_fn(|i| {
            let moved = if i < limbs { fill } else { r[i - limbs] };
            b.ins().select(moves, moved, r[i])
        });
    }
    // By the remaining 0 to 63 bits: CLIF only looks at the low six bits of an amount. A limb receives the bits that
    // the one before it loses, which are that one shifted back by 64 minus the remaining bits. If none remain, CLIF
    // would not shift it at all, so shift back by 1 first, and then by 63 minus the remaining bits, which is what
    // flipping the low six bits gives.
    let one = b.ins().iconst(I64, 1);
    let back_after_one = b.ins().bxor_imm_u(n[0], 63);
    let r: Word = std::array::from_fn(|i| {
        let before = if i == 0 { fill } else { r[i - 1] };
        let kept = forth(b, r[i], n[0]);
        let received = back(b, before, one);
        let received = back(b, received, back_after_one);
        b.ins().bor(kept, received)
    });
    let from_256 = b.ins().ushr_imm_u(n[0], 8);
    let all_out = emit_any_bit(b, [from_256, n[1], n[2], n[3]]);
    r.map(|r| b.ins().select(all_out, fill, r))
}

/// Byte `i`, counted from the most significant.
pub fn emit_u256_byte(b: Builder, i: Word, x: Word) -> Word {
    let (bit3, bit4) = (b.ins().band_imm_u(i[0], 8), b.ins().band_imm_u(i[0], 16));
    let (high, low) = (b.ins().select(bit3, x[2], x[3]), b.ins().select(bit3, x[0], x[1]));
    let limb = b.ins().select(bit4, low, high);
    // 8 * (7 - i), modulo 64.
    let bits = b.ins().ishl_imm_u(i[0], 3);
    let below = b.ins().bxor_imm_u(bits, 56);
    let limb = b.ins().ushr(limb, below);
    let byte = b.ins().band_imm_u(limb, 0xff);
    let from_32 = b.ins().ushr_imm_u(i[0], 5);
    let outside = emit_any_bit(b, [from_32, i[1], i[2], i[3]]);
    let zero = b.ins().iconst(I64, 0);
    let byte = b.ins().select(outside, zero, byte);
    emit_u256_from_u64(b, byte)
}

/// `index` is that of the byte that holds the sign, counted from the lowest. If it is not constant, use the helper.
pub fn emit_u256_signextend(b: Builder, index: Limbs, x: Word) -> Word {
    // From 31 on, there is nothing above the sign.
    let [index @ 0..31, 0, 0, 0] = index else { return x };
    let (limb, bits_above_sign) = (index as usize / 8, 56 - 8 * (index as i64 % 8));
    let mut r = x;
    let shifted = b.ins().ishl_imm_u(x[limb], bits_above_sign);
    r[limb] = b.ins().sshr_imm_u(shifted, bits_above_sign);
    let sign = b.ins().sshr_imm_u(r[limb], 63);
    r[limb + 1..].fill(sign);
    r
}

/// The number of leading zeros.
pub fn emit_u256_clz(b: Builder, x: Word) -> Word {
    // For a limb of zero, CLIF gives 64.
    let mut n = b.ins().clz(x[0]);
    for limb in &x[1..] {
        let (here, below) = (b.ins().clz(*limb), b.ins().iadd_imm_s(n, 64));
        n = b.ins().select(*limb, here, below);
    }
    emit_u256_from_u64(b, n)
}

// Contracts choose the offsets into EVM memory and call data, and a `host::Address` is just bytes.
const UNALIGNED: MemFlagsData = MemFlagsData::new().with_notrap();

pub fn emit_u256_load_big_endian(b: Builder, pointer: Value) -> Word {
    std::array::from_fn(|limb| {
        let bytes = b.ins().load(I64, UNALIGNED, pointer, 24 - 8 * limb as i32);
        b.ins().bswap(bytes)
    })
}

pub fn emit_u256_store_big_endian(b: Builder, pointer: Value, x: Word) {
    for (limb, value) in x.into_iter().enumerate() {
        let bytes = b.ins().bswap(value);
        b.ins().store(UNALIGNED, bytes, pointer, 24 - 8 * limb as i32);
    }
}

pub fn emit_u256_store_lowest_byte(b: Builder, pointer: Value, x: Word) {
    b.ins().istore8(UNALIGNED, x[0], pointer, 0);
}

/// Loads a `host::Address`, which is big-endian.
pub fn emit_u256_load_evm_address(b: Builder, pointer: Value) -> Word {
    let high = b.ins().load(I32, UNALIGNED, pointer, 0);
    let high = b.ins().bswap(high);
    let high = b.ins().uextend(I64, high);
    let [middle, low] = [4, 12].map(|offset| {
        let bytes = b.ins().load(I64, UNALIGNED, pointer, offset);
        b.ins().bswap(bytes)
    });
    let zero = b.ins().iconst(I64, 0);
    [low, middle, high, zero]
}

/// The end of `len` bytes that start at `offset`, or the highest `u64` if it is beyond that.
pub fn emit_end_of_access(b: Builder, offset: Word, len: u64) -> Value {
    let len = b.ins().iconst(I64, len as i64);
    let (end, wraps) = b.ins().uadd_overflow(offset[0], len);
    let wraps = b.ins().uextend(I64, wraps);
    let exceeds_u64 = emit_any_bit(b, [wraps, offset[1], offset[2], offset[3]]);
    let highest = b.ins().iconst(I64, -1);
    b.ins().select(exceeds_u64, highest, end)
}

#[cfg(test)]
mod tests {
    use super::*;
    use cranelift_codegen::Context;
    use cranelift_codegen::ir::{AbiParam, MemFlagsData};
    use cranelift_codegen::settings::{self, Configurable};
    use cranelift_frontend::FunctionBuilderContext;
    use cranelift_jit::{JITBuilder, JITModule};
    use cranelift_module::{Linkage, Module, default_libcall_names};
    use ruint::aliases::U256;

    type Compiled<const N: usize> = extern "C" fn(&[U256; N], &mut U256);

    /// Compiles a function that loads the operands, does `op`, and stores the result.
    fn compile<const N: usize>(op: impl Fn(Builder, [Word; N]) -> Word) -> Compiled<N> {
        let mut flags = settings::builder();
        flags.set("opt_level", "speed").unwrap();
        let isa = cranelift_native::builder().unwrap().finish(settings::Flags::new(flags)).unwrap();
        let mut module = JITModule::new(JITBuilder::with_isa(isa, default_libcall_names()));
        let mut ctx = Context::new();
        let pointer = AbiParam::new(I64);
        ctx.func.signature = module.make_signature();
        ctx.func.signature.params = vec![pointer, pointer];
        let mut frontend = FunctionBuilderContext::new();
        let mut b = FunctionBuilder::new(&mut ctx.func, &mut frontend);
        let block = b.create_block();
        b.append_block_params_for_function_params(block);
        b.switch_to_block(block);
        let [operands, result] = *b.block_params(block) else { unreachable!() };
        let operands = std::array::from_fn(|n| {
            std::array::from_fn(|i| b.ins().load(I64, MemFlagsData::new(), operands, 32 * n as i32 + 8 * i as i32))
        });
        for (i, limb) in op(&mut b, operands).into_iter().enumerate() {
            b.ins().store(MemFlagsData::new(), limb, result, 8 * i as i32);
        }
        b.ins().return_(&[]);
        b.seal_all_blocks();
        b.finalize(module.target_config());
        let id = module.declare_function("f", Linkage::Export, &ctx.func.signature).unwrap();
        module.define_function(id, &mut ctx).unwrap();
        module.finalize_definitions().unwrap();
        // SAFETY: the code has this signature, and stays mapped, since dropping a module does not free its memory.
        unsafe { std::mem::transmute(module.get_finalized_function(id)) }
    }

    fn run<const N: usize>(f: Compiled<N>, operands: [U256; N]) -> U256 {
        let mut result = U256::MAX;
        f(&operands, &mut result);
        result
    }

    /// Every combination of these limbs, so that every carry and every borrow occurs, and some other numbers.
    fn numbers() -> Vec<U256> {
        let limbs = [0, 1, 1 << 63, u64::MAX];
        let of_limbs = (0..256).map(|n| U256::from_limbs([0, 2, 4, 6].map(|bit| limbs[n >> bit & 3])));
        let other = U256::from_limbs([0x0123456789abcdef, 0xfedcba9876543210, 0x8899aabbccddeeff, 0x7766554433221100]);
        of_limbs.chain([other, !other, other >> 70, other << 70]).collect()
    }

    fn amounts() -> impl Iterator<Item = U256> {
        let large = (8..256).map(|bit| U256::ONE << bit as usize);
        (0..=300).map(U256::from).chain(large).chain([U256::MAX])
    }

    /// Compares `op` with `expected`, for operands that are only known at run time.
    fn check<const N: usize>(
        op: impl Fn(Builder, [Word; N]) -> Word,
        expected: impl Fn([U256; N]) -> U256,
        operands: impl Iterator<Item = [U256; N]>,
    ) {
        let f = compile(op);
        for operands in operands {
            assert_eq!(run(f, operands), expected(operands), "{operands:x?}");
        }
    }

    fn pairs() -> impl Iterator<Item = [U256; 2]> {
        numbers().into_iter().flat_map(|x| numbers().into_iter().map(move |y| [x, y]))
    }

    #[test]
    fn bitwise() {
        check(|b, [x, y]| emit_u256_and(b, x, y), |[x, y]| x & y, pairs());
        check(|b, [x, y]| emit_u256_or(b, x, y), |[x, y]| x | y, pairs());
        check(|b, [x, y]| emit_u256_xor(b, x, y), |[x, y]| x ^ y, pairs());
        check(|b, [x]| emit_u256_not(b, x), |[x]| !x, numbers().into_iter().map(|x| [x]));
    }

    #[test]
    fn arithmetic() {
        check(|b, [x, y]| emit_u256_add(b, x, y), |[x, y]| x.wrapping_add(y), pairs());
        check(|b, [x, y]| emit_u256_sub(b, x, y), |[x, y]| x.wrapping_sub(y), pairs());
        check(|b, [x, y]| emit_u256_mul(b, x, y), |[x, y]| x.wrapping_mul(y), pairs());
    }

    #[test]
    fn comparisons() {
        // A set sign bit makes a number lower.
        let signed = |x: U256| (!x.bit(255), x);
        let less = |b: Builder, [x, y]: [Word; 2]| {
            let less = emit_u256_lt(b, x, y);
            emit_u256_from_flag(b, less)
        };
        let signed_less = |b: Builder, [x, y]: [Word; 2]| {
            let less = emit_u256_slt(b, x, y);
            emit_u256_from_flag(b, less)
        };
        let equal = |b: Builder, [x, y]: [Word; 2]| {
            let equal = emit_u256_eq(b, x, y);
            emit_u256_from_flag(b, equal)
        };
        let zero = |b: Builder, [x]: [Word; 1]| {
            let zero = emit_u256_iszero(b, x);
            emit_u256_from_flag(b, zero)
        };
        check(less, |[x, y]| U256::from(x < y), pairs());
        check(signed_less, |[x, y]| U256::from(signed(x) < signed(y)), pairs());
        check(equal, |[x, y]| U256::from(x == y), pairs());
        check(zero, |[x]| U256::from(x.is_zero()), numbers().into_iter().map(|x| [x]));
    }

    type Shift = (fn(Builder, Word, Word) -> Word, fn(U256, usize) -> U256);
    const SHIFTS: [Shift; 3] = [
        (emit_u256_shl, |x, n| x << n),
        (emit_u256_shr, |x, n| x >> n),
        (emit_u256_sar, |x, n| x.arithmetic_shr(n)),
    ];

    #[test]
    fn shifts() {
        for (op, expected) in SHIFTS {
            // From 256 on, the result stays the same.
            let expected = |[n, x]: [U256; 2]| expected(x, n.saturating_to::<usize>().min(256));
            let operands = amounts().flat_map(|n| numbers().into_iter().map(move |x| [n, x]));
            check(|b, [n, x]| op(b, n, x), expected, operands);
            for n in [0, 1, 63, 64, 65, 127, 128, 192, 255, 256].map(U256::from).into_iter().chain([U256::ONE << 64]) {
                let with_constant = |b: Builder, [x]: [Word; 1]| {
                    let n = emit_u256_constant(b, n.into_limbs());
                    op(b, n, x)
                };
                check(with_constant, |[x]| expected([n, x]), numbers().into_iter().map(|x| [x]));
            }
        }
    }

    #[test]
    fn bytes() {
        let expected = |[i, x]: [U256; 2]| {
            U256::from(x.to_be_bytes::<32>().get(i.saturating_to::<usize>()).copied().unwrap_or(0))
        };
        let operands = amounts().flat_map(|i| numbers().into_iter().map(move |x| [i, x]));
        check(|b, [i, x]| emit_u256_byte(b, i, x), expected, operands);
    }

    #[test]
    fn sign_extension() {
        let large = [64, 128, 192].map(|bit| U256::ONE << bit as usize);
        for index in (0..33).map(U256::from).chain(large).chain([U256::MAX]) {
            let expected = |[x]: [U256; 1]| {
                let mut bytes = x.to_le_bytes::<32>();
                let above = index.saturating_to::<usize>().min(31) + 1;
                let sign = if bytes[above - 1] >= 0x80 { 0xff } else { 0 };
                bytes[above..].fill(sign);
                U256::from_le_bytes(bytes)
            };
            let operands = numbers().into_iter().map(|x| [x]);
            check(|b, [x]| emit_u256_signextend(b, index.into_limbs(), x), expected, operands);
        }
    }

    #[test]
    fn leading_zeros() {
        let powers = (0..256).map(|n| U256::ONE << n as usize);
        let operands = numbers().into_iter().chain(powers).map(|x| [x]);
        check(|b, [x]| emit_u256_clz(b, x), |[x]| U256::from(x.leading_zeros()), operands);
    }
}
