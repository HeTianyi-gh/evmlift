//! Emits CLIF for what generated code does inline. `emit_u256_mul`, for example, does not multiply: it adds
//! instructions to the function being built that will, and returns the SSA values that will hold the product.
//!
//! `emit_u256_*` take their operands in the EVM's order, topmost first. Only `emit_u256_signextend` needs one of them
//! to be constant. The others leave out what limbs that are known to be zero or constant make unnecessary: Cranelift
//! folds constants, but not where a carry or borrow is involved.

use crate::lift::Limbs;
use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{InstBuilder, InstructionData, MemFlagsData, Opcode, Value, ValueDef, types::*};
use cranelift_frontend::FunctionBuilder;
use ruint::aliases::U256;

/// A 256-bit word in generated code: four `I64`, least significant first.
pub type Word = [Value; 4];
type Builder<'a, 'b> = &'a mut FunctionBuilder<'b>;

pub fn emit_u256_constant(b: Builder, limbs: Limbs) -> Word {
    limbs.map(|limb| b.ins().iconst(I64, limb as i64))
}

/// The value of a constant.
pub fn constant(b: &FunctionBuilder, v: Value) -> Option<u64> {
    let ValueDef::Result(inst, _) = b.func.dfg.value_def(v) else { return None };
    match b.func.dfg.insts[inst] {
        InstructionData::UnaryImm { opcode: Opcode::Iconst, imm } if b.func.dfg.value_type(v) == I64 => {
            Some(imm.bits() as u64)
        }
        _ => None,
    }
}

pub fn u256_constant(b: &FunctionBuilder, x: Word) -> Option<Limbs> {
    let [x0, x1, x2, x3] = x.map(|limb| constant(b, limb));
    Some([x0?, x1?, x2?, x3?])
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
    std::array::from_fn(|i| match (constant(b, x[i]), constant(b, y[i])) {
        (Some(0), _) | (_, Some(u64::MAX)) => x[i],
        (_, Some(0)) | (Some(u64::MAX), _) => y[i],
        _ => b.ins().band(x[i], y[i]),
    })
}

pub fn emit_u256_or(b: Builder, x: Word, y: Word) -> Word {
    std::array::from_fn(|i| match (constant(b, x[i]), constant(b, y[i])) {
        (Some(0), _) => y[i],
        (_, Some(0)) => x[i],
        _ => b.ins().bor(x[i], y[i]),
    })
}

pub fn emit_u256_xor(b: Builder, x: Word, y: Word) -> Word {
    std::array::from_fn(|i| match (constant(b, x[i]), constant(b, y[i])) {
        (Some(0), _) => y[i],
        (_, Some(0)) => x[i],
        _ => b.ins().bxor(x[i], y[i]),
    })
}

pub fn emit_u256_not(b: Builder, x: Word) -> Word {
    x.map(|x| match constant(b, x) {
        Some(x) => b.ins().iconst(I64, !x as i64),
        None => b.ins().bnot(x),
    })
}

/// A carry or a borrow: an `I8`, 0 or 1, or `None` if it is known to be 0.
pub type Carry = Option<Value>;

fn emit_add_with_carry(b: Builder, x: Value, y: Value, carry: Carry) -> (Value, Carry) {
    let (r, carry) = match (constant(b, x), constant(b, y), carry) {
        (Some(0), _, None) => return (y, None),
        (_, Some(0), None) => return (x, None),
        (Some(0), Some(0), Some(carry)) => return (b.ins().uextend(I64, carry), None),
        (Some(0), Some(u64::MAX), Some(carry)) | (Some(u64::MAX), Some(0), Some(carry)) => {
            let carry_word = b.ins().uextend(I64, carry);
            return (b.ins().iadd_imm_s(carry_word, -1), Some(carry));
        }
        (_, _, None) => b.ins().uadd_overflow(x, y),
        (_, _, Some(carry)) => b.ins().uadd_overflow_cin(x, y, carry),
    };
    (r, Some(carry))
}

fn emit_sub_with_borrow(b: Builder, x: Value, y: Value, borrow: Carry) -> (Value, Carry) {
    let (r, borrow) = match (constant(b, x), constant(b, y), borrow) {
        (_, Some(0), None) => return (x, None),
        (Some(0), Some(0), Some(borrow)) => {
            let borrow_word = b.ins().uextend(I64, borrow);
            return (b.ins().ineg(borrow_word), Some(borrow));
        }
        (_, _, None) => b.ins().usub_overflow(x, y),
        (_, _, Some(borrow)) => b.ins().usub_overflow_bin(x, y, borrow),
    };
    (r, Some(borrow))
}

/// The carry tells whether the sum is less than `x`, and equally than `y`.
pub fn emit_u256_add(b: Builder, x: Word, y: Word) -> (Word, Carry) {
    let mut carry = None;
    let sum = std::array::from_fn(|i| {
        let r;
        (r, carry) = emit_add_with_carry(b, x[i], y[i], carry);
        r
    });
    (sum, carry)
}

/// The borrow tells whether `x` is less than the difference, and equally than `y`.
pub fn emit_u256_sub(b: Builder, x: Word, y: Word) -> (Word, Carry) {
    let mut borrow = None;
    let difference = std::array::from_fn(|i| {
        let r;
        (r, borrow) = emit_sub_with_borrow(b, x[i], y[i], borrow);
        r
    });
    (difference, borrow)
}

/// Both halves of the product, the low one first.
fn emit_u64_mul_wide(b: Builder, x: Value, y: Value) -> (Value, Value) {
    let (x, y) = (b.ins().uextend(I128, x), b.ins().uextend(I128, y));
    let product = b.ins().imul(x, y);
    b.ins().isplit(product)
}

pub fn emit_u256_mul(b: Builder, x: Word, y: Word) -> Word {
    // Schoolbook multiplication, one limb of `y` after the other. What only affects bits above 256 is left out.
    let zero = b.ins().iconst(I64, 0);
    let mut r = [zero; 4];
    for j in (0..4).filter(|&j| constant(b, y[j]) != Some(0)).collect::<Vec<_>>() {
        let (mut low, mut high) = ([zero; 4], [zero; 4]);
        for i in (0..4 - j).filter(|&i| constant(b, x[i]) != Some(0)).collect::<Vec<_>>() {
            if i + j == 3 {
                low[3] = b.ins().imul(x[i], y[j]);
            } else {
                (low[i + j], high[i + j + 1]) = emit_u64_mul_wide(b, x[i], y[j]);
            }
        }
        r = emit_u256_add(b, r, low).0;
        r = emit_u256_add(b, r, high).0;
    }
    r
}

// The following only cover operands that are not too large, as almost all are. They return a quotient, and an `I8` that
// tells whether it is right. If it is 0, the quotient means nothing.

/// `x * y / x`, where the product is taken modulo 2^256.
pub fn emit_u256_div_product(b: Builder, x: Word, y: Word) -> (Word, Value) {
    // The product of two numbers below 2^128 does not wrap.
    let too_large = emit_any_bit(b, &[x[2], x[3], y[2], y[3]]);
    let zero = b.ins().iconst(I64, 0);
    (emit_other_factor(b, x, y, zero), b.ins().icmp_imm_s(IntCC::Equal, too_large, 0))
}

/// The same for `SDIV`.
pub fn emit_u256_sdiv_product(b: Builder, x: Word, y: Word) -> (Word, Value) {
    // Numbers from -2^127 to 2^127 - 1 are those whose upper half only repeats the sign. Their product does not wrap.
    let [[x2, x3], [y2, y3]] = [x, y].map(|v| {
        let sign = b.ins().sshr_imm_u(v[1], 63);
        [v[2], v[3]].map(|limb| b.ins().bxor(limb, sign))
    });
    let too_large = emit_any_bit(b, &[x2, x3, y2, y3]);
    (emit_other_factor(b, x, y, y[2]), b.ins().icmp_imm_s(IntCC::Equal, too_large, 0))
}

/// `x / d`, where `d` is not zero.
pub fn emit_u256_div_constant(b: Builder, x: Word, d: u128) -> (Word, Value) {
    let shift = |b: Builder, x, n: u32| {
        let n = emit_u256_constant(b, [n.into(), 0, 0, 0]);
        emit_u256_shr(b, n, x)
    };
    if d.is_power_of_two() {
        return (shift(b, x, d.trailing_zeros()), b.ins().iconst(I8, 1));
    }
    // Multiply by the reciprocal, as a fraction of 2^(127 + bits) rounded up. Its error is at most one unit, so for `x`
    // below 2^127 the product is less than 2^-bits too high. This is less than 1/d, so it does not reach the next
    // integer. As `d` is above 2^(bits - 1), the reciprocal takes no more than 128 bits.
    let bits = 128 - d.leading_zeros();
    let reciprocal = (U256::ONE << (127 + bits) as usize) / U256::from(d) + U256::ONE;
    let (reciprocal, zero) = (emit_u256_constant(b, reciprocal.into_limbs()), b.ins().iconst(I64, 0));
    let product = emit_u256_mul(b, [x[0], x[1], zero, zero], reciprocal);
    let from_127 = b.ins().ushr_imm_u(x[1], 63);
    let too_large = emit_any_bit(b, &[from_127, x[2], x[3]]);
    (shift(b, product, 127 + bits), b.ins().icmp_imm_s(IntCC::Equal, too_large, 0))
}

/// The same for `SDIV`.
pub fn emit_u256_sdiv_constant(b: Builder, x: Word, d: u128) -> (Word, Value) {
    let sign = [b.ins().sshr_imm_u(x[3], 63); 4];
    let negate_if_negative = |b: Builder, v: Word| {
        let flipped = emit_u256_xor(b, v, sign);
        emit_u256_sub(b, flipped, sign).0
    };
    let absolute = negate_if_negative(b, x);
    let (quotient, is_right) = emit_u256_div_constant(b, absolute, d);
    (negate_if_negative(b, quotient), is_right)
}

/// `y`, or zero if `x` is zero. Both upper limbs of `y` are `upper`, and `x` is not only set in its upper half.
fn emit_other_factor(b: Builder, x: Word, y: Word, upper: Value) -> Word {
    let (any, zero) = (b.ins().bor(x[0], x[1]), b.ins().iconst(I64, 0));
    let [low, middle, upper] = [y[0], y[1], upper].map(|limb| b.ins().select(any, limb, zero));
    [low, middle, upper, upper]
}

// Comparisons return an `I8`, 0 or 1, which a branch can use directly.

pub fn emit_u256_lt(b: Builder, x: Word, y: Word) -> Value {
    emit_less(b, &x, &y)
}

/// Whether `x < y`, for as many limbs as they have.
fn emit_less(b: Builder, mut x: &[Value], mut y: &[Value]) -> Value {
    let is_zero = |b: &FunctionBuilder, v: &Value| constant(b, *v) == Some(0);
    let mut len = x.len();
    while len > 1 && is_zero(b, &x[len - 1]) && is_zero(b, &y[len - 1]) {
        len -= 1;
    }
    (x, y) = (&x[..len], &y[..len]);
    // If the other number has a bit in limbs where this one has none, that decides.
    let used = |b: &FunctionBuilder, v: &[Value]| v.iter().rposition(|v| !is_zero(b, v)).map_or(1, |i| i + 1);
    let (used_x, used_y) = (used(b, x), used(b, y));
    if used_y < len {
        let above = emit_any_bit(b, &x[used_y..]);
        let none_above = b.ins().icmp_imm_s(IntCC::Equal, above, 0);
        let less = emit_less(b, &x[..used_y], &y[..used_y]);
        return b.ins().band(none_above, less);
    }
    if used_x < len {
        let above = emit_any_bit(b, &y[used_x..]);
        let any_above = b.ins().icmp_imm_s(IntCC::NotEqual, above, 0);
        let less = emit_less(b, &x[..used_x], &y[..used_x]);
        return b.ins().bor(any_above, less);
    }
    if len == 1 {
        return b.ins().icmp(IntCC::UnsignedLessThan, x[0], y[0]);
    }
    let mut borrow = None;
    for (x, y) in x.iter().zip(y) {
        borrow = emit_sub_with_borrow(b, *x, *y, borrow).1;
    }
    borrow.unwrap_or_else(|| b.ins().iconst(I8, 0))
}

pub fn emit_u256_slt(b: Builder, mut x: Word, mut y: Word) -> Value {
    let is_positive = |b: &FunctionBuilder, v: Value| constant(b, v).is_some_and(|v| v >> 63 == 0);
    match (is_positive(b, x[3]), is_positive(b, y[3])) {
        (true, true) => emit_less(b, &x, &y),
        // A negative number is also the higher one if read as unsigned.
        (false, true) => {
            let negative = b.ins().icmp_imm_s(IntCC::SignedLessThan, x[3], 0);
            let less = emit_less(b, &x, &y);
            b.ins().bor(negative, less)
        }
        (true, false) => {
            let positive = b.ins().icmp_imm_s(IntCC::SignedGreaterThanOrEqual, y[3], 0);
            let less = emit_less(b, &x, &y);
            b.ins().band(positive, less)
        }
        (false, false) => {
            // With the sign bits flipped, unsigned order is the signed order.
            x[3] = b.ins().bxor_imm_u(x[3], 1 << 63);
            y[3] = b.ins().bxor_imm_u(y[3], 1 << 63);
            emit_less(b, &x, &y)
        }
    }
}

pub fn emit_u256_eq(b: Builder, x: Word, y: Word) -> Value {
    let difference = emit_u256_xor(b, x, y);
    emit_u256_iszero(b, difference)
}

pub fn emit_u256_iszero(b: Builder, x: Word) -> Value {
    let any = emit_any_bit(b, &x);
    b.ins().icmp_imm_s(IntCC::Equal, any, 0)
}

/// Not zero if any bit of these values is set.
pub fn emit_any_bit(b: Builder, v: &[Value]) -> Value {
    let mut v: Vec<Value> = v.iter().copied().filter(|&v| constant(b, v) != Some(0)).collect();
    // In pairs, so that they do not all wait for each other.
    while v.len() > 1 {
        v = v.chunks(2).map(|v| if let [x, y] = *v { b.ins().bor(x, y) } else { v[0] }).collect();
    }
    v.pop().unwrap_or_else(|| b.ins().iconst(I64, 0))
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
    if let Some(n) = u256_constant(b, n) {
        let [n @ 0..256, 0, 0, 0] = n else { return [fill; 4] };
        let (limbs, bits) = (n as usize / 64, n as i64 % 64);
        // By whole limbs.
        let from = |i: usize| if i < limbs { fill } else { x[i - limbs] };
        return std::array::from_fn(|i| {
            let (this, before) = (from(i), if i == 0 { fill } else { from(i - 1) });
            if bits == 0 || constant(b, this) == Some(0) && constant(b, before) == Some(0) {
                return this;
            }
            let (forth_by, back_by) = (b.ins().iconst(I64, bits), b.ins().iconst(I64, 64 - bits));
            let kept = forth(b, this, forth_by);
            let received = back(b, before, back_by);
            match (constant(b, this), constant(b, before)) {
                (Some(0), _) => received,
                (_, Some(0)) => kept,
                _ => b.ins().bor(kept, received),
            }
        });
    }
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
    let all_out = emit_any_bit(b, &[from_256, n[1], n[2], n[3]]);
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
    let outside = emit_any_bit(b, &[from_32, i[1], i[2], i[3]]);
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

pub fn emit_u256_load_big_endian(b: Builder, pointer: Value, offset: i32) -> Word {
    std::array::from_fn(|limb| {
        let bytes = b.ins().load(I64, UNALIGNED, pointer, offset + 24 - 8 * limb as i32);
        b.ins().bswap(bytes)
    })
}

pub fn emit_u256_store_big_endian(b: Builder, pointer: Value, offset: i32, x: Word) {
    for (limb, value) in x.into_iter().enumerate() {
        let bytes = b.ins().bswap(value);
        b.ins().store(UNALIGNED, bytes, pointer, offset + 24 - 8 * limb as i32);
    }
}

pub fn emit_u256_store_lowest_byte(b: Builder, pointer: Value, offset: i32, x: Word) {
    b.ins().istore8(UNALIGNED, x[0], pointer, offset);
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

/// `x`, or the highest `u64` if it is beyond that.
pub fn emit_u64_saturating(b: Builder, x: Word) -> Value {
    let above = emit_any_bit(b, &x[1..]);
    let highest = b.ins().iconst(I64, -1);
    b.ins().select(above, highest, x[0])
}

/// Not zero if `offset` is at least 2^63, which is beyond the end of any memory. Below that, adding a length does not
/// wrap around.
pub fn emit_is_far(b: Builder, offset: Word) -> Value {
    let bit_63 = match constant(b, offset[0]) {
        Some(low) => b.ins().iconst(I64, (low >> 63) as i64),
        None => b.ins().ushr_imm_u(offset[0], 63),
    };
    emit_any_bit(b, &[bit_63, offset[1], offset[2], offset[3]])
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

    /// Compares `op` with `expected` while some limbs are constant, for which there is other code.
    fn check_constants<const N: usize>(op: impl Fn(Builder, [Word; N]) -> Word, expected: impl Fn([U256; N]) -> U256) {
        const LIMBS: [u64; 4] = [0, 1, 1 << 63, u64::MAX];
        let digit = |n: usize, base: usize, i: usize| n / base.pow(i as u32) % base;
        // All combinations for one operand. For two, the steps are prime, so that every limb takes every value.
        let [step_of_constants, step_of_operands] = if N == 1 { [1, 1] } else { [389, 211] };
        for constants in (0..5usize.pow(4 * N as u32)).step_by(step_of_constants) {
            let constant = |i| LIMBS.get(digit(constants, 5, i)).copied();
            let with_constants = |b: Builder, mut operands: [Word; N]| {
                for (i, limb) in operands.as_flattened_mut().iter_mut().enumerate() {
                    *limb = constant(i).map_or(*limb, |constant| b.ins().iconst(I64, constant as i64));
                }
                op(b, operands)
            };
            let operands = (0..4usize.pow(4 * N as u32)).step_by(step_of_operands).map(|n| {
                let limb = |i| constant(i).unwrap_or(LIMBS[digit(n, 4, i)]);
                std::array::from_fn(|word| U256::from_limbs(std::array::from_fn(|i| limb(4 * word + i))))
            });
            check(with_constants, &expected, operands);
        }
    }

    /// Compares `op` with `expected` for operands that are only known at run time, and with constants.
    fn check_pairs(op: impl Fn(Builder, [Word; 2]) -> Word, expected: impl Fn([U256; 2]) -> U256) {
        check(&op, &expected, pairs());
        check_constants(op, expected);
    }

    #[test]
    fn bitwise() {
        check_pairs(|b, [x, y]| emit_u256_and(b, x, y), |[x, y]| x & y);
        check_pairs(|b, [x, y]| emit_u256_or(b, x, y), |[x, y]| x | y);
        check_pairs(|b, [x, y]| emit_u256_xor(b, x, y), |[x, y]| x ^ y);
        check(|b, [x]| emit_u256_not(b, x), |[x]| !x, numbers().into_iter().map(|x| [x]));
        check_constants(|b, [x]| emit_u256_not(b, x), |[x]| !x);
    }

    #[test]
    fn arithmetic() {
        check_pairs(|b, [x, y]| emit_u256_add(b, x, y).0, |[x, y]| x.wrapping_add(y));
        check_pairs(|b, [x, y]| emit_u256_sub(b, x, y).0, |[x, y]| x.wrapping_sub(y));
        let word = |b: Builder, carry: Carry| {
            let carry = carry.unwrap_or_else(|| b.ins().iconst(I8, 0));
            emit_u256_from_flag(b, carry)
        };
        let carry = |b: Builder, [x, y]: [Word; 2]| {
            let (_, carry) = emit_u256_add(b, x, y);
            word(b, carry)
        };
        let borrow = |b: Builder, [x, y]: [Word; 2]| {
            let (_, borrow) = emit_u256_sub(b, x, y);
            word(b, borrow)
        };
        check_pairs(carry, |[x, y]| U256::from(x.overflowing_add(y).1));
        check_pairs(borrow, |[x, y]| U256::from(x.overflowing_sub(y).1));
        check_pairs(|b, [x, y]| emit_u256_mul(b, x, y), |[x, y]| x.wrapping_mul(y));
    }

    /// A word if it is right, and otherwise a number that no test expects as a quotient.
    fn emit_checked(b: Builder, (word, is_right): (Word, Value)) -> Word {
        let wrong = emit_u256_constant(b, WRONG.into_limbs());
        std::array::from_fn(|i| b.ins().select(is_right, word[i], wrong[i]))
    }

    const WRONG: U256 = U256::from_limbs([0xbad, 0xbad, 0xbad, 0xbad]);

    fn magnitude(x: U256) -> U256 {
        if x.bit(255) { x.wrapping_neg() } else { x }
    }

    /// `SDIV`. The lowest number divided by -1 wraps to itself.
    fn sdiv(x: U256, y: U256) -> U256 {
        let quotient = magnitude(x).checked_div(magnitude(y)).unwrap_or(U256::ZERO);
        if x.bit(255) != y.bit(255) { quotient.wrapping_neg() } else { quotient }
    }

    #[test]
    fn quotients_of_products() {
        let small = |x: U256| x.bit_len() <= 128;
        let expected = |[x, y]: [U256; 2]| match small(x) && small(y) {
            true => x.wrapping_mul(y).checked_div(x).unwrap_or(U256::ZERO),
            false => WRONG,
        };
        let op = |b: Builder, [x, y]: [Word; 2]| {
            let quotient = emit_u256_div_product(b, x, y);
            emit_checked(b, quotient)
        };
        check(op, expected, pairs());

        let small = |x: U256| magnitude(x).bit_len() <= 127 || x == U256::MAX << 127;
        let expected = |[x, y]: [U256; 2]| match small(x) && small(y) {
            true => sdiv(x.wrapping_mul(y), x),
            false => WRONG,
        };
        let op = |b: Builder, [x, y]: [Word; 2]| {
            let quotient = emit_u256_sdiv_product(b, x, y);
            emit_checked(b, quotient)
        };
        check(op, expected, pairs());
    }

    #[test]
    fn constant_divisors() {
        let mut random = 1_u128;
        let mut random = || {
            random = random
                .wrapping_mul(0xda942042e4dd58b5_u128 << 64 | 0x2360ed051fc65da4)
                .wrapping_add(0x5851f42d4c957f2d);
            random ^ random >> 64
        };
        let powers = (0..128).flat_map(|n| [1 << n, (1 << n) + 1, (1_u128 << n) - 1]);
        let of_ten = (0..38).map(|n| 10_u128.pow(n));
        let others: Vec<u128> = (0..254).map(|n| random() >> (n % 127)).collect();
        for d in powers.chain(of_ten).chain(others).filter(|&d| d > 0) {
            // Where the quotient changes, a wrong reciprocal shows first.
            let highest = ((1 << 127) - 1) / d;
            let quotients = (0..60).map(|n| random() >> 1 >> (n * 2)).chain([1, 2, highest / 2, highest]);
            let near_multiples = quotients.flat_map(|q| {
                let multiple = U256::from(q.min(highest) * d);
                [multiple, multiple.wrapping_sub(U256::ONE), multiple + U256::ONE]
            });
            let operands: Vec<[U256; 1]> =
                near_multiples.chain(numbers()).flat_map(|x| [[x], [x.wrapping_neg()]]).collect();
            let is_right = |x: U256| d.is_power_of_two() || x.bit_len() <= 127;

            let expected = |[x]: [U256; 1]| if is_right(x) { x / U256::from(d) } else { WRONG };
            let op = |b: Builder, [x]: [Word; 1]| {
                let quotient = emit_u256_div_constant(b, x, d);
                emit_checked(b, quotient)
            };
            check(op, expected, operands.iter().copied());

            let expected = |[x]: [U256; 1]| if is_right(magnitude(x)) { sdiv(x, U256::from(d)) } else { WRONG };
            let op = |b: Builder, [x]: [Word; 1]| {
                let quotient = emit_u256_sdiv_constant(b, x, d);
                emit_checked(b, quotient)
            };
            check(op, expected, operands.iter().copied());
        }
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
        check_pairs(less, |[x, y]| U256::from(x < y));
        check_pairs(signed_less, |[x, y]| U256::from(signed(x) < signed(y)));
        check_pairs(equal, |[x, y]| U256::from(x == y));
        check(zero, |[x]| U256::from(x.is_zero()), numbers().into_iter().map(|x| [x]));
    }

    #[test]
    fn far_offsets() {
        let far = |b: Builder, [offset]: [Word; 1]| {
            let far = emit_is_far(b, offset);
            let is_far = b.ins().icmp_imm_s(IntCC::NotEqual, far, 0);
            emit_u256_from_flag(b, is_far)
        };
        let expected = |[offset]: [U256; 1]| U256::from(offset >= U256::ONE << 63);
        let around = [(1u64 << 63) - 1, 1 << 63, (1 << 63) + 1].map(U256::from);
        check(far, expected, numbers().into_iter().chain(around).map(|x| [x]));
        check_constants(far, expected);
        for x in around {
            let constant = |b: Builder, _: [Word; 1]| {
                let x = emit_u256_constant(b, x.into_limbs());
                far(b, [x])
            };
            check(constant, |_| expected([x]), [[x]].into_iter());
        }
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
