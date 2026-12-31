//! An `ecrecover` for hosts, which takes 28% less time than libsecp256k1 on Zen 5. Compiled code never calls it: a
//! contract reaches precompiles through the host, which is free to use this one.
//!
//! **Not audited, and not constant-time.** Only for public data, never for signing. Where a wrong answer costs more
//! than a wrong simulation, as in consensus, use an audited library.
//!
//! The method, and numbers in four full limbs instead of five with spare bits, are from [Guillotine] by its authors
//! (MIT License), which has it in Zig.
//!
//! [Guillotine]: https://github.com/evmts/guillotine

use crate::helpers::keccak;
use crate::host::Address;
use ruint::aliases::{U256, U512};
use ruint::uint;
use std::hint::cold_path;
use std::sync::LazyLock;

// The curve secp256k1, y^2 = x^3 + 7 modulo `P`, from https://www.secg.org/sec2-v2.pdf. Its points are the multiples of
// the generator, and their number `N` is prime.
uint! {
const P: U256 = 0xfffffffffffffffffffffffffffffffffffffffffffffffffffffffefffffc2f_U256;
const N: U256 = 0xfffffffffffffffffffffffffffffffebaaedce6af48a03bbfd25e8cd0364141_U256;
const GENERATOR: Point = [
    0x79be667ef9dcbbac55a06295ce870b07029bfcdb2dce28d959f2815b16f81798_U256.into_limbs(),
    0x483ada7726a3c4655da4fbfc0e1108a8fd17b448a68554199c47d08ffb10d4b8_U256.into_limbs(),
];

// `(BETA * x, y)` is `(x, y)` times a certain number lambda. With that, half as many doublings are enough: see `split`.
// `A1 - MINUS_B1 * lambda` and `A2 + A1 * lambda` are multiples of `N`. libsecp256k1 uses the same numbers and derives
// them in its `scalar_impl.h`.
const BETA: Element = 0x7ae96a2b657c07106e64479eac3434e99cf0497512f58995c1396c28719501ee_U256.into_limbs();
const A1: U256 = 0x3086d221a7d46bcde86c90e49284eb15_U256;
const MINUS_B1: U256 = 0xe4437ed6010e88286f547fa90abfe4c3_U256;
const A2: U256 = 0x114ca50f7a8e2f3f657c1108d9d44cfd8_U256;
/// 2^384 * A1 / N, rounded.
const G1: U256 = 0x3086d221a7d46bcde86c90e49284eb153daa8a1471e8ca7fe893209a45dbb031_U256;
/// 2^384 * MINUS_B1 / N, rounded.
const G2: U256 = 0xe4437ed6010e88286f547fa90abfe4c4221208ac9df506c61571b4ae8ac47f71_U256;
}

/// The address whose key signed `hash`, or `None` if the signature is invalid. `signature` is `r` and `s`, big-endian.
/// As in the precompile, any `s` below the group order is fine. `y_is_odd` is `v - 27`.
pub fn recover(hash: &[u8; 32], signature: &[u8; 64], y_is_odd: bool) -> Option<Address> {
    let [x, y] = recover_key(hash, signature, y_is_odd)?.map(U256::from_limbs);
    let mut key = [0; 64];
    key[..32].copy_from_slice(&x.to_be_bytes::<32>());
    key[32..].copy_from_slice(&y.to_be_bytes::<32>());
    keccak(&key).last_chunk().copied()
}

fn recover_key(hash: &[u8; 32], signature: &[u8; 64], y_is_odd: bool) -> Option<Point> {
    let [r, s] = [&signature[..32], &signature[32..]].map(U256::from_be_slice);
    if r.is_zero() || r >= N || s.is_zero() || s >= N {
        return None;
    }
    let x = r.into_limbs();
    let y = sqrt(add(mul(sqr(x), x), [7, 0, 0, 0]))?;
    let y = if (y[0] & 1 == 1) == y_is_odd { y } else { neg(y) };
    let r_inverse = r.inv_mod(N)?;
    let hash = U256::from_be_bytes(*hash).reduce_mod(N);
    multiply((N - hash).mul_mod(r_inverse, N), s.mul_mod(r_inverse, N), [x, y])
}

/// A number modulo `P`, always below `P`.
type Element = [u64; 4];
const ZERO: Element = [0; 4];
const ONE: Element = [1, 0, 0, 0];

/// 2^256 modulo `P`. As it is so small, carries out of the top are easy to put back in at the bottom.
const FOLD: u64 = 0x1_0000_03d1;

// The speed depends on LLVM keeping each addition one chain of `adc`, and all limbs in registers. It does with the
// functions below, but conditions on a carry become unpredictable jumps, and passing elements to functions that are not
// inlined sends them through memory.

#[inline(always)]
fn add_limbs(a: [u64; 4], b: [u64; 4]) -> ([u64; 4], bool) {
    let (r0, c) = a[0].overflowing_add(b[0]);
    let (r1, c) = a[1].carrying_add(b[1], c);
    let (r2, c) = a[2].carrying_add(b[2], c);
    let (r3, c) = a[3].carrying_add(b[3], c);
    ([r0, r1, r2, r3], c)
}

#[inline(always)]
fn sub_limbs(a: [u64; 4], b: [u64; 4]) -> ([u64; 4], bool) {
    let (r0, c) = a[0].overflowing_sub(b[0]);
    let (r1, c) = a[1].borrowing_sub(b[1], c);
    let (r2, c) = a[2].borrowing_sub(b[2], c);
    let (r3, c) = a[3].borrowing_sub(b[3], c);
    ([r0, r1, r2, r3], c)
}

#[inline(always)]
fn fold_if(condition: bool) -> [u64; 4] {
    [u64::from(condition).wrapping_neg() & FOLD, 0, 0, 0]
}

/// `sum`, plus 2^256 if `carry`, modulo `P`. With `carry`, `sum + FOLD` must be below `P`.
#[inline(always)]
fn finish(sum: [u64; 4], carry: bool) -> Element {
    if carry | (sum[3] == u64::MAX) {
        cold_path();
        let is_large = sum[1] & sum[2] & sum[3] == u64::MAX && sum[0] >= P.as_limbs()[0];
        return add_limbs(sum, fold_if(carry | is_large)).0;
    }
    sum
}

#[inline(always)]
fn add(a: Element, b: Element) -> Element {
    let (sum, carry) = add_limbs(a, b);
    // This cannot carry again: the sum of two elements is at most 2P - 2.
    finish(add_limbs(sum, fold_if(carry)).0, false)
}

#[inline(always)]
fn sub(a: Element, b: Element) -> Element {
    let (difference, borrow) = sub_limbs(a, b);
    sub_limbs(difference, fold_if(borrow)).0
}

#[inline(always)]
fn neg(a: Element) -> Element {
    sub(ZERO, a)
}

#[inline(always)]
fn half(a: Element) -> Element {
    // Odd numbers need `P` added first, which is 2^256 - FOLD.
    let is_odd = a[0] & 1 == 1;
    let (s, borrow) = sub_limbs(a, fold_if(is_odd));
    let top = u64::from(is_odd ^ borrow);
    [s[0] >> 1 | s[1] << 63, s[1] >> 1 | s[2] << 63, s[2] >> 1 | s[3] << 63, s[3] >> 1 | top << 63]
}

#[inline(always)]
fn is_zero(a: Element) -> bool {
    a[0] | a[1] | a[2] | a[3] == 0
}

#[inline(always)]
fn mul_limb(a: u64, b: u64) -> (u64, u64) {
    let product = u128::from(a) * u128::from(b);
    (product as u64, (product >> 64) as u64)
}

/// `sum + a * b`. Low and high halves of the products are added one after the other, so that each is one chain.
#[inline(always)]
fn add_product(sum: [u64; 4], a: [u64; 4], b: u64) -> [u64; 5] {
    let [(l0, h0), (l1, h1), (l2, h2), (l3, h3)] = a.map(|a| mul_limb(a, b));
    let ([r0, r1, r2, r3], carry) = add_limbs(sum, [l0, l1, l2, l3]);
    let ([r1, r2, r3, r4], _) = add_limbs([r1, r2, r3, h3 + u64::from(carry)], [h0, h1, h2, 0]);
    [r0, r1, r2, r3, r4]
}

#[inline(always)]
fn reduce([r0, r1, r2, r3, high @ ..]: [u64; 8]) -> Element {
    let [r0, r1, r2, r3, r4] = add_product([r0, r1, r2, r3], high, FOLD);
    let (low, high) = mul_limb(r4, FOLD);
    let (sum, carry) = add_limbs([r0, r1, r2, r3], [low, high, 0, 0]);
    finish(sum, carry)
}

#[inline(always)]
fn mul(a: Element, b: Element) -> Element {
    let [r0, r1, r2, r3, r4] = add_product(ZERO, a, b[0]);
    let [r1, r2, r3, r4, r5] = add_product([r1, r2, r3, r4], a, b[1]);
    let [r2, r3, r4, r5, r6] = add_product([r2, r3, r4, r5], a, b[2]);
    let [r3, r4, r5, r6, r7] = add_product([r3, r4, r5, r6], a, b[3]);
    reduce([r0, r1, r2, r3, r4, r5, r6, r7])
}

#[inline(always)]
fn sqr(a: Element) -> Element {
    // The products of different limbs.
    let (r1, h01) = mul_limb(a[0], a[1]);
    let (l02, h02) = mul_limb(a[0], a[2]);
    let (l03, h03) = mul_limb(a[0], a[3]);
    let (l12, h12) = mul_limb(a[1], a[2]);
    let (l13, h13) = mul_limb(a[1], a[3]);
    let (l23, h23) = mul_limb(a[2], a[3]);
    let ([r2, r3, r4, r5], c) = add_limbs([h01, h02, h03, h13], [l02, l03, l13, l23]);
    let ([r3, r4, r5, r6], _) = add_limbs([r3, r4, r5, h23 + u64::from(c)], [l12, h12, 0, 0]);
    // They count twice. LLVM would move shifts to vector registers and back.
    let ([r1, r2, r3, r4], c) = add_limbs([r1, r2, r3, r4], [r1, r2, r3, r4]);
    let (r5, c) = r5.carrying_add(r5, c);
    let (r6, c) = r6.carrying_add(r6, c);
    let r7 = u64::from(c);
    let [(r0, h0), (l1, h1), (l2, h2), (l3, h3)] = a.map(|a| mul_limb(a, a));
    let ([r1, r2, r3, r4], c) = add_limbs([r1, r2, r3, r4], [h0, l1, h1, l2]);
    let (r5, c) = r5.carrying_add(h2, c);
    let (r6, c) = r6.carrying_add(l3, c);
    reduce([r0, r1, r2, r3, r4, r5, r6, r7 + h3 + u64::from(c)])
}

#[inline(never)]
fn sqr_n(mut a: Element, n: u32) -> Element {
    for _ in 0..n {
        a = sqr(a);
    }
    a
}

fn sqrt(a: Element) -> Option<Element> {
    // If `a` has a root, a^((P + 1) / 4) is a root, because `P` is 3 modulo 4. In binary, the exponent is 223 ones, a
    // zero, 22 ones, 0000, 11 and 00. `x3` is `a` to the power of 3 ones, and so on.
    let x2 = mul(sqr(a), a);
    let x3 = mul(sqr(x2), a);
    let x6 = mul(sqr_n(x3, 3), x3);
    let x9 = mul(sqr_n(x6, 3), x3);
    let x11 = mul(sqr_n(x9, 2), x2);
    let x22 = mul(sqr_n(x11, 11), x11);
    let x44 = mul(sqr_n(x22, 22), x22);
    let x88 = mul(sqr_n(x44, 44), x44);
    let x176 = mul(sqr_n(x88, 88), x88);
    let x220 = mul(sqr_n(x176, 44), x44);
    let x223 = mul(sqr_n(x220, 3), x3);
    let root = sqr_n(mul(sqr_n(mul(sqr_n(x223, 23), x22), 6), x2), 2);
    (sqr(root) == a).then_some(root)
}

/// `x` and `y`.
type Point = [Element; 2];

/// `[x * factor^2, y * factor^3]`. In a point with a `z`, that changes `z` by `factor`.
fn scale([x, y]: Point, factor: Element) -> Point {
    let square = sqr(factor);
    [mul(x, square), mul(y, mul(square, factor))]
}

fn inverse(a: Element) -> Option<Element> {
    Some(U256::from_limbs(a).inv_mod(P)?.into_limbs())
}

/// The point `[x / z^2, y / z^3]`, or infinity if `z` is zero. That way, only the final result needs a division.
struct Sum {
    x: Element,
    y: Element,
    z: Element,
}

impl Sum {
    // Works for infinity, too. No point has a `y` of zero, because their number is odd.
    #[inline(never)]
    fn double(&mut self) {
        let xx = sqr(self.x);
        let yy = sqr(self.y);
        let slope = add(xx, half(xx));
        let t = mul(self.x, yy);
        let x = sub(sub(sqr(slope), t), t);
        self.z = mul(self.y, self.z);
        self.y = sub(mul(slope, sub(t, x)), sqr(yy));
        self.x = x;
    }

    /// Add `[x, y]`. `z` is `self.z`, times the factor that it may be short of.
    #[inline(always)]
    fn add(&mut self, [x, y]: Point, z: Element) {
        let zz = sqr(z);
        let h = sub(mul(x, zz), self.x);
        let r = sub(mul(mul(y, z), zz), self.y);
        if is_zero(h) {
            // The same point, or its opposite.
            if is_zero(r) {
                self.double();
            } else {
                self.z = ZERO;
            }
            return;
        }
        let hh = sqr(h);
        let hhh = mul(h, hh);
        let v = mul(self.x, hh);
        let x = sub(sub(sqr(r), hhh), add(v, v));
        self.y = sub(mul(r, sub(v, x)), mul(self.y, hhh));
        self.x = x;
        self.z = mul(self.z, h);
    }

    #[inline(never)]
    fn add_point(&mut self, point: Point) {
        if is_zero(self.z) {
            *self = Sum { x: point[0], y: point[1], z: ONE };
        } else {
            self.add(point, self.z);
        }
    }

    /// Add a point to a sum whose `z` is short of `factor`.
    #[inline(never)]
    fn add_unscaled_point(&mut self, point: Point, factor: Element) {
        if is_zero(self.z) {
            let [x, y] = scale(point, factor);
            *self = Sum { x, y, z: ONE };
        } else {
            self.add(point, mul(self.z, factor));
        }
    }
}

/// `point` times 1, 3, 5 and so on, all with the same `z`, which is returned as well. No two points that get added here
/// are the same or opposite, because the multiples are far below `N`.
fn odd_multiples<const COUNT: usize>([x, y]: Point) -> (Box<[Point; COUNT]>, Element) {
    let xx = sqr(x);
    let yy = sqr(y);
    let slope = add(xx, half(xx));
    let t = mul(x, yy);
    let mut table = Box::new([[t, sqr(yy)]; COUNT]);
    // Twice the point, always brought to the `z` of the latest multiple.
    let mut twice_x = sub(sub(sqr(slope), t), t);
    let mut twice_y = sub(mul(slope, sub(t, twice_x)), table[0][1]);
    // What the `z` of each multiple has on top of the one before.
    let mut factors = [ONE; COUNT];
    for i in 1..COUNT {
        let [x, y] = table[i - 1];
        let h = sub(twice_x, x);
        let r = sub(twice_y, y);
        let hh = sqr(h);
        let hhh = mul(h, hh);
        let v = mul(x, hh);
        let new_x = sub(sub(sqr(r), hhh), add(v, v));
        table[i] = [new_x, sub(mul(r, sub(v, new_x)), mul(y, hhh))];
        factors[i] = h;
        twice_x = add(v, hhh);
        twice_y = mul(twice_y, hhh);
    }
    let mut z = ONE;
    for i in (1..COUNT).rev() {
        z = mul(z, factors[i]);
        table[i - 1] = scale(table[i - 1], z);
    }
    (table, mul(y, z))
}

/// Bits per digit. Larger tables save additions but take more of the cache: here, 16 KiB.
const GENERATOR_WINDOW: u32 = 10;
const GENERATOR_MULTIPLES: usize = 1 << (GENERATOR_WINDOW - 2);
const POINT_WINDOW: u32 = 5;
const POINT_MULTIPLES: usize = 1 << (POINT_WINDOW - 2);

static GENERATOR_TABLE: LazyLock<Box<[Point; GENERATOR_MULTIPLES]>> = LazyLock::new(|| {
    let (table, z) = odd_multiples(GENERATOR);
    let z_inverse = inverse(z).expect("no point has a z of zero");
    Box::new(table.map(|point| scale(point, z_inverse)))
});

/// `k`, which is below `N`, as `a + b * lambda` modulo `N`, both at most 128 bits long. The flags tell which are
/// negative.
fn split(k: U256) -> [(u128, bool); 2] {
    let round = |g: U256| {
        let product: U512 = k.widening_mul(g);
        let [.., r5, r6, r7] = product.into_limbs();
        U256::from_limbs([r6, r7, 0, 0]) + U256::from(r5 >> 63)
    };
    let (c1, c2) = (round(G1), round(G2));
    let a = k.wrapping_sub(c1.wrapping_mul(A1)).wrapping_sub(c2.wrapping_mul(A2));
    let b = c1.wrapping_mul(MINUS_B1).wrapping_sub(c2.wrapping_mul(A1));
    [a, b].map(|x| if x.bit(255) { (x.wrapping_neg().to(), true) } else { (x.to(), false) })
}

/// Digits with the sum of `digit * 2^i` equal to `k`. They are odd and take `window` bits with their sign, or are zero,
/// and at least `window - 1` zeros follow each one that is not.
fn digits((mut k, is_negative): (u128, bool), window: u32) -> [i16; 129] {
    let sign = if is_negative { -1 } else { 1 };
    let mut digits = [0; 129];
    let (mut i, mut carry) = (0, 0);
    loop {
        // `(k + carry) * 2^i` is left. Go to its lowest bit that is set.
        let zeros = if carry == 0 { k.trailing_zeros() } else { k.trailing_ones() };
        i += zeros;
        if i >= 128 {
            break;
        }
        k >>= zeros;
        let low = (k as i16 & ((1 << window) - 1)) + carry;
        carry = low >> (window - 1);
        digits[i as usize] = sign * (low - (carry << window));
        k >>= window;
        i += window;
    }
    digits[128] = sign * carry;
    digits
}

/// `g` times the generator plus `p` times `point`, or `None` if that is infinity.
fn multiply(g: U256, p: U256, point: Point) -> Option<Point> {
    let [g0, g1] = split(g).map(|k| digits(k, GENERATOR_WINDOW));
    let [p0, p1] = split(p).map(|k| digits(k, POINT_WINDOW));
    let (table, z) = odd_multiples::<POINT_MULTIPLES>(point);
    let table_lambda = table.map(|[x, y]| [mul(x, BETA), y]);
    let times = |table: &[Point], digit: i16| {
        let [x, y] = table[usize::from(digit.unsigned_abs() / 2)];
        [x, if digit < 0 { neg(y) } else { y }]
    };

    // The points in `table` still lack their `z`. So does the sum, until the end.
    let mut sum = Sum { x: ZERO, y: ZERO, z: ZERO };
    for i in (0..129).rev() {
        sum.double();
        if g0[i] != 0 {
            sum.add_unscaled_point(times(&**GENERATOR_TABLE, g0[i]), z);
        }
        if g1[i] != 0 {
            let [x, y] = times(&**GENERATOR_TABLE, g1[i]);
            sum.add_unscaled_point([mul(x, BETA), y], z);
        }
        if p0[i] != 0 {
            sum.add_point(times(&*table, p0[i]));
        }
        if p1[i] != 0 {
            sum.add_point(times(&table_lambda, p1[i]));
        }
    }
    Some(scale([sum.x, sum.y], inverse(mul(sum.z, z))?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use revm::precompile::secp256k1::ec_recover_run;

    struct Random(u64);

    impl Random {
        fn below(&mut self, n: u64) -> u64 {
            // SplitMix64.
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let z = (self.0 ^ self.0 >> 30).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            let z = (z ^ z >> 27).wrapping_mul(0x94d0_49bb_1331_11eb);
            (z ^ z >> 31) % n
        }

        fn word(&mut self) -> U256 {
            U256::from_limbs([(); 4].map(|_| self.below(u64::MAX)))
        }

        /// Often close to zero, to the modulus or to a power of two.
        fn number(&mut self, modulus: U256) -> U256 {
            let small = U256::from(self.below(40));
            match self.below(5) {
                0 => small,
                1 => modulus - U256::ONE - small,
                2 => (U256::ONE << self.below(256)).add_mod(small, modulus),
                3 => self.word() >> 128,
                _ => self.word().reduce_mod(modulus),
            }
        }
    }

    fn assert_like_revm(hash: U256, r: U256, s: U256, y_is_odd: bool) -> Option<Address> {
        let mut input = [0; 128];
        input[63] = 27 + u8::from(y_is_odd);
        for (at, word) in [(0, hash), (64, r), (96, s)] {
            input[at..at + 32].copy_from_slice(&word.to_be_bytes::<32>());
        }
        let expected = ec_recover_run(&input, 3000).unwrap().bytes;
        let expected = expected.last_chunk().copied();
        let ours = recover(input[..32].try_into().unwrap(), input[64..].try_into().unwrap(), y_is_odd);
        assert_eq!(ours, expected, "hash {hash:#x}, r {r:#x}, s {s:#x}, odd {y_is_odd}");
        ours
    }

    /// A signature decides which points get added, so an attacker can make them equal, opposite or infinity. We do the
    /// same: `r` belongs to a multiple of the generator that we know, and hash and `s` follow from the factors we want.
    #[test]
    fn chosen_factors_recover_like_revm() {
        let mut random = Random(1);
        let (mut valid, mut infinite) = (0, 0);
        for _ in 0..if cfg!(debug_assertions) { 300 } else { 5_000 } {
            let k = random.number(N);
            let Some([x, y]) = multiply(k, U256::ZERO, GENERATOR) else { continue };
            let r = U256::from_limbs(x);
            let p = random.number(N);
            // In every fourth case, the result is infinity or close to it.
            let g = match random.below(4) {
                0 => (N - p.mul_mod(k, N)).add_mod(U256::from(random.below(3)), N),
                _ => random.number(N),
            };
            infinite += u32::from(g.add_mod(p.mul_mod(k, N), N).is_zero() && !p.is_zero());
            let hash = (N - g.mul_mod(r, N)).reduce_mod(N);
            valid += u32::from(assert_like_revm(hash, r, p.mul_mod(r, N), y[0] & 1 == 1).is_some());
        }
        assert!(valid > 100 && infinite > 10, "{valid} valid, {infinite} infinite");
    }

    #[test]
    fn invalid_and_extreme_inputs_recover_like_revm() {
        let mut random = Random(2);
        let one = U256::ONE;
        for r in [U256::ZERO, one, U256::from(5), N - one, N, N + one, P - one, P, U256::MAX] {
            for s in [U256::ZERO, one, N / U256::from(2), N - one, N, U256::MAX] {
                for hash in [U256::ZERO, one, N - one, N, N + one, U256::MAX, random.word()] {
                    assert_like_revm(hash, r, s, random.below(2) == 1);
                }
            }
        }
        // About half of all `x` have no point.
        for _ in 0..20 {
            assert_like_revm(random.word(), random.word(), random.word(), false);
        }
    }

    /// Results next to `P` practically never come up by chance, and there the last correction decides.
    #[test]
    fn elements_like_ruint() {
        let mut random = Random(3);
        for i in 0..if cfg!(debug_assertions) { 3_000 } else { 100_000 } {
            let a = random.number(P);
            let b = match a.inv_mod(P) {
                Some(inverse) if i % 2 == 0 => random.number(P).mul_mod(inverse, P),
                _ => random.number(P),
            };
            let [x, y] = [a, b].map(U256::into_limbs);
            assert_eq!(U256::from_limbs(mul(x, y)), a.mul_mod(b, P), "{a:#x} * {b:#x}");
            assert_eq!(U256::from_limbs(sqr(x)), a.mul_mod(a, P), "{a:#x}^2");
            assert_eq!(U256::from_limbs(add(x, y)), a.add_mod(b, P), "{a:#x} + {b:#x}");
            assert_eq!(U256::from_limbs(sub(x, y)), a.add_mod(P - b, P), "{a:#x} - {b:#x}");
            assert_eq!(add(half(x), half(x)), x, "{a:#x} / 2");
        }
    }
}
