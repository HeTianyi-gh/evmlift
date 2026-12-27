//! Keccak-f[1600], the permutation of Keccak-256, for one state with AVX-512.

use std::arch::x86_64::*;
use std::array::from_fn;

const ROUND_CONSTANTS: [u64; 24] = [
    0x0000_0000_0000_0001,
    0x0000_0000_0000_8082,
    0x8000_0000_0000_808a,
    0x8000_0000_8000_8000,
    0x0000_0000_0000_808b,
    0x0000_0000_8000_0001,
    0x8000_0000_8000_8081,
    0x8000_0000_0000_8009,
    0x0000_0000_0000_008a,
    0x0000_0000_0000_0088,
    0x0000_0000_8000_8009,
    0x0000_0000_8000_000a,
    0x0000_0000_8000_808b,
    0x8000_0000_0000_008b,
    0x8000_0000_0000_8089,
    0x8000_0000_0000_8003,
    0x8000_0000_0000_8002,
    0x8000_0000_0000_0080,
    0x0000_0000_0000_800a,
    0x8000_0000_8000_000a,
    0x8000_0000_8000_8081,
    0x8000_0000_0000_8080,
    0x0000_0000_8000_0001,
    0x8000_0000_8000_8008,
];

/// Finishes each row of the result before it starts the next one. The usual order, all of rho and pi before chi, takes
/// up to a fifth longer on Zen 5. That is why the `keccak` crate, which has it, only runs on CPUs without AVX-512VL.
#[target_feature(enable = "avx512f,avx512vl")]
pub fn permute(state: &mut [u64; 25]) {
    let mut a: [__m128i; 25] = from_fn(|i| _mm_cvtsi64_si128(state[i] as i64));
    for constant in ROUND_CONSTANTS {
        // Theta: what each column adds to its neighbours.
        let c: [_; 5] = from_fn(|x| {
            let three = _mm_ternarylogic_epi64::<XOR>(a[x], a[x + 5], a[x + 10]);
            _mm_ternarylogic_epi64::<XOR>(three, a[x + 15], a[x + 20])
        });
        let d: [_; 5] = from_fn(|x| _mm_xor_si128(c[(x + 4) % 5], _mm_rol_epi64::<1>(c[(x + 1) % 5])));
        // Rho and pi: which lanes the row is made of, and how far each one rotates. Then chi.
        macro_rules! row {
            ($($lane:literal << $by:literal),*) => {{
                let b = [$(_mm_rol_epi64::<$by>(_mm_xor_si128(a[$lane], d[$lane % 5]))),*];
                from_fn::<_, 5, _>(|x| _mm_ternarylogic_epi64::<CHI>(b[x], b[(x + 1) % 5], b[(x + 2) % 5]))
            }};
        }
        let rows = [
            row!(0 << 0, 6 << 44, 12 << 43, 18 << 21, 24 << 14),
            row!(3 << 28, 9 << 20, 10 << 3, 16 << 45, 22 << 61),
            row!(1 << 1, 7 << 6, 13 << 25, 19 << 8, 20 << 18),
            row!(4 << 27, 5 << 36, 11 << 10, 17 << 15, 23 << 56),
            row!(2 << 62, 8 << 55, 14 << 39, 15 << 41, 21 << 2),
        ];
        a = from_fn(|i| rows[i / 5][i % 5]);
        a[0] = _mm_xor_si128(a[0], _mm_cvtsi64_si128(constant as i64));
    }
    for (word, lane) in state.iter_mut().zip(a) {
        *word = _mm_cvtsi128_si64(lane) as u64;
    }
}

/// Truth table of `a ^ b ^ c`.
const XOR: i32 = 0x96;
/// Truth table of `a ^ (!b & c)`.
const CHI: i32 = 0xd2;
