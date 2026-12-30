//! Keccak-256 that remembers its latest results. Contracts hash the same few words over and over, mostly to find the
//! elements of mappings.

use crate::helpers::keccak;
use ruint::aliases::U256;
use std::cell::RefCell;
use std::hash::{BuildHasher, RandomState};

const ENTRIES: usize = 1024;

/// The longest input that is remembered, in Keccak's words of 8 bytes: five EVM words.
const MOST_LANES: usize = 20;

struct Cache {
    /// Random, and never leaves the cache: whoever knows it can make two inputs with the same tag.
    key: [u64; MOST_LANES],
    entries: Vec<Entry>,
}

#[derive(Clone, Copy)]
struct Entry {
    /// Stands for the input, which would make entries several times as large. Zero in an entry that is not in use: that
    /// an input has this tag is as unlikely as that two have the same.
    tag: u128,
    hash: U256,
}

thread_local! {
    /// Made at the first use, as most threads of a process may never run a contract. It does not matter who else uses
    /// it: the tag tells inputs apart, so a hash is right for everyone.
    static CACHE: RefCell<Option<Cache>> = const { RefCell::new(None) };
}

#[inline(always)] // Has a single caller, whose time is mostly spent here.
pub fn cached_keccak(bytes: &[u8]) -> U256 {
    // One, two and five EVM words are 94% of the hashes in the transaction corpus.
    match bytes.len() {
        32 => cached::<4>(bytes),
        64 => cached::<8>(bytes),
        160 => cached::<MOST_LANES>(bytes),
        _ => U256::from_be_bytes(keccak(bytes)),
    }
}

/// For `8 * N` bytes.
#[inline(always)]
fn cached<const N: usize>(bytes: &[u8]) -> U256 {
    // One by one, as generated code has just written them: a CPU cannot forward several stores to one wider load.
    let lanes = bytes.as_chunks().0;
    let input: [u64; N] = std::array::from_fn(|i| u64::from_le_bytes(lanes[i]));
    let find = |cache: &RefCell<Option<Cache>>| {
        let mut cache = cache.borrow_mut();
        let cache = cache.get_or_insert_with(new_cache);
        let tag = tag(&input, &cache.key);
        let entry = &mut cache.entries[index(&input)];
        if entry.tag != tag {
            *entry = Entry { tag, hash: U256::from_be_bytes(keccak(bytes)) };
        }
        entry.hash
    };
    // There is no cache any more if the thread runs a contract while it exits.
    CACHE.try_with(find).unwrap_or_else(|_| U256::from_be_bytes(keccak(bytes)))
}

#[cold]
fn new_cache() -> Cache {
    // The standard library's source of randomness. What it hashes with the random state does not matter.
    let state = RandomState::new();
    let unused = Entry { tag: 0, hash: U256::ZERO };
    Cache { key: std::array::from_fn(|i| state.hash_one(i)), entries: vec![unused; ENTRIES] }
}

/// NH, the hash that UMAC is built on (RFC 4418), with words of 64 bits. Contracts choose the inputs, so a hash without
/// a key would not do: they could look for two inputs with the same one. With a random key that they do not know, any
/// two inputs have the same tag with a probability of at most 2^-63, also if their lengths differ.
#[inline(always)]
fn tag(input: &[u64], key: &[u64; MOST_LANES]) -> u128 {
    let pairs = input.as_chunks().0.iter().zip(key.as_chunks().0);
    pairs.fold(0, |sum: u128, ([a, b], [k, l])| {
        sum.wrapping_add(u128::from(a.wrapping_add(*k)) * u128::from(b.wrapping_add(*l)))
    })
}

/// Always the same for the same input, and says nothing about the key. A contract can choose inputs that share an
/// entry, but gains nothing: they are hashed as if there were no cache.
#[inline(always)] // Each caller knows the length at compile time.
fn index(input: &[u64]) -> usize {
    /// Any odd numbers with about as many ones as zeros.
    const K: [u64; 4] = [0xa076_1d64_78bd_642f, 0xe703_7ed1_a0b4_28db, 0x8ebc_6af0_9c88_c6e3, 0x5899_65cc_7537_4cc3];
    let mixed = input.as_chunks().0.iter().enumerate().fold(0u64, |mixed, (i, [a, b])| {
        let product = u128::from(a ^ K[i % 4]) * u128::from(b ^ K[(i + 1) % 4]);
        mixed.rotate_left(23) ^ product as u64 ^ (product >> 64) as u64
    });
    ((u128::from(mixed) * ENTRIES as u128) >> 64) as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    fn keccak(bytes: &[u8]) -> U256 {
        U256::from_be_bytes(super::keccak(bytes))
    }

    #[test]
    fn hashes_like_keccak() {
        // More inputs than entries, so that some find an entry with another input or length. The second round also
        // finds some that are left from the first.
        for _ in 0..2 {
            for i in 0..2 * ENTRIES {
                for len in [0, 31, 32, 33, 63, 64, 65, 96, 159, 160, 161] {
                    let mut input = vec![0; len];
                    if let Some(last) = input.last_chunk_mut() {
                        *last = (i as u64).to_be_bytes();
                    }
                    assert_eq!(cached_keccak(&input), keccak(&input), "{i} {len}");
                    assert_eq!(cached_keccak(&input), keccak(&input), "{i} {len}, again");
                }
            }
        }
    }

    #[test]
    fn every_bit_counts() {
        let key = new_cache().key;
        for len in [32, 64, 160] {
            for i in 0..8 * len {
                let (zeros, mut other) = (vec![0; len], vec![0; len]);
                other[i / 8] = 1 << (i % 8);
                let lanes = |input: &[u8]| -> Vec<u64> {
                    input.as_chunks().0.iter().map(|lane| u64::from_le_bytes(*lane)).collect()
                };
                assert_ne!(tag(&lanes(&zeros), &key), tag(&lanes(&other), &key), "{len} {i}");
                let hash = cached_keccak(&zeros);
                // As if both belonged to the same entry.
                CACHE.with_borrow_mut(|cache| {
                    let entries = &mut cache.as_mut().unwrap().entries;
                    entries[index(&lanes(&other))] = entries[index(&lanes(&zeros))];
                });
                assert_eq!((hash, cached_keccak(&other)), (keccak(&zeros), keccak(&other)), "{len} {i}");
            }
        }
    }

    #[test]
    fn keys_are_random() {
        let (a, b) = (new_cache().key, new_cache().key);
        let mut words = [a, b].concat();
        words.sort();
        words.dedup();
        assert_eq!(words.len(), 2 * MOST_LANES);
    }

    #[test]
    fn while_a_thread_exits() {
        struct RunsLast;
        impl Drop for RunsLast {
            fn drop(&mut self) {
                assert_eq!(cached_keccak(&[7; 64]), keccak(&[7; 64]));
            }
        }
        thread_local!(static LAST: RunsLast = const { RunsLast });
        let thread = std::thread::spawn(|| {
            // Destroyed in the reverse order.
            LAST.with(|_| ());
            cached_keccak(&[7; 64]);
        });
        thread.join().unwrap();
    }
}
