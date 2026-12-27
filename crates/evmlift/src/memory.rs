//! EVM memory, in a region that the embedder provides.

use std::cell::Cell;
use std::marker::PhantomData;
use std::ops::Range;

/// The EVM memory of one execution: a contract call with all calls nested in it.
///
/// Each nested call's EVM memory starts where its caller's ends. The caller waits meanwhile, so it cannot need more. If
/// the region is full, the execution ends with `OutOfMemory`.
///
/// An execution that is suspended, for example by a host that switches fibers, still needs its region: another one must
/// not use it until the first has ended.
pub struct EvmMemory<'a> {
    /// From here to `end`, the region belongs to no running call. Generated code grows EVM memory without updating
    /// this, so `helpers::run` does it before the host can start a nested call.
    first_free_byte: Cell<*mut u8>,
    /// From `first_free_byte` to here, all bytes are zero. A call clears all it used once, when it ends, so that
    /// nothing has to be cleared each time it grows.
    zero_end: Cell<*mut u8>,
    end: *mut u8,
    region: PhantomData<&'a mut [u8]>,
}

/// Bytes in an EVM word. EVM memory grows in whole words and starts at a multiple of this in every call, so an access
/// that the contract aligned is also aligned for the CPU.
const WORD: usize = 32;

/// Generated code computes the gas for EVM memory with 64 bits. That is enough for at most this many bytes: the square
/// of the number of words, which is the largest number in it, is then at most 2^62.
const MAX_REGION: usize = 1 << 36;

// SAFETY: it has exclusive access to the region, like the `&mut [u8]` it was made from.
unsafe impl Send for EvmMemory<'_> {}

impl<'a> EvmMemory<'a> {
    /// The region's contents do not matter. If it does not start at a multiple of 32, the bytes up to there are not
    /// used, and neither is what lies beyond 64 GiB.
    pub fn new(region: &'a mut [u8]) -> EvmMemory<'a> {
        let skipped = region.as_ptr().align_offset(WORD).min(region.len());
        let region = &mut region[skipped..];
        let len = region.len().min(MAX_REGION) / WORD * WORD;
        let Range { start, end } = region[..len].as_mut_ptr_range();
        EvmMemory { first_free_byte: Cell::new(start), zero_end: Cell::new(start), end, region: PhantomData }
    }

    #[doc(hidden)]
    pub fn start_call(&self) -> CallMemory<'_> {
        let first_byte = self.first_free_byte.get();
        let zero_len = self.zero_end.get().addr() - first_byte.addr();
        CallMemory { first_byte, size: 0, zero_len, gas: 0, region: self }
    }
}

/// The EVM memory of one call, empty at first. Dropping it ends the call.
#[repr(C)] // for generated code
pub struct CallMemory<'m> {
    pub(crate) first_byte: *mut u8,
    pub(crate) size: usize,
    /// How far it can grow without clearing any bytes.
    pub(crate) zero_len: usize,
    /// What has been charged for `size`.
    pub(crate) gas: u64,
    region: &'m EvmMemory<'m>,
}

/// If more has to be cleared, then at least this much, so that it is rare.
const CLEARED_AT_ONCE: usize = 4096;

impl CallMemory<'_> {
    /// In bytes.
    pub fn size(&self) -> usize {
        self.size
    }

    /// # Safety
    /// No nested call runs, and generated code does not use the EVM memory meanwhile.
    pub unsafe fn bytes(&mut self) -> &mut [u8] {
        // SAFETY: within the region, and in use by this call only.
        unsafe { std::slice::from_raw_parts_mut(self.first_byte, self.size) }
    }

    fn end(&self) -> *mut u8 {
        self.first_byte.wrapping_add(self.size)
    }

    /// Lets nested calls start where this one ends now.
    #[inline]
    pub(crate) fn start_nested_calls_at_end(&self) {
        self.region.first_free_byte.set(self.end());
    }

    /// # Panics
    /// If a nested call still runs. This one could grow into its EVM memory.
    #[inline]
    pub(crate) fn check_nested_calls_ended(&self) {
        assert!(self.region.first_free_byte.get() == self.end(), "calls end innermost first");
    }

    /// Grow to `words` words, the new ones zero. `None` if the region is full. Not while a nested call runs.
    #[inline]
    pub fn grow(&mut self, words: usize) -> Option<()> {
        self.check_nested_calls_ended();
        let size = words.checked_mul(WORD)?;
        assert!(size >= self.size, "EVM memory never shrinks");
        if size > self.zero_len {
            self.clear_more(size)?;
        }
        self.size = size;
        self.start_nested_calls_at_end();
        Some(())
    }

    /// Raises `zero_len` to at least `len`. `None` if the region is too small.
    #[cold]
    fn clear_more(&mut self, len: usize) -> Option<()> {
        let most = self.region.end.addr() - self.first_byte.addr();
        if len > most {
            return None;
        }
        let zero_end = self.region.zero_end.get();
        self.zero_len = zero_end.addr() - self.first_byte.addr();
        // Not if a nested call has cleared enough meanwhile.
        if len > self.zero_len {
            let new = len.max(self.zero_len + CLEARED_AT_ONCE).min(most) - self.zero_len;
            // SAFETY: these bytes are within the region, and no call uses them yet.
            unsafe { zero_end.write_bytes(0, new) };
            self.region.zero_end.set(zero_end.wrapping_add(new));
            self.zero_len += new;
        }
        Some(())
    }
}

impl Drop for CallMemory<'_> {
    fn drop(&mut self) {
        // SAFETY: within the region, and no call uses these bytes any more.
        unsafe { self.first_byte.write_bytes(0, self.size) };
        self.region.first_free_byte.set(self.first_byte);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[repr(align(32))]
    struct Region<const N: usize>([u8; N]);

    fn bytes<'c>(call: &'c mut CallMemory) -> &'c mut [u8] {
        unsafe { call.bytes() }
    }

    #[test]
    fn new_bytes_are_zero_and_old_ones_stay() {
        let mut region = Region([0xff; 128]);
        let memory = EvmMemory::new(&mut region.0);
        // The second round finds what the first one wrote.
        for _ in 0..2 {
            let mut call = memory.start_call();
            call.grow(1).unwrap();
            assert_eq!(bytes(&mut call), [0; 32]);
            bytes(&mut call).fill(1);
            call.grow(3).unwrap();
            assert_eq!(bytes(&mut call)[..32], [1; 32]);
            assert_eq!(bytes(&mut call)[32..], [0; 64]);
            bytes(&mut call).fill(2);
        }
    }

    #[test]
    fn nested_calls_do_not_touch_their_callers() {
        let mut region = Region([0xff; 160]);
        let memory = EvmMemory::new(&mut region.0);
        let mut caller = memory.start_call();
        caller.grow(2).unwrap();
        bytes(&mut caller).fill(1);
        for _ in 0..2 {
            let mut callee = memory.start_call();
            assert_eq!(callee.first_byte, caller.first_byte.wrapping_add(64));
            callee.grow(3).unwrap();
            assert_eq!(bytes(&mut callee), [0; 96]);
            bytes(&mut callee).fill(2);
        }
        assert_eq!(bytes(&mut caller), [1; 64]);
        caller.grow(3).unwrap();
        assert_eq!(bytes(&mut caller)[..64], [1; 64]);
        assert_eq!(bytes(&mut caller)[64..], [0; 32]);
    }

    #[test]
    fn what_a_callee_clears_is_zero_for_its_caller() {
        const WORDS: usize = 3 * CLEARED_AT_ONCE / WORD;
        let mut region = Region([0xff; WORDS * WORD]);
        let memory = EvmMemory::new(&mut region.0);
        let mut caller = memory.start_call();
        caller.grow(1).unwrap();
        bytes(&mut caller).fill(1);
        // The callee clears more of the region than its caller knows of.
        let mut callee = memory.start_call();
        callee.grow(WORDS - 1).unwrap();
        assert!(bytes(&mut callee).iter().all(|b| *b == 0));
        bytes(&mut callee).fill(2);
        drop(callee);
        for words in [2, CLEARED_AT_ONCE / WORD, CLEARED_AT_ONCE / WORD + 1, WORDS] {
            caller.grow(words).unwrap();
            assert_eq!(bytes(&mut caller)[..WORD], [1; WORD]);
            assert!(bytes(&mut caller)[WORD..].iter().all(|b| *b == 0), "{words}");
        }
        assert!(caller.grow(WORDS + 1).is_none());
    }

    #[test]
    #[should_panic(expected = "calls end innermost first")]
    fn callers_cannot_grow_during_a_nested_call() {
        let mut region = Region([0; 128]);
        let memory = EvmMemory::new(&mut region.0);
        let mut caller = memory.start_call();
        let mut callee = memory.start_call();
        callee.grow(1).unwrap();
        let _ = caller.grow(1);
    }

    #[test]
    fn a_full_region_refuses_and_stays_usable() {
        // Room for three words, and 31 bytes that are not enough for a fourth.
        let mut region = Region([0xff; 160]);
        let memory = EvmMemory::new(&mut region.0[..127]);
        let mut caller = memory.start_call();
        caller.grow(1).unwrap();
        bytes(&mut caller).fill(1);
        let mut callee = memory.start_call();
        for too_much in [3, 4, usize::MAX / WORD, usize::MAX / WORD + 1, usize::MAX] {
            assert!(callee.grow(too_much).is_none());
        }
        callee.grow(2).unwrap();
        assert!(callee.grow(3).is_none());
        let mut empty = memory.start_call();
        assert!(empty.grow(0).is_some() && empty.grow(1).is_none());
        drop((empty, callee));
        assert_eq!(bytes(&mut caller), [1; 32]);
        drop(caller);
        drop(memory);
        assert_eq!(region.0[96..], [0xff; 64]);
    }

    #[test]
    fn every_call_is_aligned_in_any_region() {
        let mut region = Region([0xff; 128]);
        for (from, words) in [(0, 4), (1, 3), (16, 3), (31, 3), (32, 3), (33, 2), (97, 0), (128, 0)] {
            let memory = EvmMemory::new(&mut region.0[from..]);
            let calls: Vec<_> = std::iter::from_fn(|| {
                let mut call = memory.start_call();
                call.grow(1).map(|()| call)
            })
            .take(10)
            .collect();
            assert_eq!(calls.len(), words, "{from}");
            assert!(calls.iter().all(|c| c.first_byte as usize % 32 == 0), "{from}");
        }
        // Ends before the first aligned address.
        assert!(EvmMemory::new(&mut region.0[1..2]).start_call().grow(1).is_none());
    }
}
