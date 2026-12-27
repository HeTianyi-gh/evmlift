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
    /// From here to `end`, the region belongs to no running call.
    first_free_byte: Cell<*mut u8>,
    end: *mut u8,
    region: PhantomData<&'a mut [u8]>,
}

/// Bytes in an EVM word. EVM memory grows in whole words and starts at a multiple of this in every call, so an access
/// that the contract aligned is also aligned for the CPU.
const WORD: usize = 32;

// SAFETY: it has exclusive access to the region, like the `&mut [u8]` it was made from.
unsafe impl Send for EvmMemory<'_> {}

impl<'a> EvmMemory<'a> {
    /// The region's contents do not matter. If it does not start at a multiple of 32, the bytes up to there are not
    /// used.
    pub fn new(region: &'a mut [u8]) -> EvmMemory<'a> {
        let skipped = region.as_ptr().align_offset(WORD).min(region.len());
        let Range { start, end } = region[skipped..].as_mut_ptr_range();
        EvmMemory { first_free_byte: Cell::new(start), end, region: PhantomData }
    }

    #[doc(hidden)]
    pub fn start_call(&self) -> CallMemory<'_> {
        CallMemory { first_byte: self.first_free_byte.get(), size: 0, region: self }
    }
}

/// The EVM memory of one call, empty at first. Dropping it ends the call.
#[repr(C)] // for generated code, which reads `first_byte` and `size`
pub struct CallMemory<'m> {
    pub(crate) first_byte: *mut u8,
    pub(crate) size: usize,
    region: &'m EvmMemory<'m>,
}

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

    /// Grow to `words` words, the new ones zero. `None` if the region is full. Not while a nested call runs.
    #[inline]
    pub fn grow(&mut self, words: usize) -> Option<()> {
        let first_new_byte = self.region.first_free_byte.get();
        assert!(first_new_byte == self.first_byte.wrapping_add(self.size), "calls end innermost first");
        let size = words.checked_mul(WORD)?;
        let new = size.checked_sub(self.size).expect("EVM memory never shrinks");
        if new > self.region.end.addr() - first_new_byte.addr() {
            return None;
        }
        // SAFETY: these bytes are within the region, and no call uses them yet.
        unsafe {
            match new {
                WORD => first_new_byte.write_bytes(0, WORD),
                _ => clear(first_new_byte, new),
            }
        }
        self.size = size;
        self.region.first_free_byte.set(first_new_byte.wrapping_add(new));
        Some(())
    }
}

/// EVM memory mostly grows by one word, which takes two stores. Not inlined, because the compiler would then merge that
/// case with this one, and call `memset` for both.
///
/// # Safety
/// As for `write_bytes`.
#[inline(never)]
unsafe fn clear(start: *mut u8, len: usize) {
    // SAFETY: the caller's.
    unsafe { start.write_bytes(0, len) }
}

impl Drop for CallMemory<'_> {
    fn drop(&mut self) {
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
