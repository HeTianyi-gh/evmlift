//! EVM memory, in a region that the embedder provides.

use std::cell::Cell;
use std::marker::PhantomData;

/// The EVM memory of one execution: a contract call with all calls nested in it.
///
/// Each nested call's EVM memory starts where its caller's ends. The caller waits meanwhile, so it cannot need more. If
/// the region is full, the execution ends with `OutOfMemory`.
///
/// An execution that is suspended, for example by a host that switches fibers, still needs its region: another one must
/// not use it until the first has ended.
pub struct EvmMemory<'a> {
    base: *mut u8,
    len: usize,
    /// Bytes that belong to running calls.
    used: Cell<usize>,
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
        let region = &mut region[skipped..];
        EvmMemory { base: region.as_mut_ptr(), len: region.len(), used: Cell::new(0), region: PhantomData }
    }

    #[doc(hidden)]
    pub fn start_call(&self) -> CallMemory<'_> {
        CallMemory { memory: self, start: self.used.get() }
    }
}

/// The EVM memory of one call, empty at first. Dropping it ends the call.
pub struct CallMemory<'m> {
    memory: &'m EvmMemory<'m>,
    start: usize,
}

impl CallMemory<'_> {
    /// Where byte 0 is. Does not change.
    pub fn base(&self) -> *mut u8 {
        // `start` is at most the region's length.
        self.memory.base.wrapping_add(self.start)
    }

    /// In bytes. Not while a nested call runs.
    pub fn size(&self) -> usize {
        self.memory.used.get().checked_sub(self.start).expect("calls end innermost first")
    }

    /// # Safety
    /// No nested call runs, and generated code does not use the EVM memory meanwhile.
    pub unsafe fn bytes(&mut self) -> &mut [u8] {
        // SAFETY: within the region, and in use by this call only.
        unsafe { std::slice::from_raw_parts_mut(self.base(), self.size()) }
    }

    /// Grow to `words` words, the new ones zero. `None` if the region is full. Not while a nested call runs.
    pub fn grow(&self, words: usize) -> Option<()> {
        let (used, end) = (self.memory.used.get(), self.start.checked_add(words.checked_mul(WORD)?)?);
        if end > self.memory.len {
            return None;
        }
        let new = end.checked_sub(used).expect("EVM memory never shrinks");
        // SAFETY: `used + new` is within the region, and no call uses these bytes yet.
        unsafe { self.memory.base.add(used).write_bytes(0, new) };
        self.memory.used.set(end);
        Some(())
    }
}

impl Drop for CallMemory<'_> {
    fn drop(&mut self) {
        self.memory.used.set(self.start);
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
            assert_eq!(callee.base(), caller.base().wrapping_add(64));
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
    fn a_full_region_refuses_and_stays_usable() {
        // Room for three words, and 31 bytes that are not enough for a fourth.
        let mut region = Region([0xff; 160]);
        let memory = EvmMemory::new(&mut region.0[..127]);
        let mut caller = memory.start_call();
        caller.grow(1).unwrap();
        bytes(&mut caller).fill(1);
        let callee = memory.start_call();
        for too_much in [3, 4, usize::MAX / WORD, usize::MAX / WORD + 1, usize::MAX] {
            assert!(callee.grow(too_much).is_none());
        }
        callee.grow(2).unwrap();
        let empty = memory.start_call();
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
                let call = memory.start_call();
                call.grow(1).map(|()| call)
            })
            .take(10)
            .collect();
            assert_eq!(calls.len(), words, "{from}");
            assert!(calls.iter().all(|c| c.base() as usize % 32 == 0), "{from}");
        }
        // Ends before the first aligned address.
        assert!(EvmMemory::new(&mut region.0[1..2]).start_call().grow(1).is_none());
    }
}
