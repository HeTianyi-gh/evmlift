//! How much native stack is left. Native code and the host run on the native stack of the caller.

/// Bytes left of the native stack in use. 0 if its bounds are unknown: on Linux and macOS, that is any native stack but
/// the thread's own, such as a fiber's.
///
/// On the main thread of a Linux process this is an estimate. Its native stack grows on demand, and that fails early if
/// the process has changed its limits (`RLIMIT_STACK`, `RLIMIT_AS`) or mapped memory close below. Other threads have
/// theirs reserved in full.
pub fn native_stack_left() -> usize {
    let here = 0u8;
    free_within(native_stack_bounds(), &raw const here as usize)
}

/// The native stack grows down, from `high` to `low`.
fn free_within(bounds: Option<(usize, usize)>, sp: usize) -> usize {
    bounds.filter(|&(low, high)| (low..high).contains(&sp)).map_or(0, |(low, _)| sp - low)
}

/// Lowest address of the native stack, and the end.
#[cfg(target_os = "linux")]
fn native_stack_bounds() -> Option<(usize, usize)> {
    use std::cell::Cell;
    // On the main thread, glibc reads the list of all memory mappings, which takes microseconds or more.
    thread_local!(static BOUNDS: Cell<Option<(usize, usize)>> = const { Cell::new(None) });
    BOUNDS.get().or_else(|| {
        let (mut low, mut size) = (std::ptr::null_mut(), 0);
        // SAFETY: `attr` is initialized if `pthread_getattr_np` succeeds, and destroyed once.
        let ok = unsafe {
            let mut attr = std::mem::zeroed();
            libc::pthread_getattr_np(libc::pthread_self(), &mut attr) == 0 && {
                let ok = libc::pthread_attr_getstack(&attr, &mut low, &mut size) == 0;
                libc::pthread_attr_destroy(&mut attr);
                ok
            }
        };
        BOUNDS.set(ok.then_some((low as usize, low as usize + size)));
        BOUNDS.get()
    })
}

#[cfg(target_os = "macos")]
fn native_stack_bounds() -> Option<(usize, usize)> {
    // SAFETY: plain queries about the current thread.
    let (high, size) = unsafe {
        let thread = libc::pthread_self();
        (libc::pthread_get_stackaddr_np(thread) as usize, libc::pthread_get_stacksize_np(thread))
    };
    Some((high.checked_sub(size)?, high))
}

/// Not to be cached: switching fibers changes the bounds. The lowest few pages are the system's guard and cannot be
/// used.
#[cfg(windows)]
fn native_stack_bounds() -> Option<(usize, usize)> {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentThreadStackLimits(low: *mut usize, high: *mut usize);
    }
    let (mut low, mut high) = (0, 0);
    // SAFETY: both pointers are valid.
    unsafe { GetCurrentThreadStackLimits(&mut low, &mut high) };
    Some((low, high))
}

#[cfg(test)]
mod tests {
    use super::*;

    const SIZE: usize = 1 << 20;

    fn on_a_new_thread(f: fn()) {
        std::thread::Builder::new().stack_size(SIZE).spawn(f).unwrap().join().unwrap();
    }

    #[test]
    fn a_new_thread_has_almost_all_of_its_native_stack_left() {
        on_a_new_thread(|| {
            let (low, high) = native_stack_bounds().unwrap();
            let free = native_stack_left();
            // The system may give more than was asked for.
            assert!(high - low >= SIZE);
            assert!(high - low - free < 64 << 10);
        });
    }

    /// Crashes if there is over 64 KiB less than reported.
    #[test]
    fn the_native_stack_left_can_be_used() {
        fn dig(before: usize) -> usize {
            let used = std::hint::black_box([1u8; 512]);
            let free = native_stack_left();
            assert!(before - free >= used.len());
            // Leaves enough for the system's guard and for reporting a failure.
            if free < 64 << 10 { 1 } else { std::hint::black_box(dig(free)) + used[0] as usize }
        }
        on_a_new_thread(|| assert!(dig(usize::MAX) > 100));
    }

    #[cfg(windows)]
    #[test]
    fn a_fiber_has_its_own_native_stack() {
        use std::{ffi::c_void, ptr::null_mut};
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn ConvertThreadToFiber(parameter: *mut c_void) -> *mut c_void;
            fn CreateFiberEx(
                commit: usize,
                reserve: usize,
                flags: u32,
                start: extern "system" fn(*mut c_void),
                parameter: *mut c_void,
            ) -> *mut c_void;
            fn SwitchToFiber(fiber: *mut c_void);
            fn DeleteFiber(fiber: *mut c_void);
        }
        struct Shared {
            thread: *mut c_void,
            free: usize,
        }
        extern "system" fn fiber(shared: *mut c_void) {
            unsafe {
                let shared = shared.cast::<Shared>();
                (*shared).free = native_stack_left();
                SwitchToFiber((*shared).thread);
            }
        }
        on_a_new_thread(|| unsafe {
            let before = native_stack_left();
            let mut shared = Shared { thread: ConvertThreadToFiber(null_mut()), free: 0 };
            let shared = &raw mut shared;
            let other = CreateFiberEx(0, 4 * SIZE, 0, fiber, shared.cast());
            SwitchToFiber(other);
            DeleteFiber(other);
            assert!((3 * SIZE..=4 * SIZE).contains(&(*shared).free));
            assert!(native_stack_left().abs_diff(before) < 64 << 10);
        });
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn the_guard_is_right_below_the_native_stack() {
        on_a_new_thread(|| {
            let (low, _) = native_stack_bounds().unwrap();
            // The kernel reports an address that it cannot read, instead of a fault.
            let can_read = |address: usize| unsafe {
                let mut pipe = [0; 2];
                assert_eq!(libc::pipe(pipe.as_mut_ptr()), 0);
                let written = libc::write(pipe[1], address as *const _, 1);
                pipe.iter().for_each(|&fd| assert_eq!(libc::close(fd), 0));
                written == 1
            };
            assert!(can_read(low) && !can_read(low - 1));
        });
    }

    #[test]
    fn another_native_stack_counts_as_full() {
        assert_eq!(free_within(Some((100, 200)), 100), 0);
        assert_eq!(free_within(Some((100, 200)), 199), 99);
        assert_eq!(free_within(Some((100, 200)), 99), 0);
        assert_eq!(free_within(Some((100, 200)), 200), 0);
        assert_eq!(free_within(None, 150), 0);
    }
}
