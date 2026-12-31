//! Huge pages for generated code. A transaction runs a little code of many contracts, and with normal pages a part of
//! its time goes into address translation.

use cranelift_jit::{BranchProtection, JITMemoryKind, JITMemoryProvider, SystemMemoryProvider};
use cranelift_module::{ModuleError, ModuleResult};
use std::collections::{BTreeMap, BTreeSet};
use std::io::{Error, Result};
use std::sync::{Arc, Mutex, OnceLock};
use wasmtime_internal_jit_icache_coherence::{clear_cache, pipeline_flush_mt};

const PAGE: usize = 2 << 20;
/// Contracts do not share cache lines, because one is written while others run.
const LINE: usize = 64;

/// Memory for the code of many contracts, in huge pages of 2 MiB. See `Options::code_pool`.
///
/// A clone is the same pool. A contract lies within one page, or if none has space for it, in normal pages outside the
/// pool. When a contract is dropped, others can use its space. The system gets the memory back with the last clone and
/// the last contract.
///
/// While a contract is added to a page, that page is writable and executable, since others may run there.
#[derive(Clone, Debug)]
pub struct CodePool(Arc<Pool>);

#[derive(Debug)]
struct Pool {
    start: usize,
    len: usize,
    state: Mutex<State>,
}

/// Addresses are relative to the start of the pool.
#[derive(Debug, Default)]
struct State {
    /// Unused ranges, by start: their lengths. None crosses pages, and none touches another in its page.
    unused: BTreeMap<usize, usize>,
    /// The same as length and start.
    by_len: BTreeSet<(usize, usize)>,
    /// How many contracts are being added to each page. It is writable if there are any.
    adding: Vec<usize>,
}

impl State {
    /// The smallest range that is large enough.
    fn take(&mut self, len: usize) -> Option<usize> {
        let &(found, start) = self.by_len.range((len, 0)..).next()?;
        self.remove(start);
        self.insert(start + len, found - len);
        Some(start)
    }

    fn give_back(&mut self, mut start: usize, mut len: usize) {
        if let Some((&before, &n)) = self.unused.range(..start).next_back()
            && before + n == start
            && !start.is_multiple_of(PAGE)
        {
            self.remove(before);
            (start, len) = (before, n + len);
        }
        if self.unused.contains_key(&(start + len)) && !(start + len).is_multiple_of(PAGE) {
            len += self.remove(start + len);
        }
        self.insert(start, len);
    }

    fn insert(&mut self, start: usize, len: usize) {
        if len > 0 {
            self.unused.insert(start, len);
            self.by_len.insert((len, start));
        }
    }

    fn remove(&mut self, start: usize) -> usize {
        let len = self.unused.remove(&start).unwrap();
        self.by_len.remove(&(len, start));
        len
    }
}

impl CodePool {
    /// `size` is in bytes, and rounded up to whole pages.
    ///
    /// # Errors
    /// If the system does not have that many unused huge pages of 2 MiB, or is not Linux. On Linux, an administrator
    /// sets how many there are, for example in `/proc/sys/vm/nr_hugepages`.
    pub fn new(size: usize) -> Result<CodePool> {
        CodePool::with_pages(size, system::HUGE_PAGES)
    }

    fn with_pages(size: usize, flags: i32) -> Result<CodePool> {
        let len = size.next_multiple_of(PAGE);
        let failed = |e: Error| Error::new(e.kind(), format!("no {len} bytes of huge pages for code: {e}"));
        let start = system::map(len, flags).map_err(failed)?;
        let mut state = State { adding: vec![0; len / PAGE], ..State::default() };
        (0..len).step_by(PAGE).for_each(|page| state.insert(page, PAGE));
        Ok(CodePool(Arc::new(Pool { start, len, state: Mutex::new(state) })))
    }

    /// `size` has to be set before the first allocation, to at least the bytes that the contract allocates.
    pub(crate) fn memory(&self, size: Arc<OnceLock<usize>>) -> PoolMemory {
        PoolMemory { pool: self.0.clone(), size, code: None, is_final: false, other: SystemMemoryProvider::new() }
    }
}

impl Pool {
    /// Space for a contract, writable until `finish`. `None` if there is not enough in any page.
    fn add(&self, len: usize) -> Result<Option<usize>> {
        let mut state = self.state.lock().unwrap();
        let Some(start) = state.take(len) else { return Ok(None) };
        let page = start / PAGE;
        if state.adding[page] == 0
            && let Err(e) = system::set_writable(self.start + page * PAGE, true)
        {
            state.give_back(start, len);
            return Err(e);
        }
        state.adding[page] += 1;
        Ok(Some(start))
    }

    fn finish(&self, start: usize) -> Result<()> {
        let mut state = self.state.lock().unwrap();
        let page = start / PAGE;
        state.adding[page] -= 1;
        if state.adding[page] == 0 { system::set_writable(self.start + page * PAGE, false) } else { Ok(()) }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        // SAFETY: every contract with code in the pool holds a reference to it.
        unsafe { system::unmap(self.start, self.len) };
    }
}

/// The memory of one contract.
pub(crate) struct PoolMemory {
    pool: Arc<Pool>,
    size: Arc<OnceLock<usize>>,
    /// Set by the first allocation of code. `Some(None)` if all code goes into `other`, because the pool has no space.
    code: Option<Option<Code>>,
    is_final: bool,
    other: SystemMemoryProvider,
}

struct Code {
    start: usize,
    len: usize,
    used: usize,
}

impl JITMemoryProvider for PoolMemory {
    fn allocate(&mut self, size: usize, align: u64, kind: JITMemoryKind) -> Result<*mut u8> {
        if !matches!(kind, JITMemoryKind::Executable) {
            return self.other.allocate(size, align, kind);
        }
        if self.code.is_none() {
            let len = self.size.get().unwrap().next_multiple_of(LINE);
            self.code = Some(self.pool.add(len)?.map(|start| Code { start, len, used: 0 }));
        }
        let Some(code) = self.code.as_mut().unwrap() else { return self.other.allocate(size, align, kind) };
        let at = code.used.next_multiple_of(align as usize);
        assert!(align as usize <= LINE && at + size <= code.len);
        code.used = at + size;
        Ok((self.pool.start + code.start + at) as *mut u8)
    }

    fn finalize(&mut self, branch_protection: BranchProtection) -> ModuleResult<()> {
        let failed = |err| ModuleError::Allocation { err };
        if let Some(Some(code)) = self.code.as_ref().filter(|_| !self.is_final) {
            // SAFETY: the range is mapped. Other code may have run there before.
            unsafe { clear_cache((self.pool.start + code.start) as *const _, code.len) }
                .map_err(|e| failed(Error::other(e)))?;
            self.is_final = true;
            self.pool.finish(code.start).map_err(failed)?;
            pipeline_flush_mt().map_err(|e| failed(Error::other(e)))?;
        }
        self.other.finalize(branch_protection)
    }

    unsafe fn free_memory(&mut self) {
        if let Some(Some(code)) = self.code.take() {
            if !self.is_final {
                // Compiling failed. If this fails too, the page stays writable.
                _ = self.pool.finish(code.start);
            }
            self.pool.state.lock().unwrap().give_back(code.start, code.len);
        }
        // SAFETY: the caller promises that nothing uses it.
        unsafe { self.other.free_memory() }
    }
}

#[cfg(target_os = "linux")]
mod system {
    use super::*;
    use std::ptr::null_mut;

    pub const HUGE_PAGES: i32 = libc::MAP_HUGETLB | libc::MAP_HUGE_2MB;

    /// Fails unless the system can set aside all of the memory now.
    pub fn map(len: usize, flags: i32) -> Result<usize> {
        let (access, flags) = (libc::PROT_READ | libc::PROT_EXEC, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | flags);
        // SAFETY: a new mapping, at an address that the system chooses.
        match unsafe { libc::mmap(null_mut(), len, access, flags, -1, 0) } {
            libc::MAP_FAILED => Err(Error::last_os_error()),
            address => Ok(address as usize),
        }
    }

    /// # Safety
    /// Nothing uses the memory, which `map` returned.
    pub unsafe fn unmap(start: usize, len: usize) {
        // SAFETY: as above.
        unsafe { libc::munmap(start as *mut _, len) };
    }

    /// `page` stays readable and executable, also in between.
    pub fn set_writable(page: usize, writable: bool) -> Result<()> {
        let write = if writable { libc::PROT_WRITE } else { 0 };
        // SAFETY: the page belongs to a pool, and nobody writes there unless he made it writable himself.
        match unsafe { libc::mprotect(page as *mut _, PAGE, libc::PROT_READ | libc::PROT_EXEC | write) } {
            0 => Ok(()),
            _ => Err(Error::last_os_error()),
        }
    }
}

#[cfg(not(target_os = "linux"))]
mod system {
    use super::*;

    pub const HUGE_PAGES: i32 = 0;

    pub fn map(_: usize, _: i32) -> Result<usize> {
        Err(Error::new(std::io::ErrorKind::Unsupported, "only supported on Linux"))
    }

    pub unsafe fn unmap(_: usize, _: usize) {}

    pub fn set_writable(_: usize, _: bool) -> Result<()> {
        unreachable!("there is no pool")
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    use crate::helpers::tests::{ADDRESS, Mock, mock};
    use crate::host::{Env, Frame, Outcome};
    use crate::test_utils::{self, asm, function};
    use crate::{Artifact, EvmMemory, Options, Program};
    use ruint::aliases::U256;

    /// Normal pages, because a machine that runs tests may have no huge ones.
    fn pool(pages: usize) -> CodePool {
        CodePool::with_pages(pages * PAGE, 0).unwrap()
    }

    /// Returns `n + 1`, which another function computes, after an SLOAD and `padding` more.
    fn compile(pool: &CodePool, n: usize, padding: usize) -> std::result::Result<Program<Mock>, crate::Error> {
        let src = format!(
            "{} @back 0x{n:x} @f JUMP back: PUSH0 MSTORE 0x20 PUSH0 RETURN f: 0x1 ADD SWAP1 JUMP",
            "PUSH0 SLOAD POP ".repeat(1 + padding)
        );
        let (code, labels) = asm(&src);
        let options = Options { code_pool: Some(pool.clone()), ..test_utils::options() };
        Ok(Artifact::from_bytecode(&code, &[function(&labels, "f", 1, 1)], &[], &options)?.bind(&code).unwrap())
    }

    fn call(program: &Program<Mock>, host: &mut Mock) -> (Outcome, U256) {
        let (address, env, input) = (ADDRESS, &Env::default(), &b""[..]);
        let frame =
            Frame { gas: 10_000_000, address, caller: address, value: U256::ZERO, input, is_static: false, env };
        let result = program.call(host, &EvmMemory::new(&mut [0xff; 4096]), &frame);
        (result.outcome, U256::from_be_slice(&result.output))
    }

    fn returns(program: &Program<Mock>, n: usize) {
        assert_eq!(call(program, &mut mock()), (Outcome::Success, U256::from(n + 1)));
    }

    /// Nothing is lost, and everything is merged.
    fn check_empty(pool: &CodePool, pages: usize) {
        let state = pool.0.state.lock().unwrap();
        assert!(state.unused.iter().map(|(&start, &len)| (start, len)).eq((0..pages).map(|page| (page * PAGE, PAGE))));
        assert!(state.by_len.iter().copied().eq((0..pages).map(|page| (PAGE, page * PAGE))));
        assert_eq!(state.adding, vec![0; pages]);
    }

    fn is_in(pool: &CodePool, n: usize, padding: usize) -> (Program<Mock>, bool) {
        let unused = || pool.0.state.lock().unwrap().unused.values().sum::<usize>();
        let before = unused();
        let program = compile(pool, n, padding).unwrap();
        (program, unused() < before)
    }

    #[test]
    fn dropped_contracts_make_space() {
        let pool = pool(1);
        let mut programs = Vec::new();
        let outside = loop {
            match is_in(&pool, programs.len(), 200) {
                (program, true) => programs.push(Some(program)),
                (program, false) => break program,
            }
        };
        returns(&outside, programs.len());
        assert!(programs.len() > 20, "{}", programs.len());
        // One gap is large enough for the same code, and two neighbouring gaps for more.
        let mut replace = |n: usize, padding| {
            programs[n] = None;
            let (program, is_in_pool) = is_in(&pool, n, padding);
            programs[n] = Some(program);
            is_in_pool
        };
        assert!(replace(3, 200));
        assert!(!replace(5, 300));
        programs[4] = None;
        let (program, is_in_pool) = is_in(&pool, 4, 300);
        assert!(is_in_pool);
        programs[4] = Some(program);
        for (n, program) in programs.iter().enumerate().filter_map(|(n, p)| Some((n, p.as_ref()?))) {
            returns(program, n);
        }
        programs.clear();
        check_empty(&pool, 1);
    }

    #[test]
    fn contracts_run_while_others_come_and_go() {
        let pool = &pool(2);
        std::thread::scope(|s| {
            for thread in 0..4 {
                s.spawn(move || {
                    let mut programs = std::collections::VecDeque::new();
                    for n in (0..60).map(|i| 1000 * thread + i) {
                        programs.push_back((n, compile(pool, n, n % 7 * 10).unwrap()));
                        programs.iter().for_each(|(n, program)| returns(program, *n));
                        if programs.len() > 5 {
                            programs.pop_front();
                        }
                    }
                });
            }
        });
        check_empty(pool, 2);
    }

    #[test]
    fn a_page_is_only_writable_while_code_is_added() {
        let pool = pool(2);
        let access = |page: usize| {
            let maps = std::fs::read_to_string("/proc/self/maps").unwrap();
            let address = pool.0.start + page * PAGE;
            let holds = |line: &&str| {
                let (start, end) = line.split(' ').next().unwrap().split_once('-').unwrap();
                (usize::from_str_radix(start, 16).unwrap()..usize::from_str_radix(end, 16).unwrap()).contains(&address)
            };
            maps.lines().find(holds).unwrap().split(' ').nth(1).unwrap().to_owned()
        };
        let _program = compile(&pool, 1, 0).unwrap();
        assert_eq!((access(0), access(1)), ("r-xp".into(), "r-xp".into()));
        let [first, second] = [(); 2].map(|_| pool.0.add(LINE).unwrap().unwrap());
        assert_eq!((access(0), access(1)), ("rwxp".into(), "r-xp".into()));
        pool.0.finish(first).unwrap();
        assert_eq!(access(0), "rwxp");
        pool.0.finish(second).unwrap();
        assert_eq!(access(0), "r-xp");
    }

    #[test]
    fn no_page_has_space_for_a_contract_larger_than_a_page() {
        let pool = pool(2);
        assert_eq!(pool.0.add(PAGE + LINE).unwrap(), None);
        check_empty(&pool, 2);
    }

    #[test]
    fn a_panic_of_the_host_passes_through_code_in_the_pool() {
        let program = compile(&pool(1), 1, 0).unwrap();
        let mut panicking = Mock { fails_at: Some(0), panics: true, ..mock() };
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| call(&program, &mut panicking)));
        assert!(result.is_err());
        // The pool lives as long as its contracts.
        returns(&program, 1);
    }
}
