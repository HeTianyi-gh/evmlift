//! Deployed EVM bytecode -> its functions, found by analysis or reported by solc -> verified lift to per-function
//! SSA -> Cranelift machine code (JIT), with exact EVM gas accounting and the EVM host
//! reached through linkable helper symbols.
//!
//! See `DESIGN.md` at the repository root.

const _: () = assert!(usize::BITS == 64, "EVM memory offsets need 64 bits");
const _: () = assert!(cfg!(target_endian = "little"), "generated code swaps the bytes of big-endian data");

#[cfg(test)]
mod test_utils;
// Hidden modules are internals, public only for our own tests.
#[doc(hidden)]
pub mod analysis;
#[doc(hidden)]
pub mod clif;
mod code_pool;
#[doc(hidden)]
pub mod codegen;
pub mod ecrecover;
mod hash_cache;
#[doc(hidden)]
pub mod helpers;
pub mod host;
#[cfg(target_arch = "x86_64")]
mod keccak_avx512;
#[doc(hidden)]
pub mod lift;
#[doc(hidden)]
pub mod memory;
#[doc(hidden)]
pub mod native_stack;
#[doc(hidden)]
pub mod opcode;
mod program;
#[doc(hidden)]
pub mod solc;
mod unwind;
#[doc(hidden)]
pub mod validate;

pub use code_pool::CodePool;
pub use cranelift_codegen::settings::OptLevel;
pub use lift::{DeployValue, FunctionInfo, Issue, Issues};
pub use memory::EvmMemory;
pub use opcode::Spec;
pub use program::{Artifact, BindError, Error, Program, compile, template_key};
pub use validate::{validate, validate_deployed};
use std::path::PathBuf;

#[derive(Clone, Debug)]
pub struct Options {
    /// The compiler that `compile` runs: a path, or a name to look up in `PATH`.
    pub solc: PathBuf,
    pub spec: Spec,
    /// EVM stack slots tracked per contract, summed over the entries of all block copies, plus one for each copy. A
    /// contract that needs more is refused, which bounds the compiler's time and memory on hostile code.
    pub max_tracked_evm_stack_slots: usize,
    /// Instructions per contract, counted once for each copy of their block. A contract that has more is refused. The
    /// slots do not bound them, because a long block can be copied for many shapes that take few slots.
    pub max_lifted_instructions: usize,
    /// Values other than constants in the optimized CLIF of a contract, counted once for each block where they are
    /// alive. The time and memory of Cranelift's register allocator grow with this number, and hostile code can drive
    /// them to minutes and tens of gigabytes. A contract that has more fails with `Error::Codegen`.
    pub max_live_ranges: u64,
    pub opt_level: OptLevel,
    /// Whether Cranelift checks the CLIF it gets from us, and again after its own passes. That can only find bugs of
    /// evmlift or Cranelift, but without it they may end in a panic or in wrong code instead of `Error::Codegen`. It
    /// makes compiling a lot slower.
    pub verify_clif: bool,
    /// Bytes of native stack that are left whenever native code calls one of our helpers, and through it the host. The
    /// helpers need up to 40 KiB in a debug build, and 3 KiB when optimized. An execution without that much ends with
    /// `InternalError`.
    pub host_native_stack: usize,
    /// Where to put the code. Without a pool, each contract gets memory of its own, in normal pages. If the pool is
    /// full, or the contract larger than a huge page, compiling fails with `Error::Codegen`.
    pub code_pool: Option<CodePool>,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            solc: "solc".into(),
            spec: Spec::Osaka,
            max_tracked_evm_stack_slots: 65536,
            max_lifted_instructions: 65536,
            max_live_ranges: 2_000_000,
            opt_level: OptLevel::Speed,
            verify_clif: false,
            host_native_stack: 256 << 10,
            code_pool: None,
        }
    }
}
