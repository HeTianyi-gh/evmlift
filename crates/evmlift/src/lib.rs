//! Solidity -> solc -> deployed EVM bytecode + solc function metadata -> verified lift to per-function
//! SSA -> Cranelift machine code (JIT), with exact EVM gas accounting and the EVM host
//! reached through linkable helper symbols.
//!
//! See `DESIGN.md` at the repository root.

pub mod lift;
pub mod opcode;
