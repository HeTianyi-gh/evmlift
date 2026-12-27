//! EVM opcode table: EVM stack effect, static gas, and the flags the lifter and gas segmentation need.
//!
//! "Static gas" is the part of an instruction's cost that does not depend on operands or state; it is
//! charged up front per gas segment. Operand/state-dependent parts (memory expansion, copy words, warm/cold
//! access, SSTORE pricing, call costs) are charged at the instruction itself.

/// Execution fork. Gas exactness is defined for these forks (EIP-8037 is out of scope).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Spec {
    Cancun,
    Prague,
    Osaka,
}

/// `PUSH` is PUSH1 to PUSH32, `DUP` is DUP1 to DUP16, and `SWAP` is SWAP1 to SWAP16.
#[rustfmt::skip]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Instruction {
    STOP, ADD, MUL, SUB, DIV, SDIV, MOD, SMOD, ADDMOD, MULMOD, EXP, SIGNEXTEND, LT, GT, SLT, SGT, EQ, ISZERO, AND, OR,
    XOR, NOT, BYTE, SHL, SHR, SAR, CLZ, KECCAK256, ADDRESS, BALANCE, ORIGIN, CALLER, CALLVALUE, CALLDATALOAD,
    CALLDATASIZE, CALLDATACOPY, CODESIZE, CODECOPY, GASPRICE, EXTCODESIZE, EXTCODECOPY, RETURNDATASIZE,
    RETURNDATACOPY, EXTCODEHASH, BLOCKHASH, COINBASE, TIMESTAMP, NUMBER, PREVRANDAO, GASLIMIT, CHAINID, SELFBALANCE,
    BASEFEE, BLOBHASH, BLOBBASEFEE, POP, MLOAD, MSTORE, MSTORE8, SLOAD, SSTORE, JUMP, JUMPI, PC, MSIZE, GAS, JUMPDEST,
    TLOAD, TSTORE, MCOPY, PUSH0, PUSH, DUP, SWAP, LOG0, LOG1, LOG2, LOG3, LOG4, CREATE, CALL, CALLCODE, RETURN,
    DELEGATECALL, CREATE2, STATICCALL, REVERT, INVALID, SELFDESTRUCT,
}

impl Instruction {
    /// How many bytes of EVM memory it accesses at the offset on top of the EVM stack, if it always is this many.
    pub fn evm_memory_access(self) -> Option<u64> {
        match self {
            Instruction::MLOAD | Instruction::MSTORE => Some(32),
            Instruction::MSTORE8 => Some(1),
            _ => None,
        }
    }

    /// Which operands are the offset and the length of a range in EVM memory, counted from the top of the EVM stack.
    pub fn evm_memory_ranges(self) -> &'static [[usize; 2]] {
        use Instruction::*;
        match self {
            KECCAK256 | RETURN | REVERT | LOG0 | LOG1 | LOG2 | LOG3 | LOG4 => &[[0, 1]],
            CALLDATACOPY | CODECOPY | RETURNDATACOPY => &[[0, 2]],
            MCOPY => &[[0, 2], [1, 2]],
            EXTCODECOPY => &[[1, 3]],
            CREATE | CREATE2 => &[[1, 2]],
            CALL | CALLCODE => &[[3, 4], [5, 6]],
            DELEGATECALL | STATICCALL => &[[2, 3], [4, 5]],
            _ => &[],
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct OpInfo {
    pub instruction: Instruction,
    pub inputs: u8,
    pub outputs: u8,
    pub static_gas: u32,
    /// Ends the contract call (STOP, RETURN, REVERT, INVALID, SELFDESTRUCT).
    pub terminates: bool,
    /// The instruction observes the remaining gas: a gas segment must end right after it.
    pub observes_gas: bool,
}

const fn op(instruction: Instruction, inputs: u8, outputs: u8, static_gas: u32) -> Option<OpInfo> {
    Some(OpInfo { instruction, inputs, outputs, static_gas, terminates: false, observes_gas: false })
}
const fn term(instruction: Instruction, inputs: u8) -> Option<OpInfo> {
    Some(OpInfo { instruction, inputs, outputs: 0, static_gas: 0, terminates: true, observes_gas: false })
}
const fn obs(instruction: Instruction, inputs: u8, outputs: u8, static_gas: u32) -> Option<OpInfo> {
    Some(OpInfo { instruction, inputs, outputs, static_gas, terminates: false, observes_gas: true })
}

pub const STOP: u8 = 0x00;
pub const JUMP: u8 = 0x56;
pub const JUMPI: u8 = 0x57;
pub const JUMPDEST: u8 = 0x5b;
pub const PUSH0: u8 = 0x5f;
pub const PUSH1: u8 = 0x60;
pub const PUSH32: u8 = 0x7f;
pub const DUP1: u8 = 0x80;
pub const DUP16: u8 = 0x8f;
pub const SWAP1: u8 = 0x90;
pub const SWAP16: u8 = 0x9f;
pub const POP: u8 = 0x50;

static TABLE: [Option<OpInfo>; 256] = build();

const fn build() -> [Option<OpInfo>; 256] {
    use Instruction::*;
    let mut t: [Option<OpInfo>; 256] = [None; 256];
    t[0x00] = term(STOP, 0);
    t[0x01] = op(ADD, 2, 1, 3);
    t[0x02] = op(MUL, 2, 1, 5);
    t[0x03] = op(SUB, 2, 1, 3);
    t[0x04] = op(DIV, 2, 1, 5);
    t[0x05] = op(SDIV, 2, 1, 5);
    t[0x06] = op(MOD, 2, 1, 5);
    t[0x07] = op(SMOD, 2, 1, 5);
    t[0x08] = op(ADDMOD, 3, 1, 8);
    t[0x09] = op(MULMOD, 3, 1, 8);
    t[0x0a] = op(EXP, 2, 1, 10);
    t[0x0b] = op(SIGNEXTEND, 2, 1, 5);
    t[0x10] = op(LT, 2, 1, 3);
    t[0x11] = op(GT, 2, 1, 3);
    t[0x12] = op(SLT, 2, 1, 3);
    t[0x13] = op(SGT, 2, 1, 3);
    t[0x14] = op(EQ, 2, 1, 3);
    t[0x15] = op(ISZERO, 1, 1, 3);
    t[0x16] = op(AND, 2, 1, 3);
    t[0x17] = op(OR, 2, 1, 3);
    t[0x18] = op(XOR, 2, 1, 3);
    t[0x19] = op(NOT, 1, 1, 3);
    t[0x1a] = op(BYTE, 2, 1, 3);
    t[0x1b] = op(SHL, 2, 1, 3);
    t[0x1c] = op(SHR, 2, 1, 3);
    t[0x1d] = op(SAR, 2, 1, 3);
    t[0x1e] = op(CLZ, 1, 1, 5); // Osaka (EIP-7939); rejected for earlier specs
    t[0x20] = op(KECCAK256, 2, 1, 30);
    t[0x30] = op(ADDRESS, 0, 1, 2);
    t[0x31] = op(BALANCE, 1, 1, 0);
    t[0x32] = op(ORIGIN, 0, 1, 2);
    t[0x33] = op(CALLER, 0, 1, 2);
    t[0x34] = op(CALLVALUE, 0, 1, 2);
    t[0x35] = op(CALLDATALOAD, 1, 1, 3);
    t[0x36] = op(CALLDATASIZE, 0, 1, 2);
    t[0x37] = op(CALLDATACOPY, 3, 0, 3);
    t[0x38] = op(CODESIZE, 0, 1, 2);
    t[0x39] = op(CODECOPY, 3, 0, 3);
    t[0x3a] = op(GASPRICE, 0, 1, 2);
    t[0x3b] = op(EXTCODESIZE, 1, 1, 0);
    t[0x3c] = op(EXTCODECOPY, 4, 0, 0);
    t[0x3d] = op(RETURNDATASIZE, 0, 1, 2);
    t[0x3e] = op(RETURNDATACOPY, 3, 0, 3);
    t[0x3f] = op(EXTCODEHASH, 1, 1, 0);
    t[0x40] = op(BLOCKHASH, 1, 1, 20);
    t[0x41] = op(COINBASE, 0, 1, 2);
    t[0x42] = op(TIMESTAMP, 0, 1, 2);
    t[0x43] = op(NUMBER, 0, 1, 2);
    t[0x44] = op(PREVRANDAO, 0, 1, 2);
    t[0x45] = op(GASLIMIT, 0, 1, 2);
    t[0x46] = op(CHAINID, 0, 1, 2);
    t[0x47] = op(SELFBALANCE, 0, 1, 5);
    t[0x48] = op(BASEFEE, 0, 1, 2);
    t[0x49] = op(BLOBHASH, 1, 1, 3);
    t[0x4a] = op(BLOBBASEFEE, 0, 1, 2);
    t[0x50] = op(POP, 1, 0, 2);
    t[0x51] = op(MLOAD, 1, 1, 3);
    t[0x52] = op(MSTORE, 2, 0, 3);
    t[0x53] = op(MSTORE8, 2, 0, 3);
    t[0x54] = op(SLOAD, 1, 1, 0);
    t[0x55] = obs(SSTORE, 2, 0, 0); // EIP-2200 sentry reads gasleft
    t[0x56] = op(JUMP, 1, 0, 8);
    t[0x57] = op(JUMPI, 2, 0, 10);
    t[0x58] = op(PC, 0, 1, 2);
    t[0x59] = op(MSIZE, 0, 1, 2);
    t[0x5a] = obs(GAS, 0, 1, 2);
    t[0x5b] = op(JUMPDEST, 0, 0, 1);
    t[0x5c] = op(TLOAD, 1, 1, 100);
    t[0x5d] = op(TSTORE, 2, 0, 100);
    t[0x5e] = op(MCOPY, 3, 0, 3);
    t[0x5f] = op(PUSH0, 0, 1, 2);
    let mut i = 0x60;
    while i <= 0x7f {
        t[i] = op(PUSH, 0, 1, 3);
        i += 1;
    }
    let mut i = 0x80;
    while i <= 0x8f {
        let n = (i - 0x7f) as u8;
        t[i] = op(DUP, n, n + 1, 3);
        i += 1;
    }
    let mut i = 0x90;
    while i <= 0x9f {
        let n = (i - 0x8f) as u8;
        t[i] = op(SWAP, n + 1, n + 1, 3);
        i += 1;
    }
    t[0xa0] = op(LOG0, 2, 0, 375);
    t[0xa1] = op(LOG1, 3, 0, 750);
    t[0xa2] = op(LOG2, 4, 0, 1125);
    t[0xa3] = op(LOG3, 5, 0, 1500);
    t[0xa4] = op(LOG4, 6, 0, 1875);
    t[0xf0] = obs(CREATE, 3, 1, 32000);
    t[0xf1] = obs(CALL, 7, 1, 0);
    t[0xf2] = obs(CALLCODE, 7, 1, 0);
    t[0xf3] = term(RETURN, 2);
    t[0xf4] = obs(DELEGATECALL, 6, 1, 0);
    t[0xf5] = obs(CREATE2, 4, 1, 32000);
    t[0xfa] = obs(STATICCALL, 6, 1, 0);
    t[0xfd] = term(REVERT, 2);
    t[0xfe] = term(INVALID, 0);
    t[0xff] = Some(OpInfo {
        instruction: SELFDESTRUCT,
        inputs: 1,
        outputs: 0,
        static_gas: 5000,
        terminates: true,
        observes_gas: false,
    });
    t
}

/// Opcode info for `op` under `spec`; `None` means the byte is not a valid instruction (it halts).
pub fn info(op: u8, spec: Spec) -> Option<&'static OpInfo> {
    if op == 0x1e && spec < Spec::Osaka {
        return None;
    }
    TABLE[op as usize].as_ref()
}

pub fn push_len(op: u8) -> usize {
    if (PUSH1..=PUSH32).contains(&op) { (op - PUSH1 + 1) as usize } else { 0 }
}
