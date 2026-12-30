//! The EVM's environment, provided by the embedder.

use ruint::aliases::U256;

pub type Address = [u8; 20];

/// The block and the transaction, as the instructions named like the fields see them.
#[derive(Clone, Debug, Default)]
#[repr(C)] // for generated code, which reads it
pub struct Env {
    pub origin: Address,
    pub gas_price: U256,
    pub coinbase: Address,
    pub timestamp: U256,
    pub number: U256,
    pub prevrandao: U256,
    pub gas_limit: U256,
    pub chain_id: U256,
    pub base_fee: U256,
    pub blob_base_fee: U256,
}

/// Values of a storage slot around an SSTORE.
#[derive(Clone, Copy, Debug)]
pub struct Stored {
    /// At the start of the transaction.
    pub original: U256,
    /// Before this SSTORE.
    pub previous: U256,
    pub is_cold: bool,
}

/// What the cost of a call depends on.
#[derive(Clone, Copy, Debug)]
pub struct CallTarget {
    pub is_cold: bool,
    /// Zero nonce and balance, and no code (EIP-161).
    pub is_empty: bool,
    /// If the account delegates its code (EIP-7702), whose code runs instead.
    pub delegate: Option<Address>,
}

#[derive(Clone, Copy, Debug)]
pub struct Destroyed {
    /// The beneficiary was cold.
    pub is_cold: bool,
    /// The account had a balance to send.
    pub had_value: bool,
    /// The beneficiary was not empty (EIP-161).
    pub target_exists: bool,
}

/// A call of a contract.
#[derive(Clone, Copy, Debug)]
pub struct Frame<'a> {
    pub gas: u64,
    /// ADDRESS: whose storage and balance the contract uses.
    pub address: Address,
    pub caller: Address,
    pub value: U256,
    pub input: &'a [u8],
    /// The contract must not change any state.
    pub is_static: bool,
    pub env: &'a Env,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CallKind {
    Call,
    CallCode,
    DelegateCall,
    StaticCall,
}

#[derive(Clone, Copy, Debug)]
pub struct CallRequest<'a> {
    pub kind: CallKind,
    /// Includes the stipend.
    pub gas: u64,
    /// The account that is called. Its code runs, or if it has a delegate, the delegate's (EIP-7702).
    pub code_address: Address,
    /// ADDRESS in the called code: whose storage and balance it uses.
    pub address: Address,
    /// CALLER in the called code.
    pub caller: Address,
    /// CALLVALUE in the called code. Moves from `caller` to `address`, except for `DelegateCall`.
    pub value: U256,
    pub input: &'a [u8],
    /// The called code must not change any state.
    pub is_static: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct CreateRequest<'a> {
    pub gas: u64,
    pub caller: Address,
    pub value: U256,
    pub init_code: &'a [u8],
    /// `Some` for CREATE2.
    pub salt: Option<U256>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// STOP, RETURN or SELFDESTRUCT.
    Success,
    Revert,
    /// Exceptional halt because the gas ran out. Rarely, the EVM halts for another reason: evmlift charges for several
    /// instructions at once, so it can run out of gas where the EVM halts earlier, at one of them. The reverse is
    /// possible too. Either way, both halt.
    OutOfGas,
    /// Any other exceptional halt. In a result from the host, evmlift treats this and `OutOfGas` alike.
    Halt,
    /// The region for EVM memory is full. The whole execution is aborted, and its state changes must be discarded. A
    /// larger region may help.
    OutOfMemory,
    /// A limit that is not the EVM's, a failure of the host, or a bug. The whole execution is aborted, and its state
    /// changes must be discarded.
    InternalError,
}

/// How a call or creation ended. evmlift relies on what is said here, without checking it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CallResult {
    pub outcome: Outcome,
    /// Zero after a halt, and never more than the request's `gas`.
    pub gas_left: u64,
    /// Gas refund, including that of nested calls. Only counts if the outcome is success.
    pub refund: i64,
    /// Empty after a halt.
    pub output: Vec<u8>,
}

/// Storage, accounts and other contracts, as the running code sees them.
///
/// The host reports facts and performs effects. evmlift charges for them, in part only afterwards: if the gas does not
/// suffice, the running call halts. Of `call` and `create`, the host only charges for what the called code or the init
/// code does, and for storing the new contract's code.
///
/// Methods that report whether something was cold also warm it (EIP-2929). `address` is always the account whose
/// storage and balance the running code uses.
///
/// `skip_cold` means that the gas does not suffice for a cold access. If the slot or account is cold, the EVM halts
/// without reading it, so a host that has only the state the EVM reads may answer that it is cold; the rest of that
/// answer is ignored. If it is warm, the whole answer counts, as always. A host may ignore `skip_cold`: when it is
/// true, evmlift always halts after the answer that something was cold. That undoes all effects of the call, such as
/// the balance that `selfdestruct` moved.
///
/// A method returns `None` if the host failed, for example to read its database. Then the whole execution is aborted
/// with `InternalError`; the host keeps the reason. `call` and `create` report a failure with that outcome instead.
/// If they return `InternalError` or `OutOfMemory`, the calling code ends the same way.
///
/// Whoever starts a call or creation must undo its effects if it does not succeed, warming and logs included.
pub trait Host {
    /// What `call_target` found out and `call` can use, such as the code hash or a shared [`Program`](crate::Program).
    type Callee;

    /// Value, and whether the slot was cold.
    fn sload(&mut self, address: &Address, key: U256, skip_cold: bool) -> Option<(U256, bool)>;
    fn sstore(&mut self, address: &Address, key: U256, value: U256) -> Option<Stored>;
    fn tload(&mut self, address: &Address, key: U256) -> U256;
    fn tstore(&mut self, address: &Address, key: U256, value: U256);
    fn log(&mut self, address: &Address, topics: &[U256], data: &[u8]);

    /// Balance, and whether the account was cold.
    fn balance(&mut self, account: &Address, skip_cold: bool) -> Option<(U256, bool)>;
    /// Code size, and whether the account was cold. For an account that delegates its code (EIP-7702), this and the
    /// next two are about the delegation itself, not about the delegate's code.
    fn code_size(&mut self, account: &Address, skip_cold: bool) -> Option<(u64, bool)>;
    /// Code hash, or zero for an empty account (EIP-161), and whether the account was cold.
    fn code_hash(&mut self, account: &Address, skip_cold: bool) -> Option<(U256, bool)>;
    /// Copy code from `offset` on, with zeros after its end. Follows `code_size` for the same account. `offset` may be
    /// anything, and `to` may be empty.
    fn code_copy(&mut self, account: &Address, offset: u64, to: &mut [u8]) -> Option<()>;

    /// Zero unless `number` is one of the 256 blocks before this one.
    fn block_hash(&mut self, number: U256) -> Option<U256>;
    /// Zero if the transaction has no such blob.
    fn blob_hash(&mut self, index: U256) -> U256;

    /// Look up the account whose code a call is about to run. If it has a delegate, evmlift calls this again with the
    /// delegate's address, and ignores a delegate of the delegate. Unless the calling code ends first, `call` follows
    /// and gets the `Callee` of the last account looked up.
    fn call_target(&mut self, code_address: &Address, skip_cold: bool) -> Option<(CallTarget, Self::Callee)>;
    /// Run a call. If it cannot start, because calls are nested too deep or `caller` lacks the balance for a value that
    /// moves, the result is a `Revert` that returns all its gas and has no output.
    ///
    /// The host moves the value, and may run the code by any means: natively, or in an interpreter. A precompiled
    /// contract runs only if the request's `code_address` is its address. If it is only the delegate, the call runs
    /// empty code (EIP-7702).
    fn call(&mut self, request: &CallRequest, callee: Self::Callee) -> CallResult;
    /// Create a contract, and return its address exactly if that succeeded. A creation that cannot start ends like such
    /// a call, also if the caller's nonce is at its maximum (EIP-2681). But if the address is taken, it halts
    /// (EIP-684).
    ///
    /// Once it starts, the caller's nonce stays increased and the new address stays warm, whatever the outcome. The
    /// host also checks the code that the init code returns (EIP-170, EIP-3541).
    fn create(&mut self, request: &CreateRequest) -> (CallResult, Option<Address>);
    /// Move the balance to `target`. If the account was created in this transaction, also destroy it, with any balance
    /// that is left (EIP-6780).
    fn selfdestruct(&mut self, address: &Address, target: &Address, skip_cold: bool) -> Option<Destroyed>;
}
