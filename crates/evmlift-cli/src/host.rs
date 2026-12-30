//! A single contract and its state, in memory. Every other account is empty, and no account has a balance.

use evmlift::host::*;
use evmlift::{EvmMemory, Program};
use ruint::aliases::U256;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;
use tiny_keccak::{Hasher, Keccak};

const MOST_NESTED_CALLS: usize = 1024;

pub struct Log {
    pub topics: Vec<U256>,
    pub data: Vec<u8>,
}

/// What a failed call undoes.
#[derive(Clone, Default)]
struct State {
    storage: HashMap<U256, U256>,
    transient_storage: HashMap<U256, U256>,
    logs: Vec<Rc<Log>>,
    warm_slots: HashSet<U256>,
    warm_accounts: HashSet<Address>,
}

pub struct MemoryHost {
    address: Address,
    caller: Address,
    code: Vec<u8>,
    program: Rc<Program<MemoryHost>>,
    memory: Rc<EvmMemory<'static>>,
    env: Env,
    state: State,
    /// At the start of the transaction.
    original_storage: HashMap<U256, U256>,
    running_calls: usize,
}

impl MemoryHost {
    /// `address` is the contract's.
    pub fn new(address: Address, caller: Address, code: &[u8], program: Program<MemoryHost>) -> MemoryHost {
        MemoryHost {
            address,
            caller,
            code: code.to_vec(),
            program: Rc::new(program),
            memory: Rc::new(EvmMemory::new(vec![0; 1 << 24].leak())),
            env: Env { origin: caller, chain_id: U256::ONE, ..Env::default() },
            state: State::default(),
            original_storage: HashMap::new(),
            running_calls: 0,
        }
    }

    /// Call the contract in a new transaction, and return its logs too.
    pub fn transact(&mut self, input: &[u8], gas: u64) -> (CallResult, Vec<Rc<Log>>) {
        self.original_storage = self.state.storage.clone();
        self.state = State {
            storage: std::mem::take(&mut self.state.storage),
            warm_accounts: [self.caller, self.address, self.env.coinbase].into(),
            ..State::default()
        };
        let request = CallRequest {
            kind: CallKind::Call,
            gas,
            code_address: self.address,
            address: self.address,
            caller: self.caller,
            value: U256::ZERO,
            input,
            is_static: false,
        };
        let result = self.call(&request, ());
        (result, std::mem::take(&mut self.state.logs))
    }

    /// Returns whether the account was cold.
    fn warm_up(&mut self, account: &Address) -> bool {
        !is_precompile(account) && self.state.warm_accounts.insert(*account)
    }

    /// Slots that are not zero, in order.
    pub fn storage(&self) -> Vec<(U256, U256)> {
        let mut slots: Vec<_> = self.state.storage.iter().map(|(&key, &value)| (key, value)).collect();
        slots.retain(|(_, value)| !value.is_zero());
        slots.sort();
        slots
    }
}

/// Of the fork that `Options` selects by default.
fn is_precompile(account: &Address) -> bool {
    matches!(u64::try_from(U256::from_be_slice(account)), Ok(1..=0x11 | 0x100))
}

fn ended(outcome: Outcome, gas_left: u64) -> CallResult {
    CallResult { outcome, gas_left, refund: 0, output: Vec::new() }
}

/// Only one contract exists, so whatever runs has its address.
impl Host for MemoryHost {
    type Callee = ();

    fn sload(&mut self, _: &Address, key: U256, _: bool) -> Option<(U256, bool)> {
        let value = self.state.storage.get(&key).copied().unwrap_or_default();
        Some((value, self.state.warm_slots.insert(key)))
    }

    fn sstore(&mut self, address: &Address, key: U256, value: U256) -> Option<Stored> {
        let (previous, is_cold) = self.sload(address, key, false)?;
        self.state.storage.insert(key, value);
        let original = self.original_storage.get(&key).copied().unwrap_or_default();
        Some(Stored { original, previous, is_cold })
    }

    fn tload(&mut self, _: &Address, key: U256) -> U256 {
        self.state.transient_storage.get(&key).copied().unwrap_or_default()
    }

    fn tstore(&mut self, _: &Address, key: U256, value: U256) {
        self.state.transient_storage.insert(key, value);
    }

    fn log(&mut self, _: &Address, topics: &[U256], data: &[u8]) {
        self.state.logs.push(Rc::new(Log { topics: topics.to_vec(), data: data.to_vec() }));
    }

    fn balance(&mut self, account: &Address, _: bool) -> Option<(U256, bool)> {
        Some((U256::ZERO, self.warm_up(account)))
    }

    fn code_size(&mut self, account: &Address, _: bool) -> Option<(u64, bool)> {
        let size = if *account == self.address { self.code.len() } else { 0 };
        Some((size as u64, self.warm_up(account)))
    }

    fn code_hash(&mut self, account: &Address, _: bool) -> Option<(U256, bool)> {
        let hash = if *account == self.address { keccak256(&self.code) } else { [0; 32] };
        Some((U256::from_be_bytes(hash), self.warm_up(account)))
    }

    fn code_copy(&mut self, account: &Address, offset: u64, to: &mut [u8]) -> Option<()> {
        let code = if *account == self.address { &self.code[..] } else { &[] };
        let from = code.get(offset as usize..).unwrap_or_default();
        let len = from.len().min(to.len());
        to[..len].copy_from_slice(&from[..len]);
        to[len..].fill(0);
        Some(())
    }

    fn block_hash(&mut self, _: U256) -> Option<U256> {
        Some(U256::ZERO)
    }

    fn blob_hash(&mut self, _: U256) -> U256 {
        U256::ZERO
    }

    fn call_target(&mut self, code_address: &Address, _: bool) -> Option<(CallTarget, ())> {
        let is_cold = self.warm_up(code_address);
        Some((CallTarget { is_cold, is_empty: *code_address != self.address, delegate: None }, ()))
    }

    fn call(&mut self, request: &CallRequest, _: ()) -> CallResult {
        let CallRequest { kind, gas, code_address, address, caller, value, input, is_static } = *request;
        let sends_value = kind != CallKind::DelegateCall && !value.is_zero();
        if sends_value || self.running_calls > MOST_NESTED_CALLS {
            return ended(Outcome::Revert, gas);
        }
        if code_address != self.address {
            if is_precompile(&code_address) {
                eprintln!("the contract calls a precompiled contract, which this host does not have");
                return ended(Outcome::InternalError, 0);
            }
            return ended(Outcome::Success, gas);
        }
        let before = self.state.clone();
        let (program, memory, env) = (self.program.clone(), self.memory.clone(), self.env.clone());
        self.running_calls += 1;
        let result = program.call(self, &memory, &Frame { gas, address, caller, value, input, is_static, env: &env });
        self.running_calls -= 1;
        if result.outcome != Outcome::Success {
            self.state = before;
        }
        result
    }

    fn create(&mut self, _: &CreateRequest) -> (CallResult, Option<Address>) {
        eprintln!("the contract creates another, which takes an interpreter for the creation code");
        (ended(Outcome::InternalError, 0), None)
    }

    /// Does nothing: the contract has no balance to send, and is older than the transaction (EIP-6780).
    fn selfdestruct(&mut self, _: &Address, target: &Address, _: bool) -> Option<Destroyed> {
        let is_cold = self.warm_up(target);
        Some(Destroyed { is_cold, had_value: false, target_exists: *target == self.address })
    }
}

pub fn keccak256(bytes: &[u8]) -> [u8; 32] {
    let (mut keccak, mut hash) = (Keccak::v256(), [0; 32]);
    keccak.update(bytes);
    keccak.finalize(&mut hash);
    hash
}
