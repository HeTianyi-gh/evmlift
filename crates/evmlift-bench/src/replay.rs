//! Executes a transaction and compares the result with the chain's.

use std::collections::BTreeMap;
use std::fmt::Debug;

use alloy_consensus::transaction::SignerRecoverable;
use alloy_consensus::{EthereumTxEnvelope, Transaction as _, TxEip4844};
use alloy_eips::eip2718::{Decodable2718, Typed2718};
use revm::bytecode::Bytecode;
use revm::context::either::Either;
use revm::context::result::ExecResultAndState;
use revm::context::{BlockEnv, CfgEnv, Context, TxEnv};
use revm::context_interface::block::BlobExcessGasAndPrice;
use revm::database_interface::{DBErrorMarker, Database};
use revm::primitives::eip4844::GAS_PER_BLOB;
use revm::primitives::hardfork::SpecId;
use revm::primitives::{Address, B256, Bytes, U256, keccak256};
use revm::state::{AccountInfo, EvmState};
use revm::{ExecuteEvm, MainBuilder, MainContext};

use crate::transaction::{Account, Block, Change, Log, Transaction};

/// Describes the first difference from the chain, if there is one.
pub fn replay(transaction: &Transaction) -> Result<(), String> {
    let update_fraction = blob_fee_update_fraction(transaction.block.timestamp)?;
    let block = block_env(&transaction.block, update_fraction);
    let tx = tx_env(&transaction.raw_tx)?;
    let blob_gas = U256::from(tx.blob_hashes.len() as u64 * GAS_PER_BLOB);
    let blob_price = block.blob_excess_gas_and_price.unwrap();

    let mut cfg = CfgEnv::new_with_spec(SpecId::OSAKA);
    // EIP-7594 limits transactions to 6 blobs, whatever a block may hold.
    cfg.max_blobs_per_tx = Some(6);
    cfg.blob_base_fee_update_fraction = Some(update_fraction);
    let context = Context::mainnet().with_db(Prestate(transaction)).with_cfg(cfg).with_block(block);
    let ExecResultAndState { result, state } = context.build_mainnet().transact(tx).map_err(|e| e.to_string())?;

    let expected = &transaction.expected;
    if result.is_success() != expected.success {
        return Err(format!("success: chain {}, got {result:?}", expected.success));
    }
    same("gas used", &expected.gas_used, &result.tx_gas_used())?;
    same("blob fee", &expected.blob_fee, &(blob_gas * U256::from(blob_price.blob_gasprice)))?;
    let logs = result.logs().iter();
    let logs = logs.map(|l| Log { address: l.address, topics: l.topics().to_vec(), data: l.data.data.clone() });
    same("logs", &expected.logs, &logs.collect())?;
    let changes = changes(&transaction.pre, &state);
    for address in expected.changes.keys().chain(changes.keys()) {
        same(&format!("change of {address}"), &expected.changes.get(address), &changes.get(address))?;
    }
    Ok(())
}

fn same<T: PartialEq + Debug>(what: &str, chain: &T, got: &T) -> Result<(), String> {
    if chain == got { Ok(()) } else { Err(format!("{what}:\n  chain {chain:?}\n  got   {got:?}")) }
}

fn changes(pre: &BTreeMap<Address, Account>, state: &EvmState) -> BTreeMap<Address, Change> {
    let absent = Account::default();
    let mut changes = BTreeMap::new();
    for (address, after) in state {
        let before = pre.get(address).unwrap_or(&absent);
        // An empty account does not exist (EIP-161).
        if after.is_selfdestructed() || after.is_empty() {
            if !(before.balance.is_zero() && before.nonce == 0 && before.code.is_empty()) {
                changes.insert(*address, Change::Destroyed);
            }
            continue;
        }
        let info = &after.info;
        let slots = after.storage.iter().map(|(slot, value)| (*slot, value.present_value));
        let storage: BTreeMap<_, _> =
            slots.filter(|(slot, value)| before.storage.get(slot).copied().unwrap_or_default() != *value).collect();
        let balance = (info.balance != before.balance).then_some(info.balance);
        let nonce = (info.nonce != before.nonce).then_some(info.nonce);
        let code_hash = (info.code_hash != keccak256(&before.code)).then_some(info.code_hash);
        if balance.is_some() || nonce.is_some() || code_hash.is_some() || !storage.is_empty() {
            changes.insert(*address, Change::Updated { balance, nonce, code_hash, storage });
        }
    }
    changes
}

fn block_env(block: &Block, update_fraction: u64) -> BlockEnv {
    BlockEnv {
        number: U256::from(block.number),
        beneficiary: block.coinbase,
        timestamp: U256::from(block.timestamp),
        gas_limit: block.gas_limit,
        basefee: block.base_fee,
        prevrandao: Some(block.prevrandao),
        blob_excess_gas_and_price: Some(BlobExcessGasAndPrice::new(block.excess_blob_gas, update_fraction)),
        ..Default::default()
    }
}

/// Osaka's own value, then those of the two forks that changed nothing but blob parameters (EIP-7892). Their times and
/// values are in the mainnet configuration of the execution clients.
fn blob_fee_update_fraction(timestamp: u64) -> Result<u64, String> {
    match timestamp {
        1_764_798_551..1_765_290_071 => Ok(5_007_716),
        1_765_290_071..1_767_747_671 => Ok(8_346_193),
        1_767_747_671.. => Ok(11_684_671),
        _ => Err(format!("block time {timestamp} is before Osaka, the only supported fork")),
    }
}

fn tx_env(raw: &Bytes) -> Result<TxEnv, String> {
    let tx = EthereumTxEnvelope::<TxEip4844>::decode_2718_exact(raw).map_err(|e| format!("invalid encoding: {e}"))?;
    let authorizations = tx.authorization_list().unwrap_or_default().iter();
    Ok(TxEnv {
        tx_type: tx.ty(),
        caller: tx.recover_signer().map_err(|e| format!("invalid signature: {e}"))?,
        gas_limit: tx.gas_limit(),
        gas_price: tx.max_fee_per_gas(),
        kind: tx.kind(),
        value: tx.value(),
        data: tx.input().clone(),
        nonce: tx.nonce(),
        chain_id: tx.chain_id(),
        access_list: tx.access_list().cloned().unwrap_or_default(),
        gas_priority_fee: tx.max_priority_fee_per_gas(),
        blob_hashes: tx.blob_versioned_hashes().unwrap_or_default().to_vec(),
        max_fee_per_blob_gas: tx.max_fee_per_blob_gas().unwrap_or_default(),
        authorization_list: authorizations.map(|a| Either::Right(a.clone().into_recovered())).collect(),
    })
}

/// Reading what was not captured is an error: a zero could go unnoticed.
struct Prestate<'a>(&'a Transaction);

#[derive(Debug)]
struct NotCaptured(String);

impl std::fmt::Display for NotCaptured {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} was not captured", self.0)
    }
}

impl std::error::Error for NotCaptured {}
impl DBErrorMarker for NotCaptured {}

impl Database for Prestate<'_> {
    type Error = NotCaptured;

    fn basic(&mut self, address: Address) -> Result<Option<AccountInfo>, NotCaptured> {
        let account = self.0.pre.get(&address).ok_or_else(|| NotCaptured(format!("account {address}")))?;
        let code = Bytecode::new_raw(account.code.clone());
        let info = AccountInfo::new(account.balance, account.nonce, keccak256(&account.code), code);
        Ok((!info.is_empty()).then_some(info))
    }

    fn code_by_hash(&mut self, hash: B256) -> Result<Bytecode, NotCaptured> {
        Err(NotCaptured(format!("code {hash}")))
    }

    fn storage(&mut self, address: Address, slot: U256) -> Result<U256, NotCaptured> {
        let value = self.0.pre.get(&address).and_then(|account| account.storage.get(&slot));
        value.copied().ok_or_else(|| NotCaptured(format!("slot {slot:#x} of {address}")))
    }

    fn block_hash(&mut self, number: u64) -> Result<B256, NotCaptured> {
        self.0.block_hashes.get(&number).copied().ok_or_else(|| NotCaptured(format!("hash of block {number}")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const USDT: Address = revm::primitives::address!("dac17f958d2ee523a2206206994597c13d831ec7");

    /// Transfers all USDT of the sender.
    fn transfer() -> Transaction {
        let json =
            include_bytes!("../tests/mainnet/0x4185cc159a3d5976cf3f9c3a1fb3f31e56a5a3c1607b7f72dbff5b083ba023c8.json");
        serde_json::from_slice(json).unwrap()
    }

    fn storage_changes(transaction: &mut Transaction) -> &mut BTreeMap<U256, U256> {
        match transaction.expected.changes.get_mut(&USDT) {
            Some(Change::Updated { storage, .. }) => storage,
            _ => panic!("the token's storage changes"),
        }
    }

    #[test]
    fn every_difference_from_the_chain_is_found() {
        assert_eq!(replay(&transfer()), Ok(()));
        let differences: [(&str, fn(&mut Transaction)); 12] = [
            ("success", |t| t.expected.success = false),
            ("gas used", |t| t.expected.gas_used += 1),
            ("blob fee", |t| t.expected.blob_fee = U256::ONE),
            ("logs", |t| t.expected.logs[0].topics[1].0[31] ^= 1),
            ("logs", |t| t.expected.logs.clear()),
            ("change of", |t| *storage_changes(t).first_entry().unwrap().get_mut() += U256::ONE),
            ("change of", |t| _ = storage_changes(t).pop_first()),
            ("change of", |t| _ = storage_changes(t).insert(U256::ZERO, U256::ONE)),
            ("change of", |t| _ = t.expected.changes.pop_first()),
            ("change of", |t| _ = t.expected.changes.insert(Address::ZERO, Change::Destroyed)),
            ("was not captured", |t| _ = t.pre.get_mut(&USDT).unwrap().storage.pop_first()),
            ("was not captured", |t| _ = t.pre.remove(&USDT)),
        ];
        for (i, (expected, change)) in differences.into_iter().enumerate() {
            let mut transaction = transfer();
            change(&mut transaction);
            let error = replay(&transaction).unwrap_err();
            assert!(error.contains(expected), "{i}: {error}");
        }
    }

    #[test]
    fn an_account_that_ends_up_empty_is_destroyed() {
        let mut state = EvmState::default();
        state.insert(USDT, Default::default());
        let before = |nonce| BTreeMap::from([(USDT, Account { nonce, ..Default::default() })]);
        assert_eq!(changes(&before(1), &state), BTreeMap::from([(USDT, Change::Destroyed)]));
        assert_eq!(changes(&before(0), &state), BTreeMap::new());
    }
}
