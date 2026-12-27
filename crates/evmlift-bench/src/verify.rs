//! The last stage: compares the results with the chain's.

use std::collections::BTreeMap;
use std::fmt::Debug;

use revm::primitives::eip4844::GAS_PER_BLOB;
use revm::primitives::{Address, B256, U256, keccak256};
use revm::state::EvmState;

use crate::hybrid::Execution;
use crate::read::Prepared;
use crate::transaction::{Account, Change, Log};

/// The error describes the first difference from the chain.
pub fn verify(transaction: &Prepared, execution: &Result<Execution, String>) -> Result<(), String> {
    let Execution { result, state, .. } = execution.as_ref()?;
    let expected = &transaction.data.expected;
    if result.is_success() != expected.success {
        return Err(format!("success: chain {}, got {result:?}", expected.success));
    }
    same("gas used", &expected.gas_used, &result.tx_gas_used())?;
    let blob_gas = U256::from(transaction.tx.blob_hashes.len() as u64 * GAS_PER_BLOB);
    let blob_price = U256::from(transaction.block.blob_excess_gas_and_price.unwrap().blob_gasprice);
    same("blob fee", &expected.blob_fee, &(blob_gas * blob_price))?;
    let logs = result.logs().iter();
    let logs = logs.map(|l| Log { address: l.address, topics: l.topics().to_vec(), data: l.data.data.clone() });
    same("logs", &expected.logs, &logs.collect())?;
    let changes = changes(&transaction.data.pre, state);
    for address in expected.changes.keys().chain(changes.keys()) {
        let (chain, got) = (fields(expected.changes.get(address)), fields(changes.get(address)));
        if let Some(field) = chain.keys().chain(got.keys()).find(|field| chain.get(*field) != got.get(*field)) {
            let show = |fields: &BTreeMap<String, String>| fields.get(field).map_or("unchanged".into(), String::clone);
            return Err(format!("{field} of {address}:\n  chain {}\n  got   {}", show(&chain), show(&got)));
        }
    }
    Ok(())
}

fn same<T: PartialEq + Debug>(what: &str, chain: &T, got: &T) -> Result<(), String> {
    if chain == got { Ok(()) } else { Err(format!("{what}:\n  chain {chain:?}\n  got   {got:?}")) }
}

/// What a change consists of, for messages.
fn fields(change: Option<&Change>) -> BTreeMap<String, String> {
    let mut fields = BTreeMap::from([("destruction".into(), (change == Some(&Change::Destroyed)).to_string())]);
    if let Some(Change::Updated { balance, nonce, code_hash, storage }) = change {
        fields.extend(balance.map(|balance| ("balance".into(), balance.to_string())));
        fields.extend(nonce.map(|nonce| ("nonce".into(), nonce.to_string())));
        fields.extend(code_hash.map(|hash| ("code hash".into(), hash.to_string())));
        fields
            .extend(storage.iter().map(|(slot, value)| (format!("slot {}", B256::from(*slot)), format!("{value:#x}"))));
    }
    fields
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hybrid::run;
    use crate::read::{Codes, prepare};
    use crate::transaction::Transaction;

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
        let replay = |data| {
            let transaction = prepare("", data, &mut Codes::default())?;
            verify(&transaction, &run(&transaction, &Default::default()))
        };
        assert_eq!(replay(transfer()), Ok(()));
        let differences: [(&str, fn(&mut Transaction)); 12] = [
            ("success", |t| t.expected.success = false),
            ("gas used", |t| t.expected.gas_used += 1),
            ("blob fee", |t| t.expected.blob_fee = U256::ONE),
            ("logs", |t| t.expected.logs[0].topics[1].0[31] ^= 1),
            ("logs", |t| t.expected.logs.clear()),
            ("slot 0xce83cb5a66a715327d7790422e1dde5801441cc4afbc5bfd0b66c1ee214c8490 of 0xdAC1", |t| {
                *storage_changes(t).first_entry().unwrap().get_mut() += U256::ONE
            }),
            ("chain unchanged", |t| _ = storage_changes(t).pop_first()),
            ("got   unchanged", |t| _ = storage_changes(t).insert(U256::ZERO, U256::ONE)),
            ("balance of", |t| _ = t.expected.changes.pop_first()),
            ("destruction of", |t| _ = t.expected.changes.insert(Address::ZERO, Change::Destroyed)),
            ("was not captured", |t| _ = t.pre.get_mut(&USDT).unwrap().storage.pop_first()),
            ("was not captured", |t| _ = t.pre.remove(&USDT)),
        ];
        for (i, (expected, change)) in differences.into_iter().enumerate() {
            let mut transaction = transfer();
            change(&mut transaction);
            let error = replay(transaction).unwrap_err();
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
