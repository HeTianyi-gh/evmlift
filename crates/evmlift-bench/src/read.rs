//! The first stage: loads a batch, and prepares it so far that nothing is left to do but to execute.

use std::io::Read;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use alloy_consensus::transaction::SignerRecoverable;
use alloy_consensus::{EthereumTxEnvelope, Transaction as _, TxEip4844};
use alloy_eips::eip2718::{Decodable2718, Typed2718};
use revm::bytecode::Bytecode;
use revm::context::either::Either;
use revm::context::{BlockEnv, CfgEnv, TxEnv};
use revm::context_interface::block::BlobExcessGasAndPrice;
use revm::database_interface::{DBErrorMarker, Database};
use revm::primitives::hardfork::SpecId;
use revm::primitives::{Address, AddressMap, B256, B256Map, Bytes, U256, keccak256};
use revm::state::AccountInfo;

use crate::transaction::{Block, Transaction};

/// Analysed code by hash. Transactions share it, as in a node, so that common code stays in the CPU's caches.
pub type Codes = B256Map<Bytecode>;

/// A transaction that is ready to execute.
pub struct Prepared {
    pub name: String,
    pub data: Rc<Transaction>,
    pub tx: TxEnv,
    pub block: BlockEnv,
    pub cfg: CfgEnv,
    pub prestate: Prestate,
}

/// Reads a directory of `.json` files, one transaction each, and `.xz` files, which are tar archives of such files.
pub fn read_batch(dir: &Path) -> Result<(Vec<Prepared>, Codes), String> {
    let mut codes = Codes::default();
    let mut transactions = Vec::new();
    for (name, json) in read_files(dir).map_err(|e| e.to_string())? {
        let data = serde_json::from_slice(&json).map_err(|e| format!("{name}: {e}"))?;
        transactions.push(prepare(&name, data, &mut codes).map_err(|e| format!("{name}: {e}"))?);
    }
    Ok((transactions, codes))
}

pub fn prepare(name: &str, data: Transaction, codes: &mut Codes) -> Result<Prepared, String> {
    let update_fraction = blob_fee_update_fraction(data.block.timestamp)?;
    let mut cfg = CfgEnv::new_with_spec(SpecId::OSAKA);
    // EIP-7594 limits transactions to 6 blobs, whatever a block may hold.
    cfg.max_blobs_per_tx = Some(6);
    cfg.blob_base_fee_update_fraction = Some(update_fraction);
    let mut accounts = AddressMap::default();
    for (address, account) in &data.pre {
        let hash = keccak256(&account.code);
        let code = codes.entry(hash).or_insert_with(|| Bytecode::new_raw(account.code.clone())).clone();
        let info = AccountInfo::new(account.balance, account.nonce, hash, code);
        accounts.insert(*address, (!info.is_empty()).then_some(info));
    }
    let data = Rc::new(data);
    Ok(Prepared {
        name: name.into(),
        tx: tx_env(&data.raw_tx)?,
        block: block_env(&data.block, update_fraction),
        cfg,
        prestate: Prestate { data: data.clone(), accounts: Rc::new(accounts) },
        data,
    })
}

/// In a fixed order, so that runs can be compared.
pub fn sorted_paths(dir: &Path) -> std::io::Result<Vec<PathBuf>> {
    let mut paths =
        std::fs::read_dir(dir)?.map(|entry| Ok(entry?.path())).collect::<std::io::Result<Vec<PathBuf>>>()?;
    paths.sort();
    Ok(paths)
}

fn read_files(dir: &Path) -> std::io::Result<Vec<(String, Vec<u8>)>> {
    let mut transactions = Vec::new();
    for path in sorted_paths(dir)? {
        let name = path.display().to_string();
        match path.extension().and_then(|extension| extension.to_str()) {
            Some("json") => transactions.push((name, std::fs::read(&path)?)),
            Some("xz") => {
                let file = std::fs::File::open(&path)?;
                let mut archive = tar::Archive::new(liblzma::read::XzDecoder::new_multi_decoder(file));
                for entry in archive.entries()? {
                    let mut entry = entry?;
                    let mut json = Vec::new();
                    entry.read_to_end(&mut json)?;
                    transactions.push((format!("{name}/{}", entry.path()?.display()), json));
                }
            }
            _ => return Err(std::io::Error::other(format!("{name} is neither .json nor .xz"))),
        }
    }
    Ok(transactions)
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
#[derive(Clone)]
pub struct Prestate {
    data: Rc<Transaction>,
    accounts: Rc<AddressMap<Option<AccountInfo>>>,
}

#[derive(Debug)]
pub struct NotCaptured(String);

impl std::fmt::Display for NotCaptured {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} was not captured", self.0)
    }
}

impl std::error::Error for NotCaptured {}
impl DBErrorMarker for NotCaptured {}

impl Database for Prestate {
    type Error = NotCaptured;

    fn basic(&mut self, address: Address) -> Result<Option<AccountInfo>, NotCaptured> {
        self.accounts.get(&address).cloned().ok_or_else(|| NotCaptured(format!("account {address}")))
    }

    fn code_by_hash(&mut self, hash: B256) -> Result<Bytecode, NotCaptured> {
        Err(NotCaptured(format!("code {hash}")))
    }

    fn storage(&mut self, address: Address, slot: U256) -> Result<U256, NotCaptured> {
        let value = self.data.pre.get(&address).and_then(|account| account.storage.get(&slot));
        value.copied().ok_or_else(|| NotCaptured(format!("slot {} of {address}", B256::from(slot))))
    }

    fn block_hash(&mut self, number: u64) -> Result<B256, NotCaptured> {
        self.data.block_hashes.get(&number).copied().ok_or_else(|| NotCaptured(format!("hash of block {number}")))
    }
}
