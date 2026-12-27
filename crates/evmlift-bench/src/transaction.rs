//! The files of a batch: what is recorded about a transaction, and how a batch is read.

use std::collections::BTreeMap;
use std::io::Read;
use std::path::{Path, PathBuf};

use revm::primitives::{Address, B256, Bytes, U256};
use serde::Deserialize;

#[derive(Deserialize, Clone)]
#[serde(deny_unknown_fields)]
pub struct Transaction {
    /// Signed, in the encoding of EIP-2718, without the contents of blobs.
    pub raw_tx: Bytes,
    pub block: Block,
    /// The block hashes that the transaction reads, by block number.
    pub block_hashes: BTreeMap<u64, B256>,
    /// Everything the transaction reads, as it was just before. An account that does not exist is recorded as empty.
    pub pre: BTreeMap<Address, Account>,
    pub expected: Expected,
}

#[derive(Deserialize, Clone)]
#[serde(deny_unknown_fields)]
pub struct Block {
    pub number: u64,
    pub timestamp: u64,
    pub coinbase: Address,
    pub prevrandao: B256,
    pub base_fee: u64,
    pub gas_limit: u64,
    pub excess_blob_gas: u64,
}

#[derive(Deserialize, Clone, Default)]
#[serde(deny_unknown_fields)]
pub struct Account {
    pub balance: U256,
    pub nonce: u64,
    pub code: Bytes,
    pub storage: BTreeMap<U256, U256>,
}

/// The transaction's result according to the chain.
#[derive(Deserialize, Clone)]
#[serde(deny_unknown_fields)]
pub struct Expected {
    pub success: bool,
    pub gas_used: u64,
    pub blob_fee: U256,
    pub logs: Vec<Log>,
    /// Only accounts that end up different from `pre`.
    pub changes: BTreeMap<Address, Change>,
}

#[derive(Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Log {
    pub address: Address,
    pub topics: Vec<B256>,
    pub data: Bytes,
}

#[derive(Deserialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Change {
    Destroyed,
    /// Fields that stay the same are `None`, and slots that stay the same are left out.
    Updated {
        balance: Option<U256>,
        nonce: Option<u64>,
        code_hash: Option<B256>,
        storage: BTreeMap<U256, U256>,
    },
}

/// Names and JSON of all transactions in a directory of `.json` files, one transaction each, and `.xz` files, which are
/// tar archives of such files.
pub fn read_batch(dir: &Path) -> std::io::Result<Vec<(String, Vec<u8>)>> {
    let mut paths =
        std::fs::read_dir(dir)?.map(|entry| Ok(entry?.path())).collect::<std::io::Result<Vec<PathBuf>>>()?;
    paths.sort();
    let mut transactions = Vec::new();
    for path in paths {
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
