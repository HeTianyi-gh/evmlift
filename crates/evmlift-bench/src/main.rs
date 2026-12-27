mod replay;
mod transaction;

use std::path::Path;
use std::process::ExitCode;
use std::sync::atomic::{AtomicUsize, Ordering};

const USAGE: &str = "\
Usage: evmlift-bench replay BATCH...

Runs all transactions of each batch and compares the results with the chain.
BATCH is a directory of transactions, such as corpus/transactions/2026-12.";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [command, batches @ ..] = &args[..] else {
        eprintln!("{USAGE}");
        return ExitCode::FAILURE;
    };
    if command != "replay" || batches.is_empty() {
        eprintln!("{USAGE}");
        return ExitCode::FAILURE;
    }
    let mut all_match = true;
    for batch in batches {
        match replay_batch(batch) {
            Ok(matches) => all_match &= matches,
            Err(e) => {
                eprintln!("{batch}: {e}");
                all_match = false;
            }
        }
    }
    if all_match { ExitCode::SUCCESS } else { ExitCode::FAILURE }
}

fn replay_batch(batch: &str) -> std::io::Result<bool> {
    let transactions = transaction::read_batch(Path::new(batch))?;
    let (next, matching) = (AtomicUsize::new(0), AtomicUsize::new(0));
    std::thread::scope(|scope| {
        for _ in 0..std::thread::available_parallelism().map_or(1, |n| n.get()) {
            scope.spawn(|| {
                while let Some((name, json)) = transactions.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let transaction = serde_json::from_slice(json).map_err(|e| e.to_string());
                    match transaction.and_then(|transaction| replay::replay(&transaction)) {
                        Ok(()) => _ = matching.fetch_add(1, Ordering::Relaxed),
                        Err(e) => println!("{name}: {e}"),
                    }
                }
            });
        }
    });
    let matching = matching.into_inner();
    println!("{batch}: {matching} of {} transactions match the chain", transactions.len());
    Ok(matching == transactions.len() && matching > 0)
}
