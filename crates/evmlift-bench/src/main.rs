mod hybrid;
mod read;
mod recipes;
mod transaction;
mod verify;

use std::path::Path;
use std::process::ExitCode;
use std::rc::Rc;
use std::time::Instant;

const USAGE: &str = "\
Usage: evmlift-bench replay [--recipes DIR] BATCH...

Runs all transactions of each batch and compares the results with the chain.
Contracts described by a recipe run natively, all others on revm.
Each stage is done for the whole batch, on one thread, before the next begins:
  read     load transactions and recipes, and prepare them for execution
  compile  compile the recipes' contracts with evmlift
  run      execute the transactions, and keep the results in memory
  verify   compare the results with the chain

BATCH  a directory of transactions, such as corpus/transactions/2026-12
DIR    a directory of recipes, such as corpus/recipes";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let (recipes, batches) = match &args[..] {
        ["replay", "--recipes", dir, batches @ ..] => (Some(Path::new(*dir)), batches),
        ["replay", batches @ ..] => (None, batches),
        _ => (None, &[][..]),
    };
    if batches.is_empty() {
        eprintln!("{USAGE}");
        return ExitCode::FAILURE;
    }
    let mut all_match = true;
    for batch in batches {
        match replay(batch, recipes) {
            Ok(matches) => all_match &= matches,
            Err(e) => {
                eprintln!("{batch}: {e}");
                all_match = false;
            }
        }
    }
    if all_match { ExitCode::SUCCESS } else { ExitCode::FAILURE }
}

fn replay(batch: &str, recipes: Option<&Path>) -> Result<bool, String> {
    println!("{batch}:");
    let ((transactions, codes), recipes) = timed("read", || {
        let recipes = recipes.map(recipes::read).transpose()?.unwrap_or_default();
        Ok::<_, String>((read::read_batch(Path::new(batch))?, recipes))
    })?;
    let programs = Rc::new(timed("compile", || recipes::compile(&recipes, &codes))?);
    let executions: Vec<_> =
        timed("run", || transactions.iter().map(|transaction| hybrid::run(transaction, &programs)).collect());
    let verified: Vec<_> = timed("verify", || {
        transactions.iter().zip(&executions).map(|(t, execution)| verify::verify(t, execution)).collect()
    });

    for (transaction, result) in transactions.iter().zip(&verified) {
        if let Err(e) = result {
            println!("{}: {e}", transaction.name);
        }
    }
    let matching = verified.iter().filter(|result| result.is_ok()).count();
    let frames = || executions.iter().flatten().map(|execution| execution.frames);
    let (native, all) = (frames().map(|f| f.native).sum::<u64>(), frames().map(|f| f.all).sum::<u64>());
    println!("{matching} of {} transactions match the chain", transactions.len());
    println!("{native} of {all} calls and creations ran natively ({:.2}%)", 100.0 * native as f64 / all as f64);
    Ok(matching == transactions.len() && matching > 0)
}

fn timed<T>(stage: &str, work: impl FnOnce() -> T) -> T {
    let start = Instant::now();
    let result = work();
    println!("  {stage:<8} {:>8.3} s", start.elapsed().as_secs_f64());
    result
}
