mod bench;
mod hybrid;
mod read;
mod recipes;
mod transaction;
mod verify;

use std::path::Path;
use std::process::ExitCode;
use std::rc::Rc;
use std::time::Instant;

use hybrid::Frames;

const USAGE: &str = "\
Usage: evmlift-bench replay [--recipes DIR] BATCH...
       evmlift-bench bench --recipes DIR [--runs N] [--out FILE] BATCH

BATCH  a directory of transactions, such as corpus/transactions/2026-12
DIR    a directory of recipes, such as corpus/recipes

Contracts described by a recipe run natively, all others on revm.

replay compares the results of all transactions with the chain. Each stage is done for the whole batch before the next
begins:
  read     load transactions and recipes, and prepare them for execution
  compile  compile the recipes' contracts with evmlift
  run      execute the transactions, and keep the results in memory
  verify   compare the results with the chain

bench does the same, but repeats run and verify N times (default 20) on revm only and in hybrid mode, in turns. It
prints the time of each stage for every run, then a summary. FILE receives the times of every contract and transaction,
as JSON.
Pin it to an idle core: taskset -c 3 evmlift-bench bench ...";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let succeeds = |batch: &str, result: Result<bool, String>| {
        result.unwrap_or_else(|e| {
            eprintln!("{batch}: {e}");
            false
        })
    };
    let success = match (args.first().map(String::as_str), Args::parse(&args)) {
        (Some("replay"), Some(Args { recipes, runs: None, out: None, batches })) if !batches.is_empty() => {
            batches.iter().fold(true, |all, batch| succeeds(batch, replay(batch, recipes)) && all)
        }
        (Some("bench"), Some(Args { recipes: Some(recipes), runs, out, batches })) if batches.len() == 1 => {
            succeeds(batches[0], bench::bench(batches[0], recipes, runs.unwrap_or(20), out).map(|()| true))
        }
        _ => {
            eprintln!("{USAGE}");
            false
        }
    };
    if success { ExitCode::SUCCESS } else { ExitCode::FAILURE }
}

#[derive(Default)]
struct Args<'a> {
    recipes: Option<&'a Path>,
    runs: Option<usize>,
    out: Option<&'a Path>,
    batches: Vec<&'a str>,
}

impl Args<'_> {
    /// What follows the command. `None` if it is not as `USAGE` says.
    fn parse(args: &[String]) -> Option<Args<'_>> {
        let mut parsed = Args::default();
        let mut args = args.iter().skip(1);
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--recipes" => parsed.recipes = Some(Path::new(args.next()?)),
                "--runs" => parsed.runs = Some(args.next()?.parse().ok().filter(|runs| *runs > 0)?),
                "--out" => parsed.out = Some(Path::new(args.next()?)),
                option if option.starts_with("--") => return None,
                batch => parsed.batches.push(batch),
            }
        }
        Some(parsed)
    }
}

fn replay(batch: &str, recipes: Option<&Path>) -> Result<bool, String> {
    println!("{batch}:");
    let ((transactions, codes), recipes) = timed("read", || {
        let recipes = recipes.map(recipes::read).transpose()?.unwrap_or_default();
        Ok::<_, String>((read::read_batch(Path::new(batch))?, recipes))
    })?;
    let (programs, _) = timed("compile", || recipes::compile(&recipes, &codes))?;
    let programs = Rc::new(programs);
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
    let mut frames = Frames::default();
    executions.iter().flatten().for_each(|execution| frames += execution.frames);
    println!("{matching} of {} transactions match the chain", transactions.len());
    print_native_share(frames);
    Ok(matching == transactions.len() && matching > 0)
}

fn print_native_share(Frames { all, native }: Frames) {
    println!("{native} of {all} calls and creations ran natively ({:.2}%)", 100.0 * native as f64 / all as f64);
}

fn timed<T>(stage: &str, work: impl FnOnce() -> T) -> T {
    let start = Instant::now();
    let result = work();
    println!("  {stage:<8} {:>8.3} s", start.elapsed().as_secs_f64());
    result
}
