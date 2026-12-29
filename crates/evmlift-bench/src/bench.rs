//! Runs a batch many times on revm only and in hybrid mode, and measures each stage.

use std::path::Path;
use std::rc::Rc;
use std::time::{Duration, Instant};

use serde_json::json;

use crate::hybrid::{Frames, Programs, run};
use crate::read::{Prepared, read_batch};
use crate::verify::verify;
use crate::{print_compiled, print_native_share, recipes};

/// Writes the times of every contract, refused ones too, and every transaction to `out`, in nanoseconds.
pub fn bench(batch: &str, recipes: Option<&Path>, runs: usize, out: Option<&Path>) -> Result<(), String> {
    let (input, read_time) = time(|| Ok::<_, String>((read_batch(Path::new(batch))?, recipes::read(recipes)?)));
    let ((transactions, codes), recipes) = input?;
    let (compiled, compile_time) = time(|| recipes::compile(&recipes, &codes));
    let compiled = compiled?;

    println!("{batch}: {} transactions", transactions.len());
    print_compiled(&compiled);
    println!("{runs} runs per engine, after a warmup that the summary leaves out");
    println!("read and compile happen once, and all runs reuse the result\n");
    let mut revm = Engine { name: "revm", programs: Rc::default(), frames: Frames::default(), runs: Vec::new() };
    let mut hybrid = Engine { name: "hybrid", programs: compiled.programs, ..revm.clone() };
    let (read, compile) = (milliseconds(read_time), milliseconds(compile_time));
    revm.run("warmup", &read, "none", &transactions)?;
    hybrid.run("warmup", "reused", &compile, &transactions)?;
    revm.runs.clear();
    hybrid.runs.clear();
    for i in 1..=runs {
        revm.run(&i.to_string(), "reused", "none", &transactions)?;
        hybrid.run(&i.to_string(), "reused", "reused", &transactions)?;
    }

    println!("\nsummary of run, the time to execute all transactions once:");
    for engine in [&revm, &hybrid] {
        let mut totals: Vec<Duration> = engine.runs.iter().map(|times| times.iter().sum()).collect();
        let average = totals.iter().sum::<Duration>() / runs as u32;
        let p50 = median(&mut totals);
        let [min, max, avg, p50] = [totals[0], totals[runs - 1], average, p50].map(milliseconds);
        println!("engine={:<6}  min={min}  max={max}  avg={avg}  p50={p50}", engine.name);
    }
    println!("\nin hybrid:");
    print_native_share(hybrid.frames);

    if let Some(out) = out {
        let compile = compiled.contracts.iter();
        let compile =
            compile.map(|c| json!({"contract": c.name, "ns": c.time.as_nanos() as u64, "refused": c.refused}));
        let run = transactions.iter().enumerate().map(|(i, transaction)| {
            let [revm, hybrid] = [&revm, &hybrid].map(|engine| {
                median(&mut engine.runs.iter().map(|times| times[i]).collect::<Vec<_>>()).as_nanos() as u64
            });
            json!({"transaction": transaction.name, "revm_ns": revm, "hybrid_ns": hybrid})
        });
        let results = json!({"compile": compile.collect::<Vec<_>>(), "run": run.collect::<Vec<_>>()});
        std::fs::write(out, format!("{results:#}\n")).map_err(|e| format!("{}: {e}", out.display()))?;
    }
    Ok(())
}

#[derive(Clone)]
struct Engine {
    name: &'static str,
    programs: Rc<Programs>,
    /// Of one run.
    frames: Frames,
    /// For each run, the time of every transaction.
    runs: Vec<Vec<Duration>>,
}

impl Engine {
    fn run(&mut self, label: &str, read: &str, compile: &str, transactions: &[Prepared]) -> Result<(), String> {
        let (executions, times): (Vec<_>, Vec<_>) =
            transactions.iter().map(|transaction| time(|| run(transaction, &self.programs))).unzip();
        let (verified, verify_time) = time(|| {
            transactions.iter().zip(&executions).try_for_each(|(transaction, execution)| {
                verify(transaction, execution).map_err(|e| format!("{} on {}: {e}", transaction.name, self.name))
            })
        });
        verified?;
        let (run, verify) = (milliseconds(times.iter().sum()), milliseconds(verify_time));
        println!(
            "run={label:<6}  engine={:<6}  read={read:<8}  compile={compile:<9}  run={run}  verify={verify}",
            self.name
        );
        self.frames = Frames::default();
        executions.iter().flatten().for_each(|execution| self.frames += execution.frames);
        self.runs.push(times);
        Ok(())
    }
}

fn time<T>(work: impl FnOnce() -> T) -> (T, Duration) {
    let start = Instant::now();
    let result = work();
    (result, start.elapsed())
}

/// Sorts the times.
fn median(times: &mut [Duration]) -> Duration {
    times.sort();
    (times[(times.len() - 1) / 2] + times[times.len() / 2]) / 2
}

fn milliseconds(time: Duration) -> String {
    format!("{:.1}ms", time.as_secs_f64() * 1000.0)
}
