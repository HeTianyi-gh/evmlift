use std::path::Path;
use std::process::{Command, Output};

fn replay(args: &[&Path]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_evmlift-bench")).arg("replay").args(args).output().unwrap()
}

/// A token transfer in a file of its own. In the archive, one that delegates an account (EIP-7702) and one that fails.
#[test]
fn a_batch_of_files_and_archives() {
    let output = replay(&[Path::new("tests/mainnet")]);
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("\n3 of 3 transactions match the chain\n0 of 11 calls and creations"), "{stdout}");
    assert!(output.status.success());
}

#[test]
fn contracts_with_a_recipe_run_natively() {
    let output = replay(&[Path::new("--recipes"), Path::new("../../corpus/recipes"), Path::new("tests/mainnet")]);
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("3 of 3 transactions match") && stdout.contains(" of 11 calls and creations"), "{stdout}");
    assert!(!stdout.contains("\n0 of 11"), "{stdout}");
}

#[test]
fn one_bad_batch_does_not_hide_behind_a_good_one() {
    let bad = Path::new(env!("CARGO_TARGET_TMPDIR")).join("bad_batch");
    std::fs::create_dir_all(&bad).unwrap();
    std::fs::write(bad.join("transaction.json"), "{}").unwrap();
    let output = replay(&[&bad, Path::new("tests/mainnet")]);
    let (stdout, stderr) = (String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
    assert!(stderr.contains("transaction.json: missing field"), "{stderr}");
    assert!(stdout.contains("3 of 3") && !output.status.success(), "{stdout}");
}

#[test]
fn bench_measures_every_contract_and_transaction() {
    let out = Path::new(env!("CARGO_TARGET_TMPDIR")).join("bench.json");
    let args = ["bench", "--recipes", "../../corpus/recipes", "--runs", "2", "tests/mainnet", "--out"];
    let output = Command::new(env!("CARGO_BIN_EXE_evmlift-bench")).args(args).arg(&out).output().unwrap();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let results: serde_json::Value = serde_json::from_slice(&std::fs::read(out).unwrap()).unwrap();
    let is_positive = |value: &serde_json::Value| value.as_u64().unwrap() > 0;
    let compile = results["compile"].as_array().unwrap();
    assert!(!compile.is_empty() && compile.iter().all(|contract| is_positive(&contract["ns"])), "{results}");
    let run = results["run"].as_array().unwrap();
    assert_eq!(run.len(), 3);
    assert!(run.iter().all(|t| is_positive(&t["revm_ns"]) && is_positive(&t["hybrid_ns"])), "{results}");
}
