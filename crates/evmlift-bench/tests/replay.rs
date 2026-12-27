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
