use std::path::Path;
use std::process::{Command, Output};

fn replay(batches: &[&Path]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_evmlift-bench")).arg("replay").args(batches).output().unwrap()
}

/// A token transfer in a file of its own. In the archive, one that delegates an account (EIP-7702) and one that fails.
#[test]
fn a_batch_of_files_and_archives() {
    let output = replay(&[Path::new("tests/mainnet")]);
    assert_eq!(String::from_utf8_lossy(&output.stdout), "tests/mainnet: 3 of 3 transactions match the chain\n");
    assert!(output.status.success());
}

#[test]
fn one_bad_batch_does_not_hide_behind_a_good_one() {
    let bad = Path::new(env!("CARGO_TARGET_TMPDIR")).join("bad_batch");
    std::fs::create_dir_all(&bad).unwrap();
    std::fs::write(bad.join("transaction.json"), "{}").unwrap();
    let output = replay(&[&bad, Path::new("tests/mainnet")]);
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("transaction.json: missing field") && stdout.contains(": 0 of 1 transactions"), "{stdout}");
    assert!(stdout.contains("3 of 3") && !output.status.success(), "{stdout}");
}
