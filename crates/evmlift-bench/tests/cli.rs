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
    let expected = "9 contracts compiled for 9 codes
3 of 3 transactions match the chain
11 of 11 calls and creations ran natively (100.00%)
";
    assert!(stdout.ends_with(expected), "{stdout}");
    assert!(output.status.success());
}

#[test]
fn a_recipe_that_does_not_compile_is_an_error() {
    // As long as the code of a contract in the batch, but it cannot be compiled.
    let code = format!("0x3356{}", "00".repeat(11075 - 2));
    let recipes = Path::new(env!("CARGO_TARGET_TMPDIR")).join("bad_recipe");
    std::fs::create_dir_all(&recipes).unwrap();
    let recipe = serde_json::json!({"functions": [], "values": [], "code": code});
    std::fs::write(recipes.join("recipe.json"), recipe.to_string()).unwrap();
    let output = replay(&[Path::new("--recipes"), &recipes, Path::new("tests/mainnet")]);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("recipe.json: not liftable; UnresolvedJump") && !output.status.success(), "{stderr}");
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
    assert_eq!(compile.len(), 9);
    let with_recipe =
        |contract: &&serde_json::Value| contract["contract"].as_str().unwrap().contains("corpus/recipes/");
    let with_recipe = compile.iter().filter(with_recipe).count();
    assert!(0 < with_recipe && with_recipe < 9, "{results}");
    assert!(compile.iter().all(|contract| is_positive(&contract["ns"])), "{results}");
    let run = results["run"].as_array().unwrap();
    assert_eq!(run.len(), 3);
    assert!(run.iter().all(|t| is_positive(&t["revm_ns"]) && is_positive(&t["hybrid_ns"])), "{results}");
}
