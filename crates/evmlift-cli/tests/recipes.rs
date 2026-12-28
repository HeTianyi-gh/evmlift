//! Compiles every contract in `corpus/recipes`. Needs neither solc nor a network.

#[allow(dead_code)]
#[path = "../src/host.rs"]
mod host;

use evmlift::codegen::compile_and_inspect;
use evmlift::lift::lift;
use evmlift::validate::forbidden_instructions;
use evmlift::{Artifact, DeployValue, FunctionInfo, Options};
use host::MemoryHost;
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

/// `Err` says what is wrong.
fn check(path: &Path) -> Result<(), String> {
    let recipe: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let hex = recipe["code"].as_str().unwrap().strip_prefix("0x").unwrap();
    let code: Vec<u8> = (0..hex.len()).step_by(2).map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap()).collect();
    let numbers = |list: &Value| -> Vec<u32> {
        list.as_array().unwrap().iter().map(|n| n.as_u64().unwrap().try_into().unwrap()).collect()
    };
    let function = |f: &Value| {
        let [entry, params, rets] = numbers(f)[..] else { panic!("{f}") };
        FunctionInfo { name: String::new(), entry, params: params as u16, rets: rets as u16 }
    };
    let functions: Vec<_> = recipe["functions"].as_array().unwrap().iter().map(function).collect();
    let mut deploy_values = Vec::new();
    for (id, places) in recipe["values"].as_array().unwrap().iter().enumerate() {
        for place in places.as_array().unwrap() {
            let [start, len] = numbers(place)[..] else { panic!("{place}") };
            deploy_values.push(DeployValue { id: id as u32, start, len });
        }
    }

    let options = Options { verify_clif: true, ..Options::default() };
    let lifted = lift(&code, &functions, &deploy_values, &options).map_err(|e| format!("{e:?}"))?;
    let mut forbidden = Vec::new();
    compile_and_inspect::<MemoryHost>(&lifted, &options, |f| forbidden.extend(forbidden_instructions(f)))?;
    if !forbidden.is_empty() {
        return Err(format!("{forbidden:?}"));
    }
    let artifact = Artifact::<MemoryHost>::from_bytecode(&code, &functions, &deploy_values, &options);
    artifact.map_err(|e| e.to_string())?.bind(&code).map_err(|e| e.to_string())?;
    Ok(())
}

#[test]
fn every_recipe_compiles() {
    let recipes = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/recipes");
    let paths: Vec<PathBuf> = std::fs::read_dir(recipes).unwrap().map(|file| file.unwrap().path()).collect();
    assert!(!paths.is_empty());
    let next = AtomicUsize::new(0);
    let check_some = || {
        let mut wrong = Vec::new();
        while let Some(path) = paths.get(next.fetch_add(1, Ordering::Relaxed)) {
            wrong.extend(check(path).err().map(|e| format!("{}: {e}", path.file_name().unwrap().display())));
        }
        wrong
    };
    let wrong: Vec<String> = std::thread::scope(|scope| {
        let threads: Vec<_> =
            (0..std::thread::available_parallelism().unwrap().get()).map(|_| scope.spawn(check_some)).collect();
        threads.into_iter().flat_map(|thread| thread.join().unwrap()).collect()
    });
    assert!(wrong.is_empty(), "{} of {} are wrong:\n{}", wrong.len(), paths.len(), wrong.join("\n"));
}
