//! Reads recipes, and compiles the contracts they describe.

use std::path::Path;
use std::time::{Duration, Instant};

use evmlift::{Artifact, DeployValue, FunctionInfo, Options};
use revm::primitives::Bytes;
use serde::Deserialize;

use crate::hybrid::{Hybrid, Programs};
use crate::read::{Codes, sorted_paths};

/// What `corpus/README.md` says about recipes, as far as compiling needs it.
#[derive(Deserialize)]
pub struct Recipe {
    functions: Vec<(u32, u16, u16)>,
    values: Vec<Vec<(u32, u32)>>,
    code: Bytes,
}

impl Recipe {
    fn compile(&self) -> Result<Artifact<Hybrid>, evmlift::Error> {
        let function = |&(entry, params, rets)| FunctionInfo { name: String::new(), entry, params, rets };
        let functions: Vec<_> = self.functions.iter().map(function).collect();
        let sites = (0..).zip(&self.values).flat_map(|(id, sites)| sites.iter().map(move |site| (id, site)));
        let deploy_values: Vec<_> = sites.map(|(id, &(start, len))| DeployValue { id, start, len }).collect();
        Artifact::from_bytecode(&self.code, &functions, &deploy_values, &Options::default())
    }
}

/// With the path of each recipe's file, for messages.
pub fn read(dir: &Path) -> Result<Vec<(String, Recipe)>, String> {
    let mut recipes = Vec::new();
    for path in sorted_paths(dir).map_err(|e| format!("{}: {e}", dir.display()))? {
        let name = path.display().to_string();
        let json = std::fs::read(path).map_err(|e| format!("{name}: {e}"))?;
        let recipe = serde_json::from_slice(&json).map_err(|e| format!("{name}: {e}"))?;
        recipes.push((name, recipe));
    }
    Ok(recipes)
}

/// The second stage: programs for all of `codes` that some recipe describes, and how long evmlift took to compile each
/// recipe that was needed.
pub fn compile<'a>(
    recipes: &'a [(String, Recipe)],
    codes: &Codes,
) -> Result<(Programs, Vec<(&'a str, Duration)>), String> {
    let mut programs = Programs::default();
    let mut times = Vec::new();
    for (name, recipe) in recipes {
        let codes = codes.iter().map(|(hash, code)| (hash, code.original_byte_slice()));
        let mut codes = codes.filter(|(_, code)| code.len() == recipe.code.len()).peekable();
        // Only contracts that the batch may run.
        if codes.peek().is_some() {
            let start = Instant::now();
            let artifact = recipe.compile().map_err(|e| format!("{name}: {e}"))?;
            times.push((&name[..], start.elapsed()));
            programs.extend(codes.filter_map(|(hash, code)| Some((*hash, artifact.bind(code).ok()?))));
        }
    }
    Ok((programs, times))
}
