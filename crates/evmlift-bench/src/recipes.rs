//! The second stage: compiles the contracts of a batch, from their bytecode alone or with a recipe.

use std::collections::HashMap;
use std::path::Path;
use std::rc::Rc;
use std::time::{Duration, Instant};

use evmlift::{Artifact, DeployValue, Error, FunctionInfo, Options, template_key};
use revm::primitives::{B256, Bytes};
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
    fn compile(&self) -> Result<Artifact<Hybrid>, Error> {
        let function = |&(entry, params, rets)| FunctionInfo { name: String::new(), entry, params, rets };
        let functions: Vec<_> = self.functions.iter().map(function).collect();
        let sites = (0..).zip(&self.values).flat_map(|(id, sites)| sites.iter().map(move |site| (id, site)));
        let deploy_values: Vec<_> = sites.map(|(id, &(start, len))| DeployValue { id, start, len }).collect();
        Artifact::from_bytecode(&self.code, &functions, &deploy_values, &Options::default())
    }
}

/// With the path of each recipe's file, for messages.
pub fn read(dir: Option<&Path>) -> Result<Vec<(String, Recipe)>, String> {
    let mut recipes = Vec::new();
    let Some(dir) = dir else { return Ok(recipes) };
    for path in sorted_paths(dir).map_err(|e| format!("{}: {e}", dir.display()))? {
        let name = path.display().to_string();
        let json = std::fs::read(path).map_err(|e| format!("{name}: {e}"))?;
        let recipe = serde_json::from_slice(&json).map_err(|e| format!("{name}: {e}"))?;
        recipes.push((name, recipe));
    }
    Ok(recipes)
}

pub struct Compiled {
    pub programs: Rc<Programs>,
    pub contracts: Vec<Contract>,
}

/// What evmlift compiled, or refused after trying.
pub struct Contract {
    /// The path of its recipe, or the hash of the code it was compiled from.
    pub name: String,
    pub time: Duration,
    /// Why, if evmlift refused it.
    pub refused: Option<String>,
}

/// Compiles all of `codes`: with a recipe if one describes the code, otherwise from the code alone. Deployments share
/// native code where they can.
pub fn compile(recipes: &[(String, Recipe)], codes: &Codes) -> Result<Compiled, String> {
    let (mut programs, mut contracts) = (Programs::default(), Vec::new());
    // An account that delegates its code (EIP-7702) runs the delegate's.
    let codes = codes.iter().filter(|(_, code)| !code.is_empty() && !code.is_eip7702());
    let mut codes: Vec<(&B256, &[u8])> = codes.map(|(hash, code)| (hash, code.original_byte_slice())).collect();
    // Always the same order, so that runs can be compared.
    codes.sort_unstable();
    for (name, recipe) in recipes {
        let mut codes = codes.iter().filter(|(_, code)| code.len() == recipe.code.len()).peekable();
        // Only contracts that the batch may run.
        if codes.peek().is_some() {
            let start = Instant::now();
            let artifact = recipe.compile().map_err(|e| format!("{name}: {e}"))?;
            let time = start.elapsed();
            let bound: Vec<_> = codes.filter_map(|(hash, code)| Some((**hash, artifact.bind(code).ok()?))).collect();
            if !bound.is_empty() {
                contracts.push(Contract { name: name.clone(), time, refused: None });
                programs.extend(bound);
            }
        }
    }
    let mut artifacts: HashMap<[u8; 32], Vec<Artifact<Hybrid>>> = HashMap::new();
    for (hash, code) in codes {
        if programs.contains_key(hash) {
            continue;
        }
        let artifacts = artifacts.entry(template_key(code)).or_default();
        if let Some(program) = artifacts.iter().find_map(|artifact| artifact.bind(code).ok()) {
            programs.insert(*hash, program);
            continue;
        }
        let start = Instant::now();
        let result = Artifact::from_deployed(code, &Options::default());
        let time = start.elapsed();
        let refused = match result {
            Ok(artifact) => {
                programs.insert(*hash, artifact.bind(code).map_err(|e| format!("{hash}: {e}"))?);
                artifacts.push(artifact);
                None
            }
            Err(Error::NotLiftable(issues)) => {
                Some(issues.keys().map(|kind| format!("{kind:?}")).collect::<Vec<_>>().join(" and "))
            }
            Err(e) => Some(e.to_string()),
        };
        contracts.push(Contract { name: hash.to_string(), time, refused });
    }
    Ok(Compiled { programs: Rc::new(programs), contracts })
}

#[cfg(test)]
mod tests {
    use super::*;
    use revm::bytecode::Bytecode;
    use revm::primitives::keccak256;

    #[test]
    fn every_code_is_compiled_and_deployments_share_native_code() {
        // Returns its immutable.
        let deployment =
            |immutable: u8| [&[0x7f][..], &[immutable; 32], &[0x5f, 0x52, 0x60, 0x20, 0x5f, 0xf3]].concat();
        // Jumps to its caller.
        let refused = vec![0x33, 0x56];
        let delegation = [&[0xef, 0x01, 0x00][..], &[1; 20]].concat();
        let all = [deployment(1), deployment(2), refused, delegation, Vec::new()];
        let codes: Codes = all.map(|code| (keccak256(&code), Bytecode::new_raw(code.into()))).into_iter().collect();
        let recipe = |name: &str, code: Vec<u8>| {
            let recipe = serde_json::json!({"functions": [], "values": [[[1, 32]]], "code": Bytes::from(code)});
            (name.to_string(), serde_json::from_value(recipe).unwrap())
        };
        // As long as the deployments, but reverts.
        let mut other = deployment(3);
        *other.last_mut().unwrap() = 0xfd;
        for recipes in [&[][..], &[recipe("other", other), recipe("recipe", deployment(3))]] {
            let Compiled { programs, contracts } = compile(recipes, &codes).unwrap();
            assert!([1, 2].iter().all(|&x| programs.contains_key(&keccak256(deployment(x)))));
            let (compiled, refused): (Vec<_>, Vec<_>) = contracts.iter().partition(|c| c.refused.is_none());
            assert_eq!((programs.len(), compiled.len(), refused.len()), (2, 1, 1));
            assert_eq!(compiled[0].name == "recipe", !recipes.is_empty());
            assert_eq!(refused[0].refused.as_deref(), Some("UnresolvedJump"));
        }
    }

    #[test]
    fn a_limit_of_code_generation_refuses_only_that_code() {
        // CALLVALUE CALLDATALOAD, MLOAD SWAP2 AND CALLVALUE, SSTORE: above `Options::max_live_ranges`.
        let large = [[0x34, 0x35].repeat(8), [0x51, 0x91, 0x16, 0x34].repeat(1600), vec![0x55; 4], vec![0]].concat();
        let codes = [large, vec![0]].map(|code| (keccak256(&code), Bytecode::new_raw(code.into())));
        let Compiled { programs, contracts } = compile(&[], &codes.into_iter().collect()).unwrap();
        assert_eq!((programs.len(), contracts.len()), (1, 2));
        assert!(contracts.iter().filter_map(|c| c.refused.as_ref()).all(|reason| reason.contains("max_live_ranges")));
    }
}
