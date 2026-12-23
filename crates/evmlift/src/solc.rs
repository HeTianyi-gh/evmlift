//! Runs solc through its standard JSON interface, for the outputs that lifting needs.

use crate::lift::{DeployValue, FunctionInfo};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

#[derive(Deserialize)]
pub struct Output {
    #[serde(default)]
    pub errors: Vec<Diagnostic>,
    #[serde(default)]
    pub contracts: BTreeMap<String, BTreeMap<String, Contract>>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Diagnostic {
    pub severity: String,
    pub message: String,
    pub formatted_message: Option<String>,
}

#[derive(Deserialize)]
pub struct Contract {
    pub evm: Evm,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Evm {
    pub deployed_bytecode: Option<Object>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Object {
    /// Hex; the address of an unlinked library is a 40 character placeholder `__$..$__`.
    pub object: String,
    #[serde(default)]
    pub function_debug_data: BTreeMap<String, Function>,
    #[serde(default)]
    pub immutable_references: BTreeMap<String, Vec<Site>>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Function {
    /// `None` if solc reports no place in the code for the function.
    entry_point: Option<u32>,
    parameter_slots: u16,
    return_slots: u16,
}

#[derive(Deserialize)]
pub struct Site {
    start: u32,
    length: u32,
}

const PLACEHOLDER_LEN: usize = 40;

/// Run the compiler on standard JSON input. Fails on solc's own errors too.
pub fn run(solc: &Path, input: &str) -> Result<Output, String> {
    let failed = |e: std::io::Error| format!("{}: {e}", solc.display());
    let mut child = Command::new(solc)
        .arg("--standard-json")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(failed)?;
    // This relies on solc reading all of its input before it writes. If it dies earlier, its output says more than the
    // failed write.
    let _ = child.stdin.take().unwrap().write_all(input.as_bytes());
    let out = child.wait_with_output().map_err(failed)?;
    let output: Output = serde_json::from_slice(&out.stdout)
        .map_err(|e| format!("{}: {e}: {}", solc.display(), String::from_utf8_lossy(&out.stderr)))?;
    match output.errors.iter().find(|e| e.severity == "error") {
        Some(e) => Err(e.formatted_message.as_ref().unwrap_or(&e.message).clone()),
        None => Ok(output),
    }
}

/// Check that standard JSON input asks for the via-IR pipeline, and select only what we read, for only the contract
/// `Name` or `path:Name`. The others would take solc's time for nothing. A contract of the same name in another file is
/// selected too: if the selection names a file, solc can fail to resolve cyclic imports.
pub fn select_outputs(input: &str, contract: &str) -> Result<String, String> {
    let mut input: serde_json::Value = serde_json::from_str(input).map_err(|e| e.to_string())?;
    let settings = input.get_mut("settings").and_then(|s| s.as_object_mut()).ok_or("solc input has no settings")?;
    if settings.get("viaIR") != Some(&true.into()) {
        return Err("evmlift supports only solc's via-IR pipeline: set settings.viaIR to true".into());
    }
    let name = contract.rsplit_once(':').map_or(contract, |(_, name)| name);
    let wanted = ["object", "functionDebugData", "immutableReferences"].map(|x| format!("evm.deployedBytecode.{x}"));
    settings.insert("outputSelection".into(), serde_json::json!({ "*": { name: wanted } }));
    Ok(input.to_string())
}

impl Object {
    /// The code with zeros for library addresses; `None` if it is not hex.
    pub fn code(&self) -> Option<Vec<u8>> {
        let mut hex = self.object.clone();
        for i in self.placeholders() {
            hex.get(i..i + PLACEHOLDER_LEN).filter(|_| i % 2 == 0)?;
            hex.replace_range(i..i + PLACEHOLDER_LEN, &"0".repeat(PLACEHOLDER_LEN));
        }
        // `from_str_radix` alone would accept a sign.
        if !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
        (0..hex.len()).step_by(2).map(|i| u8::from_str_radix(hex.get(i..i + 2)?, 16).ok()).collect()
    }

    fn placeholders(&self) -> Vec<usize> {
        let mut at = Vec::new();
        let mut from = 0;
        while let Some(i) = self.object.get(from..).and_then(|s| s.find("__")) {
            at.push(from + i);
            from += i + PLACEHOLDER_LEN;
        }
        at
    }

    pub fn functions(&self) -> Vec<FunctionInfo> {
        let f = |(name, f): (&String, &Function)| {
            let (params, rets) = (f.parameter_slots, f.return_slots);
            Some(FunctionInfo { name: name.clone(), entry: f.entry_point?, params, rets })
        };
        self.function_debug_data.iter().filter_map(f).collect()
    }

    /// Immutables and library addresses.
    pub fn deploy_values(&self) -> Vec<DeployValue> {
        let mut out = Vec::new();
        // An immutable may have the name of a placeholder: in Yul, any string will do.
        let mut ids: BTreeMap<(bool, &str), u32> = BTreeMap::new();
        let mut add = |name, start, len| {
            let next = ids.len() as u32;
            out.push(DeployValue { id: *ids.entry(name).or_insert(next), start, len });
        };
        for (name, sites) in &self.immutable_references {
            sites.iter().for_each(|s| add((false, name), s.start, s.length));
        }
        for i in self.placeholders() {
            add((true, self.object.get(i..i + PLACEHOLDER_LEN).unwrap_or("")), i as u32 / 2, 20);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_functions_and_deploy_time_values() {
        let placeholder = "__$aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa$__";
        let json = format!(
            r#"{{"object": "7f{word}73{placeholder}73{placeholder}",
                "functionDebugData": {{
                    "gone": {{"entryPoint": null, "parameterSlots": 1, "returnSlots": 1}},
                    "kept": {{"entryPoint": 9, "parameterSlots": 2, "returnSlots": 1}}}},
                "immutableReferences": {{"7": [{{"start": 1, "length": 32}}]}}}}"#,
            word = "00".repeat(32),
        );
        let o: Object = serde_json::from_str(&json).unwrap();
        let got: Vec<_> = o.deploy_values().iter().map(|v| (v.id, v.start, v.len)).collect();
        assert_eq!(got, [(0, 1, 32), (1, 34, 20), (1, 55, 20)]);
        let got: Vec<_> = o.functions().into_iter().map(|f| (f.name, f.entry, f.params, f.rets)).collect();
        assert_eq!(got, [("kept".to_string(), 9, 2, 1)]);
        let zeros = |n| vec![0; n];
        assert_eq!(o.code().unwrap(), [vec![0x7f], zeros(32), vec![0x73], zeros(20), vec![0x73], zeros(20)].concat());
    }

    #[test]
    fn gives_each_deploy_time_value_its_own_id() {
        let (a, b) = ("__$aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa$__", "__$bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb$__");
        let json = format!(
            r#"{{"object": "73{a}73{b}73{a}", "immutableReferences": {{
                "3": [{{"start": 100, "length": 32}}, {{"start": 200, "length": 32}}],
                "{a}": [{{"start": 300, "length": 32}}]}}}}"#
        );
        let o: Object = serde_json::from_str(&json).unwrap();
        let got: Vec<_> = o.deploy_values().iter().map(|v| (v.id, v.start, v.len)).collect();
        assert_eq!(got, [(0, 100, 32), (0, 200, 32), (1, 300, 32), (2, 1, 20), (3, 22, 20), (2, 43, 20)]);
    }

    #[test]
    fn refuses_code_that_is_not_hex() {
        let code = |hex: &str| serde_json::from_str::<Object>(&format!(r#"{{"object": "{hex}"}}"#)).unwrap().code();
        assert_eq!(code("6001"), Some(vec![0x60, 1]));
        let odd = "7__$aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa$__3";
        for hex in ["6", "600", "6g", "0x60", "+f", "73__$aaaa", odd] {
            assert_eq!(code(hex), None, "{hex}");
        }
    }

    #[test]
    fn selects_one_contract_compiled_via_ir() {
        let selected = |contract| {
            let input = r#"{"settings": {"viaIR": true, "outputSelection": {"*": {"*": ["abi"]}}}}"#;
            let v: serde_json::Value = serde_json::from_str(&select_outputs(input, contract).unwrap()).unwrap();
            v["settings"]["outputSelection"].clone()
        };
        let wanted = [
            "evm.deployedBytecode.object",
            "evm.deployedBytecode.functionDebugData",
            "evm.deployedBytecode.immutableReferences",
        ];
        assert_eq!(selected("Pool"), serde_json::json!({ "*": { "Pool": wanted } }));
        assert_eq!(selected("a:b/Pool.sol:Pool"), serde_json::json!({ "*": { "Pool": wanted } }));
        for input in ["{}", r#"{"settings": {}}"#, r#"{"settings": {"viaIR": false}}"#] {
            assert!(select_outputs(input, "Pool").is_err());
        }
    }
}
