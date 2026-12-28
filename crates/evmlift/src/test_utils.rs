//! Shared with `tests/`, which includes this file by its path.

use crate::Options;
use crate::lift::FunctionInfo;
use crate::opcode::{self, Spec};
use crate::validate::forbidden_instructions;
use cranelift_codegen::ir;
use std::collections::HashMap;

/// Tests check the generated CLIF too.
pub fn options() -> Options {
    Options { verify_clif: true, ..Options::default() }
}

/// Assemble whitespace separated tokens: opcode names, `0x..` (PUSH of the digits given), `name:` (JUMPDEST) and
/// `@name` (PUSH2 of its position).
pub fn asm(src: &str) -> (Vec<u8>, HashMap<String, u32>) {
    let (mut code, mut labels, mut uses) = (Vec::new(), HashMap::new(), Vec::new());
    for t in src.split_whitespace() {
        if let Some(name) = t.strip_suffix(':') {
            labels.insert(name.to_string(), code.len() as u32);
            code.push(opcode::JUMPDEST);
        } else if let Some(name) = t.strip_prefix('@') {
            uses.push((code.len() + 1, name));
            code.extend([0x61, 0, 0]);
        } else if let Some(hex) = t.strip_prefix("0x") {
            let hex = format!("{}{hex}", if hex.len() % 2 == 1 { "0" } else { "" });
            assert!(hex.len() <= 64);
            code.push(opcode::PUSH0 + (hex.len() / 2) as u8);
            code.extend((0..hex.len()).step_by(2).map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap()));
        } else {
            code.push(op(t));
        }
    }
    for (at, name) in uses {
        code[at..at + 2].copy_from_slice(&u16::try_from(labels[name]).unwrap().to_be_bytes());
    }
    (code, labels)
}

fn op(name: &str) -> u8 {
    for (prefix, first) in [("DUP", opcode::DUP1), ("SWAP", opcode::SWAP1)] {
        if let Some(n) = name.strip_prefix(prefix) {
            return first + n.parse::<u8>().unwrap() - 1;
        }
    }
    let is = |&op: &u8| opcode::info(op, Spec::Osaka).is_some_and(|i| format!("{:?}", i.instruction) == name);
    (0..=255).find(is).unwrap_or_else(|| panic!("unknown opcode {name}"))
}

pub fn function(labels: &HashMap<String, u32>, name: &str, params: u16, rets: u16) -> FunctionInfo {
    FunctionInfo { name: name.to_string(), entry: labels[name], params, rets }
}

pub fn unhex(s: &str) -> Vec<u8> {
    (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect()
}

pub fn check_optimized(f: &ir::Function) {
    assert_eq!(forbidden_instructions(f), [""; 0]);
}
