//! Shared with `tests/`, which includes this file by its path.

use crate::lift::FunctionInfo;
use crate::opcode::{self, Spec};
use cranelift_codegen::ir::{self, Opcode};
use std::collections::HashMap;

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

/// Native code must not trap, and must not jump or call through data.
pub fn check_optimized(f: &ir::Function) {
    for inst in f.layout.blocks().flat_map(|block| f.layout.block_insts(block)) {
        assert!(!is_forbidden(f, inst), "{}", f.dfg.display_inst(inst));
    }
}

/// Whether the instruction may trap, or jumps or calls through data.
fn is_forbidden(f: &ir::Function, inst: ir::Inst) -> bool {
    let data = &f.dfg.insts[inst];
    let opcode = data.opcode();
    let can_trap = match data.memflags_data(&f.dfg) {
        Some(flags) => !flags.notrap(),
        None => opcode.can_trap() || opcode.can_load() || opcode.can_store(),
    };
    let is_direct_call = matches!(opcode, Opcode::Call | Opcode::ReturnCall);
    can_trap || opcode.is_call() && !is_direct_call || opcode == Opcode::BrTable
}

#[cfg(test)]
mod tests {
    use super::*;
    use cranelift_codegen::ir::{AbiParam, InstBuilder, MemFlagsData, Signature, Value, types::*};
    use cranelift_codegen::isa::CallConv;
    use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};

    #[test]
    fn what_is_forbidden() {
        let is_allowed = |write: fn(&mut FunctionBuilder, Value)| {
            let mut signature = Signature::new(CallConv::Tail);
            signature.params = vec![AbiParam::new(I64)];
            let mut f = ir::Function::with_name_signature(ir::UserFuncName::default(), signature);
            let mut context = FunctionBuilderContext::new();
            let mut b = FunctionBuilder::new(&mut f, &mut context);
            let block = b.create_block();
            b.append_block_params_for_function_params(block);
            b.switch_to_block(block);
            let x = b.block_params(block)[0];
            write(&mut b, x);
            !f.layout.block_insts(block).any(|inst| is_forbidden(&f, inst))
        };
        fn callee(b: &mut FunctionBuilder) -> (ir::SigRef, ir::FuncRef) {
            let signature = b.import_signature(Signature::new(CallConv::Tail));
            let name = ir::ExternalName::testcase("callee");
            (signature, b.import_function(ir::ExtFuncData { name, signature, colocated: true, patchable: false }))
        }
        assert!(is_allowed(|b, x| _ = b.ins().load(I64, MemFlagsData::trusted(), x, 0)));
        assert!(is_allowed(|b, x| _ = b.ins().store(MemFlagsData::trusted(), x, x, 0)));
        assert!(is_allowed(|b, _| {
            let callee = callee(b).1;
            b.ins().call(callee, &[]);
            b.ins().return_call(callee, &[]);
        }));
        assert!(!is_allowed(|b, x| _ = b.ins().load(I64, MemFlagsData::new(), x, 0)));
        assert!(!is_allowed(|b, x| _ = b.ins().store(MemFlagsData::new(), x, x, 0)));
        assert!(!is_allowed(|b, x| _ = b.ins().udiv(x, x)));
        assert!(!is_allowed(|b, _| _ = b.ins().debugtrap()));
        assert!(!is_allowed(|b, x| _ = b.ins().trapnz(x, ir::TrapCode::HEAP_OUT_OF_BOUNDS)));
        assert!(!is_allowed(|b, x| {
            let signature = callee(b).0;
            b.ins().call_indirect(signature, x, &[]);
        }));
        assert!(!is_allowed(|b, x| {
            let signature = callee(b).0;
            b.ins().return_call_indirect(signature, x, &[]);
        }));
        assert!(!is_allowed(|b, x| {
            let other = b.create_block();
            let call = b.func.dfg.block_call(other, &[]);
            let table = b.create_jump_table(ir::JumpTableData::new(call, &[]));
            let index = b.ins().ireduce(I32, x);
            b.ins().br_table(index, table);
        }));
    }
}
