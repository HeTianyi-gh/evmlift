//! Checks of generated code that would only slow `compile` down: they fail if evmlift has a bug.

use crate::Options;
use crate::codegen::compile_and_inspect;
use crate::host::Host;
use crate::lift::{Lifted, lift, lift_deployed};
use crate::program::{Error, run_solc};
use cranelift_codegen::ir::{self, Opcode};

/// Compile a contract like `compile`, and list the instructions of the generated code that may trap, or that jump or
/// call through data. There should be none. Does not compare the generated code with the bytecode.
pub fn validate<H: Host>(solc_input: &str, contract: &str, options: &Options) -> Result<Vec<String>, Error> {
    let (code, functions, deploy_values) = run_solc(solc_input, contract, options)?;
    inspect::<H>(&lift(&code, &functions, &deploy_values, options).map_err(Error::NotLiftable)?, options)
}

/// The same for a contract that is compiled like `Artifact::from_deployed`.
pub fn validate_deployed<H: Host>(code: &[u8], options: &Options) -> Result<Vec<String>, Error> {
    inspect::<H>(&lift_deployed(code, options).map_err(Error::NotLiftable)?.0, options)
}

fn inspect<H: Host>(lifted: &Lifted, options: &Options) -> Result<Vec<String>, Error> {
    let options = &Options { verify_clif: true, ..options.clone() };
    let mut forbidden = Vec::new();
    let inspect = |f: &ir::Function| forbidden.extend(forbidden_instructions(f));
    compile_and_inspect::<H>(lifted, options, inspect).map_err(Error::Codegen)?;
    Ok(forbidden)
}

/// Expects CLIF that Cranelift has optimized: before, it holds divisions by constants, for example.
pub fn forbidden_instructions(f: &ir::Function) -> Vec<String> {
    let instructions = f.layout.blocks().flat_map(|block| f.layout.block_insts(block));
    let forbidden = instructions.filter(|&inst| is_forbidden(f, inst));
    forbidden.map(|inst| f.dfg.display_inst(inst).to_string()).collect()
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
