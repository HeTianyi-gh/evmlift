//! Where a block starts, every EVM stack slot that holds data is a Cranelift variable, so only what is read from there
//! on becomes a block parameter.

use crate::Options;
use crate::analysis::{
    CallGraph, EVM_STACK_LIMIT, GasSegment, Maxima, always_fails, evm_memory_at_entry, fold, gas_segments, limbs,
    order_of_copies,
};
use crate::clif::{self, Carry, Word};
use crate::helpers::{self, Ctx, Helper, Operands, Purpose, Status};
use crate::host::{Env, Host};
use crate::lift::{AV, Copy, Edge, Exit, Insn, Lifted, LiftedFn, Limbs, small};
use crate::native_stack::native_stack_left;
use crate::opcode::{self, Instruction, OpInfo};
use crate::unwind::{self, UnwindTable};
use cranelift_codegen::binemit::Reloc;
use cranelift_codegen::entity::SecondaryMap;
use cranelift_codegen::flowgraph::ControlFlowGraph;
use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{
    self, AbiParam, Block, Inst, InstBuilder, InstructionData, MemFlagsData, Opcode, Signature, StackSlot, Value,
    types::*,
};
use cranelift_codegen::isa::CallConv;
use cranelift_codegen::settings::{self, Configurable};
use cranelift_codegen::{CodegenError, CompiledCode};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{FuncId, Linkage, Module, ModuleError, ModuleReloc, default_libcall_names};
use ruint::aliases::U256;
use std::collections::HashMap;
use std::mem::{ManuallyDrop, MaybeUninit, offset_of};
use std::sync::{Arc, OnceLock};

/// A contract's entry point, and what a call needs to know with it. Each deployment has a copy, because finding the
/// entry through a shared pointer would be another cache miss in most calls.
pub struct NativeCode<H> {
    entry: extern "C-unwind" fn(&mut Ctx<H>, u64) -> u64,
    required_native_stack: usize,
    deploy_values: usize,
    _code: Arc<LoadedCode>,
}

struct LoadedCode {
    // Dropped in this order: the tables describe the module's code.
    _unwind_tables: Vec<UnwindTable>,
    _module: OwnedModule,
}

impl<H> Clone for NativeCode<H> {
    fn clone(&self) -> NativeCode<H> {
        NativeCode { _code: self._code.clone(), ..*self }
    }
}

impl<H> NativeCode<H> {
    /// Runs the contract with `gas`. `ctx.status` must be `Running`, and then tells how it ended. Returns the gas left,
    /// which means nothing after a halt. A panic of the host passes through.
    ///
    /// # Panics
    /// If `ctx.deploy_values` lacks a value for a `DeployValue::id` that the contract was lifted with.
    pub fn run(&self, ctx: &mut Ctx<H>, gas: u64) -> u64 {
        assert!(ctx.deploy_values.len() >= self.deploy_values, "a deploy-time value is missing");
        ctx.required_native_stack = self.required_native_stack;
        // Not in the native frames of generated code, so that what it spills stays within reach of short instructions.
        let mut operands = MaybeUninit::uninit();
        ctx.operands = operands.as_mut_ptr();
        if native_stack_left() < self.required_native_stack {
            ctx.status = Status::InternalError;
            return 0;
        }
        (self.entry)(ctx, gas)
    }
}

/// Dropping a `JITModule` does not free its code. Dropping this does.
struct OwnedModule(ManuallyDrop<JITModule>);

// SAFETY: nothing uses the module through a shared reference, and its code is final.
unsafe impl Sync for OwnedModule {}

impl Drop for OwnedModule {
    fn drop(&mut self) {
        // SAFETY: `module` is not used again, and its code only runs while a `NativeCode` that shares it is borrowed.
        unsafe { ManuallyDrop::take(&mut self.0).free_memory() }
    }
}

pub fn compile<H: Host>(lifted: &Lifted, options: &Options) -> Result<NativeCode<H>, String> {
    compile_and_inspect(lifted, options, |_| ())
}

/// `inspect` sees each function after Cranelift has optimized it.
pub fn compile_and_inspect<H: Host>(
    lifted: &Lifted,
    options: &Options,
    inspect: impl FnMut(&ir::Function),
) -> Result<NativeCode<H>, String> {
    let mut flags = settings::builder();
    flags.set("opt_level", &options.opt_level.to_string()).map_err(|e| e.to_string())?;
    flags.set("enable_verifier", &options.verify_clif.to_string()).map_err(|e| e.to_string())?;
    // Not an option: without frame pointers, Cranelift panics on tail calls on x86-64.
    flags.set("preserve_frame_pointers", "true").map_err(|e| e.to_string())?;
    if cfg!(windows) {
        // The system adds pages to a native stack one by one, so a large frame has to touch each of its pages.
        flags.set("enable_probestack", "true").map_err(|e| e.to_string())?;
        flags.set("probestack_strategy", "inline").map_err(|e| e.to_string())?;
    }
    let isa = cranelift_native::builder()?.finish(settings::Flags::new(flags)).map_err(|e| e.to_string())?;
    let mut jit = JITBuilder::with_isa(isa, default_libcall_names());
    let code_size = Arc::new(OnceLock::new());
    if let Some(pool) = &options.code_pool {
        jit.memory_provider(Box::new(pool.memory(code_size.clone())));
    }
    let helpers = helpers::table::<H>();
    for h in &helpers {
        jit.symbol(format!("{:?}", h.purpose), h.address);
    }
    let mut module = OwnedModule(ManuallyDrop::new(JITModule::new(jit)));
    let defined = define_functions(lifted, helpers, options.max_live_ranges, &mut module.0, &code_size, inspect);
    let defined = defined.map_err(|e| format!("{e:?}"))?;
    // SAFETY: `LoadedCode` drops the tables before the module.
    let unwind_tables = defined.unwinding.into_iter().map(|d| unsafe { UnwindTable::register(&module.0, d) });
    let unwind_tables = unwind_tables.collect::<Result<_, _>>().map_err(|e| format!("{e:?}"))?;
    let entry = module.0.get_finalized_function(defined.dispatcher);
    Ok(NativeCode {
        // SAFETY: this is the signature that `Interface` gives the dispatcher.
        entry: unsafe { std::mem::transmute::<*const u8, _>(entry) },
        required_native_stack: options.host_native_stack.saturating_add(defined.native_stack),
        deploy_values: lifted.code.insns.iter().filter_map(|i| i.deploy_value).max().map_or(0, |id| id as usize + 1),
        _code: Arc::new(LoadedCode { _unwind_tables: unwind_tables, _module: module }),
    })
}

struct Defined {
    dispatcher: FuncId,
    unwinding: Vec<unwind::Definition>,
    /// See `CallGraph::native_stack_before_check`.
    native_stack: usize,
}

fn define_functions(
    lifted: &Lifted,
    helpers: Vec<Helper>,
    max_live_ranges: u64,
    module: &mut JITModule,
    code_size: &OnceLock<usize>,
    mut inspect: impl FnMut(&ir::Function),
) -> Result<Defined, ModuleError> {
    let graph = CallGraph::new(lifted);
    let c_convention = module.isa().default_call_conv();
    let maxima = Maxima::new(lifted, &graph.reachable);
    let mut callees = Callees { functions: Vec::new(), helpers: HashMap::new() };
    for h in helpers {
        let id = module.declare_function(
            &format!("{:?}", h.purpose),
            Linkage::Import,
            &helper_signature(&h, c_convention),
        )?;
        callees.helpers.insert(h.purpose, (id, h));
    }
    for (f, function) in lifted.fns.iter().enumerate() {
        let is_dispatcher = f == lifted.dispatcher;
        let interface = Interface::new(function, &maxima, f, graph.needs_evm_stack_base[f] && !is_dispatcher);
        // Rust calls the dispatcher, and Rust has no `Tail` convention.
        let convention = if is_dispatcher { c_convention } else { CallConv::Tail };
        let id = module.declare_function(&format!("f{f}"), Linkage::Local, &interface.signature(convention))?;
        callees.functions.push((id, interface));
    }
    let evm_memory = evm_memory_at_entry(lifted);
    let fails = always_fails(lifted);
    let mut context = module.make_context();
    let mut builder = FunctionBuilderContext::new();
    let mut code = Vec::new();
    let mut unwinding = Vec::new();
    let mut native_frames = vec![0; lifted.fns.len()];
    let mut live_ranges_left = max_live_ranges;
    let mut allocator = Default::default();
    for f in (0..lifted.fns.len()).filter(|&f| graph.reachable[f]) {
        let id = callees.functions[f].0;
        context.func.signature = module.declarations().get_function_decl(id).signature.clone();
        let b = FunctionBuilder::new(&mut context.func, &mut builder);
        Generator::generate(lifted, &graph, &callees, &maxima.at_entry[f], &evm_memory[f], &fails[f], f, module, b);
        // The two halves of `Context::compile`. The optimizer can make live ranges much longer.
        context.optimize(module.isa(), &mut Default::default())?;
        inspect(&context.func);
        let Some(left) = live_ranges_left.checked_sub(live_ranges(&context.func, live_ranges_left)) else {
            let message = "the contract needs more than Options::max_live_ranges";
            return Err(CodegenError::Unsupported(message.into()).into());
        };
        live_ranges_left = left;
        let (dominators, loops) = (&context.domtree, &context.loop_analysis);
        let compiled = module
            .isa()
            .compile_function(&context.func, dominators, loops, &mut allocator, false, &mut Default::default())?
            .apply_params(&context.func.params);
        let relocations = compiled.buffer.relocs().iter().map(|r| ModuleReloc::from_mach_reloc(r, &context.func, id));
        code.push((id, compiled.buffer.min_alignment as u64, compiled.code_buffer().to_vec(), relocations.collect()));
        native_frames[f] = native_frame(&compiled, &context.func);
        unwinding.push(unwind::Definition::new(module, id, &compiled)?);
        module.clear_context(&mut context);
    }
    // Only now, so that a `CodePool` knows the size, and is writable for a short time only.
    // For each call that is relative, cranelift-jit adds 16 bytes, in case that the callee is too far away.
    let size = code.iter().fold(0usize, |end, (_, align, bytes, relocations): &(_, u64, Vec<u8>, Vec<ModuleReloc>)| {
        let relative = relocations.iter().filter(|r| r.kind != Reloc::Abs8).count();
        end.next_multiple_of(*align as usize) + bytes.len() + 16 * relative
    });
    code_size.set(size).unwrap();
    for (id, align, bytes, relocations) in &code {
        module.define_function_bytes(*id, *align, bytes, relocations)?;
    }
    module.finalize_definitions()?;
    let native_stack = graph.native_stack_before_check(&native_frames);
    Ok(Defined { dispatcher: callees.functions[lifted.dispatcher].0, unwinding, native_stack })
}

/// See `Options::max_live_ranges`. Stops early above `limit`.
fn live_ranges(f: &ir::Function, limit: u64) -> u64 {
    let graph = ControlFlowGraph::with_function(f);
    let mut defined_in: SecondaryMap<Value, Option<Block>> = SecondaryMap::new();
    let mut used_in = Vec::new();
    for block in f.layout.blocks() {
        for &value in f.dfg.block_params(block) {
            defined_in[value] = Some(block);
        }
        for inst in f.layout.block_insts(block) {
            // Cranelift makes a constant again wherever it is used.
            if f.dfg.insts[inst].opcode() != Opcode::Iconst {
                for &value in f.dfg.inst_results(inst) {
                    defined_in[value] = Some(block);
                }
            }
            used_in.extend(f.dfg.inst_values(inst).map(|value| (f.dfg.resolve_aliases(value), block)));
        }
    }
    used_in.sort_unstable();
    used_in.dedup();
    let mut sum = 0;
    let mut last_visit: SecondaryMap<Block, Option<Value>> = SecondaryMap::new();
    let mut work = Vec::new();
    for uses in used_in.chunk_by(|a, b| a.0 == b.0) {
        let value = uses[0].0;
        let Some(definition) = defined_in[value] else { continue };
        work.extend(uses.iter().map(|&(_, block)| block));
        while let Some(block) = work.pop() {
            if last_visit[block].replace(value) == Some(value) {
                continue;
            }
            sum += 1;
            if block != definition {
                work.extend(graph.pred_iter(block).map(|predecessor| predecessor.block));
            }
        }
        if sum > limit {
            break;
        }
    }
    sum
}

/// Bytes, rounded up. A function that makes a tail call has room for the callee's arguments from the start. This counts
/// the most that any callee takes, and all arguments, though some are in registers.
fn native_frame(compiled: &CompiledCode, f: &ir::Function) -> usize {
    let arguments = f.dfg.signatures.values().chain([&f.signature]).map(|s| s.params.len()).max().unwrap();
    let below_frame_pointer = compiled.buffer.frame_layout().unwrap().frame_to_fp_offset as usize;
    let frame_pointer_and_return_address = 16;
    below_frame_pointer + frame_pointer_and_return_address + (8 * arguments).next_multiple_of(16)
}

struct Callees {
    /// Indexed like `Lifted::fns`.
    functions: Vec<(FuncId, Interface)>,
    helpers: HashMap<Purpose, (FuncId, Helper)>,
}

fn helper_signature(helper: &Helper, convention: CallConv) -> Signature {
    let mut signature = Signature::new(convention);
    let words = (helper.words > 0) as usize;
    let params = helper.takes_ctx as usize + helper.takes_gas as usize + helper.numbers + words;
    signature.params = vec![AbiParam::new(I64); params];
    signature.returns = vec![AbiParam::new(I64); helper.takes_gas as usize];
    signature
}

/// A callee may have ended the contract, which `Ctx::status` tells. Then its results mean nothing, and the caller has
/// to return as well.
struct Interface {
    /// How many limbs of each parameter are passed. The others are zero.
    params: Vec<usize>,
    /// How many limbs of each result are returned. The others are zero.
    results: Vec<usize>,
    takes_evm_stack_base: bool,
}

impl Interface {
    /// How many `I64` results the `Tail` convention has registers for. Cranelift does not export this number:
    /// - x86-64 has 8: rax, rcx, rdx, rsi, rdi, r8, r9 and r10. See `get_intreg_for_retval` in
    ///   <https://github.com/bytecodealliance/wasmtime/blob/v52.0.0/cranelift/codegen/src/isa/x64/abi.rs#L1127>.
    /// - aarch64 has 6: x2 to x7, because `Tail` reserves x0 and x1. See `compute_arg_locs` in
    ///   <https://github.com/bytecodealliance/wasmtime/blob/v52.0.0/cranelift/codegen/src/isa/aarch64/abi.rs#L178>.
    ///
    /// If a number were too high, Cranelift would fail with "Too many return values to fit in registers". If it were
    /// too low, more results than necessary would go through memory.
    const RESULT_REGISTERS: usize = if cfg!(target_arch = "aarch64") { 6 } else { 8 };

    fn new(f: &LiftedFn, maxima: &Maxima, index: usize, takes_evm_stack_base: bool) -> Interface {
        let limbs = |maxima: &[U256]| maxima.iter().map(|max| limbs(*max)).collect();
        let params = match (&f.info, maxima.at_entry[index].first()) {
            (Some(_), Some(slots)) => limbs(&slots[1..]), // slot 0 is the return address
            _ => Vec::new(),
        };
        Interface { params, results: limbs(&maxima.results[index]), takes_evm_stack_base }
    }

    /// How many results fit in registers, all limbs of each.
    fn register_results(&self) -> usize {
        let mut free = Self::RESULT_REGISTERS;
        self.results.iter().take_while(|&&limbs| free.checked_sub(limbs).map(|left| free = left).is_some()).count()
    }

    fn result_registers(&self) -> usize {
        self.results[..self.register_results()].iter().sum()
    }

    /// These do not fit in registers. They go to native stack that the caller provides.
    fn memory_results(&self) -> usize {
        self.results.len() - self.register_results()
    }

    /// If the results need all registers, the gas left is returned in `Ctx::gas_left` instead.
    fn returns_gas(&self) -> bool {
        self.result_registers() < Self::RESULT_REGISTERS
    }

    /// Takes `Ctx`, the gas left, the EVM stack base, the address for `memory_results`, and the arguments.
    fn signature(&self, convention: CallConv) -> Signature {
        let params = 2 + self.takes_evm_stack_base as usize + (self.memory_results() > 0) as usize;
        let params = params + self.params.iter().sum::<usize>();
        let mut signature = Signature::new(convention);
        signature.params = vec![AbiParam::new(I64); params];
        signature.returns = vec![AbiParam::new(I64); self.returns_gas() as usize + self.result_registers()];
        signature
    }
}

#[derive(Clone, std::marker::Copy)]
enum SlotValue {
    Constant(Limbs),
    Word(Word),
    /// 0 or 1, as an `I8`.
    Flag(Value),
    /// The opposite of a flag.
    NotFlag(Value),
    /// What the slot with this index held where the block starts. Its variables are only read if the value is used.
    AtEntry(usize),
    ReturnAddress,
}

struct Generator<'a, 'b> {
    lifted: &'a Lifted,
    graph: &'a CallGraph,
    callees: &'a Callees,
    current_function: usize,
    module: &'a mut JITModule,
    b: FunctionBuilder<'b>,
    ctx: Value,
    gas: Variable,
    /// EVM stack slots in use below our frame, if `CallGraph::needs_evm_stack_base`.
    evm_stack_base: Option<Value>,
    result_address: Option<Value>,
    slots_at_entry: Vec<[Variable; 4]>,
    /// Indexed by copy and slot. Only limbs that may differ from zero have their variables defined.
    maxima_at_entry: &'a [Vec<U256>],
    /// The copy that `slots_at_entry` belong to. Those that go on after it have no Cranelift block of their own.
    current_copy: usize,
    /// The constant that the last charge took, while its gas segment may still go on in the next copy, and its value.
    open_charge: Option<(Inst, u64)>,
    /// What this gas segment costs, and those before it that only computed, if no charge has taken it yet. Zero while
    /// there is an `open_charge`.
    gas_due: u64,
    /// What is due where each copy starts. `None` if what leads there always pays before: several copies do, which may
    /// owe different amounts, or one that is generated later.
    gas_due_at_entry: Vec<Option<u64>>,
    /// Indexed like `LiftedFn::copies`.
    blocks: Vec<Block>,
    evm_stack: Vec<SlotValue>,
    halts: Vec<(Status, Block)>,
    /// Block that returns to our caller after a callee has ended the contract.
    ended: Option<Block>,
    scratch_slot: Option<StackSlot>,
    /// EVM memory is known to have at least this many bytes.
    evm_memory_end: u64,
    /// The sums of a word and a constant that this block computed.
    sums: HashMap<Word, (Word, u64)>,
    /// The words read from `slots_at_entry` in this block. Reading one again would give other values, although equal
    /// ones, and hide that two pointers have the same base.
    words_at_entry: HashMap<usize, Word>,
    /// The bounds checks of EVM memory that this block made.
    checks: Vec<EvmMemoryCheck>,
    /// The factors of each product that `MUL` gave.
    products: HashMap<Word, [Word; 2]>,
    /// The operands of each difference that `SUB` gave.
    differences: HashMap<Word, [Word; 2]>,
    /// Whether the first word is less than the second, where a carry or borrow tells: solc detects overflow this way.
    less_by_carry: HashMap<[Word; 2], Carry>,
}

/// EVM memory holds `len` bytes from `start` on, which is `first + offset` without wrapping around. `None` is zero.
struct EvmMemoryCheck {
    first: Option<Word>,
    offset: u64,
    start: Option<Word>,
    len: u64,
    /// The constant that decides how many bytes the last check in this gas segment covers. Raising it covers later
    /// accesses too: nothing in a segment observes that EVM memory grows early.
    end: Option<Inst>,
}

impl<'a, 'b> Generator<'a, 'b> {
    fn generate(
        lifted: &'a Lifted,
        graph: &'a CallGraph,
        callees: &'a Callees,
        maxima_at_entry: &'a [Vec<U256>],
        evm_memory_at_entry: &[u64],
        always_fails: &[bool],
        current_function: usize,
        module: &'a mut JITModule,
        mut b: FunctionBuilder<'b>,
    ) {
        let copies = &lifted.fns[current_function].copies;
        let interface = &callees.functions[current_function].1;
        let start = b.create_block();
        b.append_block_params_for_function_params(start);
        b.switch_to_block(start);
        let mut params = b.block_params(start).to_vec().into_iter();
        let mut param = || params.next().unwrap();

        let ctx = param();
        let gas = b.declare_var(I64);
        b.def_var(gas, param());
        let evm_stack_base = match graph.needs_evm_stack_base[current_function] {
            true if interface.takes_evm_stack_base => Some(param()),
            true => Some(b.ins().iconst(I64, 0)),
            false => None,
        };
        let result_address = (interface.memory_results() > 0).then(&mut param);
        let slots = copies.iter().map(|c| c.entry.len()).max().unwrap_or(0);
        let slots_at_entry: Vec<[Variable; 4]> =
            (0..slots).map(|_| std::array::from_fn(|_| b.declare_var(I64))).collect();
        // Slot 0 is the return address.
        for (slot, limbs) in slots_at_entry.iter().skip(1).zip(&interface.params) {
            for limb in &slot[..*limbs] {
                b.def_var(*limb, param());
            }
        }

        let blocks: Vec<Block> = copies.iter().map(|_| b.create_block()).collect();
        let mut g = Generator {
            lifted,
            graph,
            callees,
            current_function,
            module,
            b,
            ctx,
            gas,
            evm_stack_base,
            result_address,
            slots_at_entry,
            maxima_at_entry,
            current_copy: 0,
            open_charge: None,
            gas_due: 0,
            gas_due_at_entry: vec![None; copies.len()],
            blocks,
            evm_stack: Vec::new(),
            halts: Vec::new(),
            ended: None,
            scratch_slot: None,
            evm_memory_end: 0,
            sums: HashMap::new(),
            words_at_entry: HashMap::new(),
            checks: Vec::new(),
            products: HashMap::new(),
            differences: HashMap::new(),
            less_by_carry: HashMap::new(),
        };
        // These include every function that can recurse. For the others, the check in `NativeCode::run` is enough.
        if graph.checks_evm_stack_limit[current_function] {
            let required = g.load_from_ctx(offset_of!(Ctx<()>, required_native_stack));
            g.call_helper(Purpose::NativeStackCheck, &[required]);
        }
        match g.blocks.first() {
            Some(&first) => _ = g.b.ins().jump(first, &[]),
            None => g.end_contract(Status::Success), // no code
        }
        let order = order_of_copies(copies);
        // The places in `order` that lead to each copy.
        let mut predecessors = vec![Vec::new(); copies.len()];
        for (place, &(c, _)) in order.iter().enumerate() {
            match copies[c].exit {
                Exit::Jump(Edge::Copy(next) | Edge::Call { cont: next, .. }) => predecessors[next].push(place),
                Exit::Branch { taken, fall } => [taken, fall].iter().for_each(|&next| predecessors[next].push(place)),
                Exit::Halt | Exit::Jump(_) => {}
            }
        }
        for (place, &(c, _)) in order.iter().enumerate() {
            // Never the first copy, to which the function itself leads too: it is also the first in `order`.
            if matches!(predecessors[c][..], [only] if only < place) {
                g.gas_due_at_entry[c] = Some(0);
            }
        }
        for (place, &(i, goes_on)) in order.iter().enumerate() {
            assert_ne!(evm_memory_at_entry[i], u64::MAX, "the lifter only keeps copies that another one leads to");
            if !goes_on {
                g.evm_memory_end = evm_memory_at_entry[i];
                g.b.switch_to_block(g.blocks[i]);
                // Seal as early as possible: a sealed block with a single predecessor keeps that one's SSA values, so
                // `products` still knows them.
                if predecessors[i].iter().all(|&predecessor| predecessor < place) {
                    g.b.seal_block(g.blocks[i]);
                }
                g.enter_block(i);
            }
            let next_block = g.b.func.dfg.num_blocks();
            g.block_copy(&copies[i], order.get(place + 1).is_some_and(|&(_, goes_on)| goes_on));
            if always_fails[i] {
                if !goes_on {
                    g.b.set_cold_block(g.blocks[i]);
                }
                for block in next_block..g.b.func.dfg.num_blocks() {
                    g.b.set_cold_block(Block::from_u32(block as u32));
                }
            }
        }
        for (status, block) in std::mem::take(&mut g.halts) {
            g.b.switch_to_block(block);
            // The gas left means nothing now. A constant spares the block a parameter.
            let zero = g.b.ins().iconst(I64, 0);
            g.b.def_var(g.gas, zero);
            g.end_contract(status);
        }
        if let Some(block) = g.ended {
            g.b.switch_to_block(block);
            g.return_without_results();
        }
        g.b.seal_all_blocks();
        let config = g.module.target_config();
        g.b.finalize(config);
    }

    fn enter_block(&mut self, copy: usize) {
        self.current_copy = copy;
        self.sums.clear();
        self.words_at_entry.clear();
        self.checks.clear();
        self.open_charge = None;
        self.gas_due = self.gas_due_at_entry[copy].unwrap_or(0);
        self.evm_stack.clear();
        let entry = &self.lifted.fns[self.current_function].copies[copy].entry;
        self.evm_stack.extend(entry.iter().enumerate().map(|(i, v)| match *v {
            AV::Label(pc) => SlotValue::Constant([pc as u64, 0, 0, 0]),
            AV::Const(c) => SlotValue::Constant(c),
            AV::Ret => SlotValue::ReturnAddress,
            _ => SlotValue::AtEntry(i),
        }));
    }

    /// If another copy `goes_on` after this one, leaves everything as it is for that one.
    fn block_copy(&mut self, copy: &Copy, goes_on: bool) {
        for GasSegment { insns, gas, max_evm_stack_height } in gas_segments(self.lifted, copy) {
            self.charge(gas);
            if self.graph.checks_evm_stack_limit[self.current_function] {
                let highest_base = EVM_STACK_LIMIT as i64 - max_evm_stack_height as i64;
                // Signed, because a base can be -1, see `Edge::Diverge`.
                let base = self.evm_stack_base.unwrap();
                let overflow = self.b.ins().icmp_imm_s(IntCC::SignedGreaterThan, base, highest_base);
                self.halt_if(overflow, Status::EvmStackOverflow);
            }
            for ins in &self.lifted.code.insns[insns] {
                self.instruction(ins);
                if opcode::info(ins.op, self.lifted.spec).is_some_and(|info| info.observes_gas) {
                    self.close_evm_memory_checks();
                    self.open_charge = None;
                }
            }
        }
        if goes_on {
            return;
        }
        match copy.exit {
            Exit::Halt => {} // the last instruction ended the contract
            Exit::Jump(edge) => {
                self.charge_gas_due();
                self.follow(edge);
            }
            Exit::Branch { taken, fall } => {
                let (condition, if_set, if_not) = match self.pop() {
                    SlotValue::Flag(flag) => (flag, taken, fall),
                    SlotValue::NotFlag(flag) => (flag, fall, taken),
                    v => {
                        let word = self.word(v);
                        (self.any_bit(word), taken, fall)
                    }
                };
                // If what comes next pays, a block that only computes needs no charge of its own.
                if [taken, fall].iter().all(|&next| self.gas_due_at_entry[next].is_some()) {
                    [taken, fall].iter().for_each(|&next| self.gas_due_at_entry[next] = Some(self.gas_due));
                } else {
                    self.charge_gas_due();
                }
                self.define_slots_at_entry(&[taken, fall]);
                self.b.ins().brif(condition, self.blocks[if_set], &[], self.blocks[if_not], &[]);
            }
        }
    }

    fn follow(&mut self, edge: Edge) {
        match edge {
            Edge::Copy(copy) => self.jump(copy),
            Edge::Call { callee, base, cont } => {
                self.call(callee, base);
                self.jump(cont);
            }
            Edge::TailCall { callee, base: 0 } => {
                // Same results as ours, so the callee can write them for us.
                assert_eq!(
                    self.callees.functions[callee].1.results, self.callees.functions[self.current_function].1.results,
                    "a tail call returns to our caller"
                );
                let args = self.arguments(callee, 0, self.result_address);
                let f = self.module.declare_func_in_func(self.callees.functions[callee].0, self.b.func);
                self.b.ins().return_call(f, &args);
            }
            Edge::TailCall { callee, base } => {
                self.call(callee, base);
                self.return_results();
            }
            Edge::Diverge { callee, base } => {
                self.call_function(callee, base);
                let ended = self.ended_block();
                self.b.ins().jump(ended, &[]);
            }
            Edge::Return => self.return_results(),
        }
    }

    fn return_results(&mut self) {
        let interface = &self.callees.functions[self.current_function].1;
        let mut results = Vec::new();
        for (v, limbs) in self.evm_stack.clone().into_iter().zip(&interface.results) {
            results.push(self.word(v)[..*limbs].to_vec());
        }
        let memory = results.split_off(interface.register_results());
        for (i, limbs) in memory.iter().enumerate() {
            self.store_limbs(self.result_address.unwrap(), i, limbs);
        }
        self.return_(&results.concat());
    }

    fn jump(&mut self, copy: usize) {
        self.define_slots_at_entry(&[copy]);
        self.b.ins().jump(self.blocks[copy], &[]);
    }

    fn define_slots_at_entry(&mut self, next: &[usize]) {
        let copies = &self.lifted.fns[self.current_function].copies;
        let mut limbs_to_define = Vec::new();
        for (i, v) in self.evm_stack.clone().into_iter().enumerate() {
            let needed = next.iter().filter(|&&copy| copies[copy].entry[i] == AV::V);
            let needed = needed.map(|&copy| limbs(self.maxima_at_entry[copy][i])).max().unwrap_or(0);
            // A variable keeps its value.
            let defined = if matches!(v, SlotValue::AtEntry(j) if j == i) { self.limbs_at_entry(i) } else { 0 };
            if defined < needed {
                let word = self.word(v);
                limbs_to_define.extend((defined..needed).map(|limb| (self.slots_at_entry[i][limb], word[limb])));
            }
        }
        // Only now, because `word` reads these variables.
        for (variable, limb) in limbs_to_define {
            self.b.def_var(variable, limb);
        }
    }

    /// How many limbs of a slot may differ from zero where the current block starts.
    fn limbs_at_entry(&self, slot: usize) -> usize {
        limbs(self.maxima_at_entry[self.current_copy][slot])
    }

    fn call(&mut self, callee: usize, base: usize) {
        let (registers, address) = self.call_function(callee, base as isize);
        self.return_if_ended();
        self.evm_stack.truncate(base);
        let interface = &self.callees.functions[callee].1;
        let (in_registers, in_memory) = interface.results.split_at(interface.register_results());
        let mut registers = registers.into_iter();
        for limbs in in_registers {
            let word = self.word_of_limbs(&registers.by_ref().take(*limbs).collect::<Vec<_>>());
            self.evm_stack.push(SlotValue::Word(word));
        }
        for (i, limbs) in in_memory.iter().enumerate() {
            let word = self.load_limbs(address.unwrap(), i, *limbs);
            let word = self.word_of_limbs(&word);
            self.evm_stack.push(SlotValue::Word(word));
        }
    }

    fn call_function(&mut self, callee: usize, base: isize) -> (Vec<Value>, Option<Value>) {
        let (id, interface) = &self.callees.functions[callee];
        let in_memory = interface.memory_results();
        let address = (in_memory > 0).then(|| self.scratch(in_memory));
        let args = self.arguments(callee, base, address);
        let f = self.module.declare_func_in_func(*id, self.b.func);
        let call = self.b.ins().call(f, &args);
        let mut registers = self.b.inst_results(call).to_vec();
        let gas = match interface.returns_gas() {
            true => registers.remove(0),
            false => self.load_from_ctx(offset_of!(Ctx<()>, gas_left)),
        };
        self.b.def_var(self.gas, gas);
        (registers, address)
    }

    /// `base` is the slot of the return address in our frame. The arguments are above it.
    fn arguments(&mut self, callee: usize, base: isize, result_address: Option<Value>) -> Vec<Value> {
        let mut args = vec![self.ctx, self.b.use_var(self.gas)];
        if self.callees.functions[callee].1.takes_evm_stack_base {
            args.push(self.b.ins().iadd_imm_s(self.evm_stack_base.unwrap(), base as i64));
        }
        args.extend(result_address);
        let limbs = &self.callees.functions[callee].1.params;
        for (v, limbs) in self.evm_stack[(base + 1) as usize..].to_vec().into_iter().zip(limbs) {
            args.extend(&self.word(v)[..*limbs]);
        }
        args
    }

    fn return_(&mut self, register_results: &[Value]) {
        let gas = self.b.use_var(self.gas);
        let mut values = Vec::new();
        if self.callees.functions[self.current_function].1.returns_gas() {
            values.push(gas);
        } else {
            self.store_in_ctx(offset_of!(Ctx<()>, gas_left), gas);
        }
        values.extend(register_results);
        self.b.ins().return_(&values);
    }

    /// The cost waits for `charge_gas_due` unless it can join an earlier charge, so that one charge covers much code.
    fn charge(&mut self, cost: u64) {
        if let Some((charge, charged)) = &mut self.open_charge {
            *charged += cost;
            let imm = (*charged as i64).into();
            self.b.func.dfg.insts[*charge] = InstructionData::UnaryImm { opcode: Opcode::Iconst, imm };
            return;
        }
        self.gas_due += cost;
    }

    /// Has to come before anything that shows: an effect, reading the gas left, or an end of the contract that is no
    /// halt. Also before EVM memory grows, since out of gas goes before out of memory.
    fn charge_gas_due(&mut self) {
        let cost = std::mem::take(&mut self.gas_due);
        if cost == 0 {
            return;
        }
        let gas = self.b.use_var(self.gas);
        let constant = self.b.ins().iconst(I64, cost as i64);
        self.open_charge = Some((self.b.func.dfg.value_def(constant).unwrap_inst(), cost));
        let (left, is_short) = self.b.ins().usub_overflow(gas, constant);
        self.halt_if(is_short, Status::OutOfGas);
        self.b.def_var(self.gas, left);
    }

    fn halt(&mut self, status: Status) {
        let halt = self.halt_block(status);
        self.b.ins().jump(halt, &[]);
    }

    fn halt_if(&mut self, condition: Value, status: Status) {
        let halt = self.halt_block(status);
        let next = self.b.create_block();
        self.b.ins().brif(condition, halt, &[], next, &[]);
        self.b.switch_to_block(next);
        self.b.seal_block(next);
    }

    fn halt_block(&mut self, status: Status) -> Block {
        if let Some((_, block)) = self.halts.iter().find(|h| h.0 == status) {
            return *block;
        }
        let block = self.b.create_block();
        self.b.set_cold_block(block);
        self.halts.push((status, block));
        block
    }

    fn end_contract(&mut self, status: Status) {
        let status = self.b.ins().iconst(I64, status as i64);
        self.store_in_ctx(offset_of!(Ctx<()>, status), status);
        self.return_without_results();
    }

    fn return_without_results(&mut self) {
        let zero = self.b.ins().iconst(I64, 0);
        let results = vec![zero; self.callees.functions[self.current_function].1.result_registers()];
        self.return_(&results);
    }

    fn return_if_ended(&mut self) {
        const { assert!(Status::Running as u64 == 0) };
        let status = self.load_from_ctx(offset_of!(Ctx<()>, status));
        let ended = self.ended_block();
        let next = self.b.create_block();
        self.b.ins().brif(status, ended, &[], next, &[]);
        // A cold path that calls a helper stays cold up to where it joins the others.
        if self.b.func.layout.is_cold(self.b.current_block().unwrap()) {
            self.b.set_cold_block(next);
        }
        self.b.switch_to_block(next);
        self.b.seal_block(next);
    }

    fn ended_block(&mut self) -> Block {
        *self.ended.get_or_insert_with(|| {
            let block = self.b.create_block();
            self.b.set_cold_block(block);
            block
        })
    }

    fn instruction(&mut self, ins: &Insn) {
        let Some(info) = opcode::info(ins.op, self.lifted.spec) else {
            return self.halt(Status::InvalidOpcode);
        };
        if let Some(result) = self.fold(info) {
            self.evm_stack.truncate(self.evm_stack.len() - info.inputs as usize);
            self.evm_stack.push(SlotValue::Constant(result.into_limbs()));
            return;
        }
        let result = match info.instruction {
            Instruction::STOP => {
                self.charge_gas_due();
                return self.end_contract(Status::Success);
            }
            Instruction::RETURN | Instruction::SELFDESTRUCT => {
                self.pop_and_call_helper(info);
                return self.end_contract(Status::Success);
            }
            Instruction::REVERT => {
                self.pop_and_call_helper(info);
                return self.end_contract(Status::Revert);
            }
            Instruction::INVALID => return self.halt(Status::InvalidOpcode),
            // The operands of a jump are not data: `Exit` has the target, and `block_copy` pops the condition.
            Instruction::JUMP | Instruction::JUMPI | Instruction::POP => {
                self.pop();
                return;
            }
            Instruction::JUMPDEST => return,
            Instruction::PUSH | Instruction::PUSH0 => match ins.deploy_value {
                None => SlotValue::Constant(ins.imm),
                Some(id) => {
                    let values = self.load_from_ctx(offset_of!(Ctx<()>, deploy_values.start));
                    // Nothing writes to the table, so Cranelift may load each limb only where it is needed.
                    let flags = MemFlagsData::trusted().with_readonly(true).with_can_move(true);
                    let offset = |limb| 32 * id as i32 + 8 * limb;
                    SlotValue::Word([0, 1, 2, 3].map(|limb| self.b.ins().load(I64, flags, values, offset(limb))))
                }
            },
            Instruction::DUP => self.evm_stack[self.evm_stack.len() - info.inputs as usize],
            Instruction::SWAP => {
                let top = self.evm_stack.len() - 1;
                self.evm_stack.swap(top, top + 1 - info.inputs as usize);
                return;
            }

            Instruction::ADD => self.add(),
            Instruction::MUL => {
                let (x, y) = (self.pop_word(), self.pop_word());
                let product = clif::emit_u256_mul(&mut self.b, x, y);
                self.products.insert(product, [x, y]);
                SlotValue::Word(product)
            }
            Instruction::DIV | Instruction::SDIV => self.division(info.instruction),
            Instruction::SUB => {
                let (x, y) = (self.pop_word(), self.pop_word());
                let (difference, borrow) = clif::emit_u256_sub(&mut self.b, x, y);
                self.differences.insert(difference, [x, y]);
                self.less_by_carry.insert([x, difference], borrow);
                SlotValue::Word(difference)
            }
            Instruction::AND => self.binary(clif::emit_u256_and),
            Instruction::OR => self.binary(clif::emit_u256_or),
            Instruction::XOR => self.binary(clif::emit_u256_xor),
            Instruction::BYTE => self.binary(clif::emit_u256_byte),
            Instruction::SHL => self.binary(clif::emit_u256_shl),
            Instruction::SHR => self.binary(clif::emit_u256_shr),
            Instruction::SAR => self.binary(clif::emit_u256_sar),
            Instruction::NOT => {
                let x = self.pop_word();
                SlotValue::Word(clif::emit_u256_not(&mut self.b, x))
            }
            Instruction::CLZ => {
                let x = self.pop_word();
                SlotValue::Word(clif::emit_u256_clz(&mut self.b, x))
            }
            Instruction::LT => self.less(|x, y| [x, y]),
            Instruction::GT => self.less(|x, y| [y, x]),
            Instruction::SLT => self.comparison(clif::emit_u256_slt),
            Instruction::SGT => self.comparison(|b, x, y| clif::emit_u256_slt(b, y, x)),
            Instruction::EQ => self.comparison(clif::emit_u256_eq),
            Instruction::ISZERO => match self.pop() {
                SlotValue::Flag(flag) => SlotValue::NotFlag(flag),
                SlotValue::NotFlag(flag) => SlotValue::Flag(flag),
                v => {
                    let x = self.word(v);
                    let any = self.any_bit(x);
                    SlotValue::Flag(self.b.ins().icmp_imm_s(IntCC::Equal, any, 0))
                }
            },
            Instruction::SIGNEXTEND if let Some(&SlotValue::Constant(index)) = self.evm_stack.last() => {
                self.pop();
                let x = self.pop_word();
                SlotValue::Word(clif::emit_u256_signextend(&mut self.b, index, x))
            }

            Instruction::MLOAD => {
                let offset = self.pop_word();
                let (pointer, offset) = self.evm_memory(info.instruction, offset);
                SlotValue::Word(clif::emit_u256_load_big_endian(&mut self.b, pointer, offset))
            }
            Instruction::MSTORE => {
                let (offset, x) = (self.pop_word(), self.pop_word());
                let (pointer, offset) = self.evm_memory(info.instruction, offset);
                return clif::emit_u256_store_big_endian(&mut self.b, pointer, offset, x);
            }
            Instruction::MSTORE8 => {
                let (offset, x) = (self.pop_word(), self.pop_word());
                let (pointer, offset) = self.evm_memory(info.instruction, offset);
                return clif::emit_u256_store_lowest_byte(&mut self.b, pointer, offset, x);
            }
            Instruction::CALLDATALOAD => self.calldataload(),
            Instruction::MSIZE => {
                self.close_evm_memory_checks();
                self.u64_in_ctx(offset_of!(Ctx<()>, memory.size))
            }
            Instruction::CALLDATASIZE => self.u64_in_ctx(offset_of!(Ctx<()>, input.len)),
            Instruction::RETURNDATASIZE => self.u64_in_ctx(offset_of!(Ctx<()>, returndata_len)),
            Instruction::CODESIZE => self.u64_in_ctx(offset_of!(Ctx<()>, code.len)),

            Instruction::ADDRESS => self.evm_address_in(self.ctx, offset_of!(Ctx<()>, address)),
            Instruction::CALLER => self.evm_address_in(self.ctx, offset_of!(Ctx<()>, caller)),
            Instruction::CALLVALUE => self.word_in(self.ctx, offset_of!(Ctx<()>, value)),
            Instruction::ORIGIN => {
                let env = self.load_from_ctx(offset_of!(Ctx<()>, env));
                self.evm_address_in(env, offset_of!(Env, origin))
            }
            Instruction::COINBASE => {
                let env = self.load_from_ctx(offset_of!(Ctx<()>, env));
                self.evm_address_in(env, offset_of!(Env, coinbase))
            }
            Instruction::GASPRICE => self.word_in_env(offset_of!(Env, gas_price)),
            Instruction::TIMESTAMP => self.word_in_env(offset_of!(Env, timestamp)),
            Instruction::NUMBER => self.word_in_env(offset_of!(Env, number)),
            Instruction::PREVRANDAO => self.word_in_env(offset_of!(Env, prevrandao)),
            Instruction::GASLIMIT => self.word_in_env(offset_of!(Env, gas_limit)),
            Instruction::CHAINID => self.word_in_env(offset_of!(Env, chain_id)),
            Instruction::BASEFEE => self.word_in_env(offset_of!(Env, base_fee)),
            Instruction::BLOBBASEFEE => self.word_in_env(offset_of!(Env, blob_base_fee)),
            Instruction::PC => SlotValue::Constant([ins.pc as u64, 0, 0, 0]),
            Instruction::GAS => {
                self.charge_gas_due();
                let gas = self.b.use_var(self.gas);
                SlotValue::Word(clif::emit_u256_from_u64(&mut self.b, gas))
            }
            // No `_`: a new instruction must not compile until this function handles it.
            Instruction::MOD
            | Instruction::SMOD
            | Instruction::ADDMOD
            | Instruction::MULMOD
            | Instruction::SIGNEXTEND
            | Instruction::EXP
            | Instruction::SLOAD
            | Instruction::SSTORE
            | Instruction::KECCAK256
            | Instruction::BALANCE
            | Instruction::CALLDATACOPY
            | Instruction::CODECOPY
            | Instruction::EXTCODESIZE
            | Instruction::EXTCODECOPY
            | Instruction::RETURNDATACOPY
            | Instruction::EXTCODEHASH
            | Instruction::BLOCKHASH
            | Instruction::SELFBALANCE
            | Instruction::BLOBHASH
            | Instruction::TLOAD
            | Instruction::TSTORE
            | Instruction::MCOPY
            | Instruction::LOG0
            | Instruction::LOG1
            | Instruction::LOG2
            | Instruction::LOG3
            | Instruction::LOG4
            | Instruction::CREATE
            | Instruction::CALL
            | Instruction::CALLCODE
            | Instruction::DELEGATECALL
            | Instruction::CREATE2
            | Instruction::STATICCALL => {
                self.pop_and_call_helper(info);
                if info.outputs == 0 {
                    return;
                }
                let result = self.operands(1);
                self.word_in(result, 0)
            }
        };
        self.evm_stack.push(result);
    }

    fn fold(&self, info: &OpInfo) -> Option<U256> {
        let operands = self.evm_stack[self.evm_stack.len() - info.inputs as usize..].iter().rev();
        let constant = |v: &SlotValue| match v {
            SlotValue::Constant(c) => Some(U256::from_limbs(*c)),
            _ => None,
        };
        fold(info.instruction, &operands.map(constant).collect::<Option<Vec<_>>>()?)
    }

    fn binary(&mut self, emit: impl FnOnce(&mut FunctionBuilder<'b>, Word, Word) -> Word) -> SlotValue {
        let (x, y) = (self.pop_word(), self.pop_word());
        SlotValue::Word(emit(&mut self.b, x, y))
    }

    fn division(&mut self, instruction: Instruction) -> SlotValue {
        let (x, y) = (self.pop_word(), self.pop_word());
        // To detect overflow, solc divides a product by one of its factors.
        let other_factor = match self.products.get(&x) {
            Some(&[factor, other]) | Some(&[other, factor]) if factor == y => Some(other),
            _ => None,
        };
        let is_signed = instruction == Instruction::SDIV;
        let (quotient, is_right) = match (other_factor, clif::u256_constant(&self.b, y)) {
            (Some(other), _) if is_signed => clif::emit_u256_sdiv_product(&mut self.b, y, other),
            (Some(other), _) => clif::emit_u256_div_product(&mut self.b, y, other),
            (None, Some([low, high, 0, 0])) if low | high != 0 => {
                let d = u128::from(high) << 64 | u128::from(low);
                match is_signed {
                    true => clif::emit_u256_sdiv_constant(&mut self.b, x, d),
                    false => clif::emit_u256_div_constant(&mut self.b, x, d),
                }
            }
            _ => return SlotValue::Word(self.call_division_helper(instruction, x, y)),
        };
        let (large, next) = (self.b.create_block(), self.b.create_block());
        self.b.set_cold_block(large);
        let result = std::array::from_fn(|_| self.b.append_block_param(next, I64));
        self.b.ins().brif(is_right, next, &quotient.map(Into::into), large, &[]);

        self.b.switch_to_block(large);
        self.b.seal_block(large);
        let word = self.call_division_helper(instruction, x, y);
        self.b.ins().jump(next, &word.map(Into::into));

        self.b.switch_to_block(next);
        self.b.seal_block(next);
        SlotValue::Word(result)
    }

    fn call_division_helper(&mut self, instruction: Instruction, x: Word, y: Word) -> Word {
        let address = self.operands(2);
        self.store_words(address, &[x, y]);
        self.call_helper(instruction, &[address]);
        let result = self.operands(1);
        self.load_word(result, 0)
    }

    fn less(&mut self, order: impl FnOnce(Word, Word) -> [Word; 2]) -> SlotValue {
        let [x, y] = order(self.pop_word(), self.pop_word());
        SlotValue::Flag(match self.less_by_carry.get(&[x, y]) {
            Some(Some(carry)) => *carry,
            Some(None) => self.b.ins().iconst(I8, 0),
            None => clif::emit_u256_lt(&mut self.b, x, y),
        })
    }

    /// Not zero if any bit of `x` is set.
    fn any_bit(&mut self, x: Word) -> Value {
        // Whether two words differ takes no borrow from limb to limb.
        let x = match self.differences.get(&x) {
            Some(&[x, y]) => clif::emit_u256_xor(&mut self.b, x, y),
            None => x,
        };
        clif::emit_any_bit(&mut self.b, &x)
    }

    fn comparison(&mut self, emit: impl FnOnce(&mut FunctionBuilder<'b>, Word, Word) -> Value) -> SlotValue {
        let (x, y) = (self.pop_word(), self.pop_word());
        SlotValue::Flag(emit(&mut self.b, x, y))
    }

    /// The result, if there is one, is then at `operands(1)`.
    fn pop_and_call_helper(&mut self, info: &OpInfo) {
        let Helper { numbers, words, takes_ctx, .. } = self.callees.helpers[&info.instruction.into()].1;
        assert_eq!(words, (info.inputs as usize - numbers).max(info.outputs as usize));
        if takes_ctx {
            self.charge_gas_due();
        }
        let mut arguments = Vec::new();
        for _ in 0..numbers {
            let operand = self.pop_word();
            arguments.push(clif::emit_u64_saturating(&mut self.b, operand));
        }
        let operands: Vec<Word> = (numbers..info.inputs as usize).map(|_| self.pop_word()).collect();
        let pointer = (words > 0).then(|| self.operands(words));
        match pointer {
            Some(pointer) if takes_ctx => self.store_words_in_pairs(pointer, &operands),
            Some(pointer) => self.store_words(pointer, &operands),
            None => {}
        }
        arguments.extend(pointer);
        self.call_helper(info.instruction, &arguments);
    }

    /// `last_arguments` follow `Ctx` and the gas left.
    fn call_helper(&mut self, purpose: impl Into<Purpose>, last_arguments: &[Value]) {
        let (id, helper) = &self.callees.helpers[&purpose.into()];
        let f = self.module.declare_func_in_func(*id, self.b.func);
        let mut arguments = Vec::new();
        if helper.takes_ctx {
            arguments.push(self.ctx);
        }
        if helper.takes_gas {
            arguments.push(self.b.use_var(self.gas));
        }
        arguments.extend(last_arguments);
        let call = self.b.ins().call(f, &arguments);
        if helper.takes_gas {
            let left = self.b.inst_results(call)[0];
            self.b.def_var(self.gas, left);
            self.return_if_ended();
        }
    }

    fn add(&mut self) -> SlotValue {
        let (x, y) = (self.pop_word(), self.pop_word());
        let (sum, carry) = clif::emit_u256_add(&mut self.b, x, y);
        self.less_by_carry.extend([([sum, x], carry), ([sum, y], carry)]);
        for (x, y) in [(x, y), (y, x)] {
            if let Some(y) = clif::u256_constant(&self.b, y).and_then(small) {
                let (x, before) = self.sums.get(&x).copied().unwrap_or((x, 0));
                if let Some(offset) = small([before + y, 0, 0, 0]) {
                    self.sums.insert(sum, (x, offset));
                }
            }
        }
        SlotValue::Word(sum)
    }

    /// From here on, growing EVM memory earlier than the contract does could be observed.
    fn close_evm_memory_checks(&mut self) {
        self.checks.iter_mut().for_each(|check| check.end = None);
    }

    /// Pointer to the EVM memory that `instruction` accesses at `offset`, as a base and an offset from it. Grows the
    /// EVM memory if it does not hold these bytes yet.
    fn evm_memory(&mut self, instruction: Instruction, offset: Word) -> (Value, i32) {
        let (first, constant) = match clif::u256_constant(&self.b, offset).and_then(small) {
            Some(constant) => (None, constant),
            None => self.sums.get(&offset).map_or((Some(offset), 0), |&(first, constant)| (Some(first), constant)),
        };
        // Not one that starts at a higher offset, because from there down to this one, the address may wrap around.
        let known = self.checks.iter().rposition(|c| c.first == first && c.offset <= constant);
        let i = known.unwrap_or(self.checks.len());
        if known.is_none() {
            self.checks.push(match first {
                None => EvmMemoryCheck { first, offset: 0, start: None, len: self.evm_memory_end, end: None },
                Some(_) => EvmMemoryCheck { first, offset: constant, start: Some(offset), len: 0, end: None },
            });
        }
        let EvmMemoryCheck { offset: checked, start, len, end, .. } = self.checks[i];
        let from_start = constant - checked;
        let needed = from_start + instruction.evm_memory_access().unwrap();
        if needed > len {
            let end = match end {
                Some(end) => {
                    let imm = (needed as i64).into();
                    self.b.func.dfg.insts[end] = InstructionData::UnaryImm { opcode: Opcode::Iconst, imm };
                    end
                }
                None => self.check_evm_memory(instruction, start, needed, len > 0),
            };
            self.checks[i].len = needed;
            self.checks[i].end = Some(end);
        }
        let first_byte = self.load_from_ctx(offset_of!(Ctx<()>, memory.first_byte));
        let pointer = start.map_or(first_byte, |start| self.b.ins().iadd(first_byte, start[0]));
        (pointer, from_start as i32)
    }

    /// Grows EVM memory if it does not hold `len` bytes from `start` on. Returns the instruction with the constant
    /// `len`.
    fn check_evm_memory(&mut self, instruction: Instruction, start: Option<Word>, len: u64, holds_start: bool) -> Inst {
        self.charge_gas_due();
        let (next, grow_with_helper) = (self.b.create_block(), self.b.create_block());
        self.b.set_cold_block(grow_with_helper);
        let len = self.b.ins().iconst(I64, len as i64);
        let mut end = len;
        let mut is_far = None;
        if let Some(start) = start {
            end = self.b.ins().iadd(start[0], len);
            if !holds_start {
                let far = clif::emit_is_far(&mut self.b, start);
                let near = self.b.create_block();
                self.b.ins().brif(far, grow_with_helper, &[], near, &[]);
                self.b.switch_to_block(near);
                is_far = Some(far);
            }
        }
        let size = self.load_from_ctx(offset_of!(Ctx<()>, memory.size));
        let must_grow = self.b.ins().icmp(IntCC::UnsignedGreaterThan, end, size);
        if instruction == Instruction::MLOAD {
            // Contracts read what they have written, so this hardly ever grows EVM memory, even with the later accesses
            // that share this check.
            self.b.ins().brif(must_grow, grow_with_helper, &[], next, &[]);
        } else {
            let grow = self.b.create_block();
            self.b.ins().brif(must_grow, grow, &[], next, &[]);
            self.b.switch_to_block(grow);
            self.grow_evm_memory(end, grow_with_helper);
            self.b.ins().jump(next, &[]);
        }

        self.b.switch_to_block(grow_with_helper);
        if let Some(far) = is_far {
            // No gas pays for this much, so this ends the contract.
            let highest = self.b.ins().iconst(I64, -1);
            end = self.b.ins().select(far, highest, end);
        }
        self.call_helper(instruction, &[end]);
        self.b.ins().jump(next, &[]);
        self.b.switch_to_block(next);
        self.b.func.dfg.value_def(len).unwrap_inst()
    }

    /// Grows EVM memory to `end` bytes and charges the same as `helpers::grow`. Goes to `grow_with_helper` instead if
    /// that is beyond what is zero already. Contracts grow it often, so this is inline.
    fn grow_evm_memory(&mut self, end: Value, grow_with_helper: Block) {
        // Does not wrap around: `end` is less than 2^63 + 2^31. `start` in `check_evm_memory` is below 2^63, since it
        // is not far, or was not when it was checked before. `len` is a `small` constant and the length of an access.
        let rounded_up = self.b.ins().iadd_imm_s(end, 31);
        let size = self.b.ins().band_imm_s(rounded_up, -32);
        let zero_len = self.load_from_ctx(offset_of!(Ctx<()>, memory.zero_len));
        let is_beyond = self.b.ins().icmp(IntCC::UnsignedGreaterThan, size, zero_len);
        let within = self.b.create_block();
        self.b.ins().brif(is_beyond, grow_with_helper, &[], within, &[]);

        self.b.switch_to_block(within);
        // Does not overflow either, see `memory::MAX_REGION`.
        let words = self.b.ins().ushr_imm_u(size, 5);
        let linear = self.b.ins().imul_imm_s(words, 3);
        let square = self.b.ins().imul(words, words);
        let quadratic = self.b.ins().ushr_imm_u(square, 9);
        let total = self.b.ins().iadd(linear, quadratic);
        let paid = self.load_from_ctx(offset_of!(Ctx<()>, memory.gas));
        let cost = self.b.ins().isub(total, paid);
        let gas = self.b.use_var(self.gas);
        let (left, is_short) = self.b.ins().usub_overflow(gas, cost);
        self.halt_if(is_short, Status::OutOfGas);
        self.b.def_var(self.gas, left);
        self.store_in_ctx(offset_of!(Ctx<()>, memory.gas), total);
        self.store_in_ctx(offset_of!(Ctx<()>, memory.size), size);
    }

    fn calldataload(&mut self) -> SlotValue {
        let offset = self.pop_word();
        let far = clif::emit_is_far(&mut self.b, offset);
        let (near, past_input) = (self.b.create_block(), self.b.create_block());
        let (within, next) = (self.b.create_block(), self.b.create_block());
        self.b.set_cold_block(past_input);
        let result = std::array::from_fn(|_| self.b.append_block_param(next, I64));
        if clif::constant(&self.b, far) == Some(0) {
            self.b.ins().jump(near, &[]);
        } else {
            self.b.ins().brif(far, past_input, &[], near, &[]);
        }
        self.b.switch_to_block(near);
        let end = self.b.ins().iadd_imm_s(offset[0], 32);
        let len = self.load_from_ctx(offset_of!(Ctx<()>, input.len));
        let reaches_past_input = self.b.ins().icmp(IntCC::UnsignedGreaterThan, end, len);
        self.b.ins().brif(reaches_past_input, past_input, &[], within, &[]);

        self.b.switch_to_block(within);
        let input = self.load_from_ctx(offset_of!(Ctx<()>, input.start));
        let pointer = self.b.ins().iadd(input, offset[0]);
        let word = clif::emit_u256_load_big_endian(&mut self.b, pointer, 0);
        self.b.ins().jump(next, &word.map(Into::into));

        self.b.switch_to_block(past_input);
        let address = self.operands(1);
        self.store_words(address, &[offset]);
        self.call_helper(Instruction::CALLDATALOAD, &[address]);
        let word = self.load_word(address, 0);
        self.b.ins().jump(next, &word.map(Into::into));

        self.b.switch_to_block(next);
        SlotValue::Word(result)
    }

    /// `field` is an offset in `Ctx<()>`, which is laid out like the `Ctx` of any host.
    fn load_from_ctx(&mut self, field: usize) -> Value {
        self.b.ins().load(I64, MemFlagsData::trusted(), self.ctx, field as i32)
    }

    fn store_in_ctx(&mut self, field: usize, value: Value) {
        self.b.ins().store(MemFlagsData::trusted(), value, self.ctx, field as i32);
    }

    fn u64_in_ctx(&mut self, field: usize) -> SlotValue {
        let value = self.load_from_ctx(field);
        SlotValue::Word(clif::emit_u256_from_u64(&mut self.b, value))
    }

    fn word_in_env(&mut self, field: usize) -> SlotValue {
        let env = self.load_from_ctx(offset_of!(Ctx<()>, env));
        self.word_in(env, field)
    }

    fn word_in(&mut self, pointer: Value, offset: usize) -> SlotValue {
        let pointer = self.b.ins().iadd_imm_s(pointer, offset as i64);
        SlotValue::Word(self.load_word(pointer, 0))
    }

    fn evm_address_in(&mut self, pointer: Value, offset: usize) -> SlotValue {
        let pointer = self.b.ins().iadd_imm_s(pointer, offset as i64);
        SlotValue::Word(clif::emit_u256_load_evm_address(&mut self.b, pointer))
    }

    fn pop(&mut self) -> SlotValue {
        self.evm_stack.pop().expect("the lifter refuses underflow")
    }

    fn pop_word(&mut self) -> Word {
        let v = self.pop();
        self.word(v)
    }

    fn word(&mut self, v: SlotValue) -> Word {
        match v {
            SlotValue::Constant(c) => clif::emit_u256_constant(&mut self.b, c),
            SlotValue::Word(word) => word,
            SlotValue::Flag(flag) => clif::emit_u256_from_flag(&mut self.b, flag),
            SlotValue::NotFlag(flag) => {
                let flag = self.b.ins().bxor_imm_u(flag, 1);
                clif::emit_u256_from_flag(&mut self.b, flag)
            }
            SlotValue::AtEntry(i) => {
                if let Some(word) = self.words_at_entry.get(&i) {
                    return *word;
                }
                let limbs = self.slots_at_entry[i][..self.limbs_at_entry(i)].to_vec();
                let limbs: Vec<Value> = limbs.into_iter().map(|limb| self.b.use_var(limb)).collect();
                let word = self.word_of_limbs(&limbs);
                self.words_at_entry.insert(i, word);
                word
            }
            SlotValue::ReturnAddress => unreachable!("the lifter refuses return addresses as data"),
        }
    }

    /// Only valid until the next call of this function, because all callers share one native stack slot.
    fn scratch(&mut self, words: usize) -> Value {
        let new = || ir::StackSlotData::new(ir::StackSlotKind::ExplicitSlot, 0, 3);
        let slot = *self.scratch_slot.get_or_insert_with(|| self.b.create_sized_stack_slot(new()));
        let size = &mut self.b.func.sized_stack_slots[slot].size;
        *size = (*size).max(32 * words as u32);
        self.b.ins().stack_addr(I64, slot, 0)
    }

    /// Where to put this many operands for a helper, which returns its result there too. Any call may overwrite it.
    /// Asking again after the call spares a register that keeps its value across the call.
    fn operands(&mut self, words: usize) -> Value {
        assert!(32 * words <= size_of::<Operands>());
        self.load_from_ctx(offset_of!(Ctx<()>, operands))
    }

    /// The limbs above these are zero.
    fn word_of_limbs(&mut self, limbs: &[Value]) -> Word {
        std::array::from_fn(|i| limbs.get(i).copied().unwrap_or_else(|| self.b.ins().iconst(I64, 0)))
    }

    fn store_words(&mut self, address: Value, words: &[Word]) {
        words.iter().enumerate().for_each(|(i, word)| self.store_limbs(address, i, word));
    }

    fn store_limbs(&mut self, address: Value, index: usize, limbs: &[Value]) {
        for (i, limb) in limbs.iter().enumerate() {
            self.b.ins().store(MemFlagsData::trusted(), *limb, address, (32 * index + 8 * i) as i32);
        }
    }

    /// Two limbs per store, for helpers that pass words on to the host: Rust copies them by 16 bytes. A CPU forwards a
    /// store to a later load only if it covers the whole load. Otherwise the load waits until everything before the
    /// stores has finished.
    fn store_words_in_pairs(&mut self, address: Value, words: &[Word]) {
        for (i, pair) in words.as_flattened().chunks(2).enumerate() {
            let mut limbs = self.b.ins().scalar_to_vector(I64X2, pair[0]); // the other limb is zero
            if clif::constant(&self.b, pair[1]) != Some(0) {
                limbs = self.b.ins().insertlane(limbs, pair[1], 1);
            }
            self.b.ins().store(MemFlagsData::trusted(), limbs, address, 16 * i as i32);
        }
    }

    fn load_word(&mut self, address: Value, index: usize) -> Word {
        self.load_limbs(address, index, 4).try_into().unwrap()
    }

    fn load_limbs(&mut self, address: Value, index: usize, limbs: usize) -> Vec<Value> {
        let offset = |limb| (32 * index + 8 * limb) as i32;
        (0..limbs).map(|i| self.b.ins().load(I64, MemFlagsData::trusted(), address, offset(i))).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DeployValue;
    use crate::EvmMemory;
    use crate::helpers::tests::{ADDRESS, ANSWER, Asked, CALLER, Mock, with_ctx};
    use crate::host::Address;
    use crate::lift::lift;
    use crate::test_utils::{self, asm, check_optimized, function};
    use ruint::aliases::U256;

    // Contracts report values with SSTORE, which the mock host records. It says that every slot is warm and zero.

    const GAS: u64 = 1_000_000;

    /// Name, arguments and results.
    type Function = (&'static str, u16, u16);

    #[derive(Debug, PartialEq)]
    struct End {
        status: Status,
        /// 0 after a halt, whatever `run` returned.
        gas_left: u64,
        stored: Vec<(u64, U256)>,
    }

    fn compile_checked(lifted: &Lifted, options: &Options) -> NativeCode<Mock> {
        compile_and_inspect(lifted, options, check_optimized).unwrap()
    }

    fn compile_bytes(code: &[u8], functions: &[crate::FunctionInfo]) -> NativeCode<Mock> {
        let options = &test_utils::options();
        compile_checked(&lift(code, functions, &[], options).unwrap(), options)
    }

    fn compile_asm(src: &str, functions: &[Function]) -> NativeCode<Mock> {
        let (code, labels) = asm(src);
        let functions: Vec<_> = functions.iter().map(|&(name, p, r)| function(&labels, name, p, r)).collect();
        compile_bytes(&code, &functions)
    }

    fn run(contract: &NativeCode<Mock>, gas: u64) -> End {
        run_with(contract, gas, |_| {})
    }

    fn run_with(contract: &NativeCode<Mock>, gas: u64, prepare: impl FnOnce(&mut Ctx<Mock>)) -> End {
        let mut end = None;
        with_ctx(|ctx| {
            prepare(ctx);
            let gas_left = contract.run(ctx, gas);
            let gas_left = if ctx.status == Status::Success { gas_left } else { 0 };
            let stored = ctx.host.asked.iter().filter_map(|asked| match asked {
                Asked::Sstore(address, key, value) => {
                    assert_eq!(*address, ADDRESS);
                    Some((key.to(), *value))
                }
                _ => None,
            });
            end = Some(End { status: ctx.status, gas_left, stored: stored.collect() });
        });
        end.unwrap()
    }

    fn stored(src: &str, functions: &[Function]) -> Vec<(u64, U256)> {
        let end = run(&compile_asm(src, functions), GAS);
        assert_eq!(end.status, Status::Success, "{src}");
        end.stored
    }

    fn check_cost(src: &str, functions: &[Function], cost: u64) {
        let contract = compile_asm(src, functions);
        for left in [0, 1, GAS] {
            assert_eq!(run(&contract, cost + left), End { status: Status::Success, gas_left: left, stored: vec![] });
        }
        for gas in 0..cost {
            assert_eq!(run(&contract, gas), End { status: Status::OutOfGas, gas_left: 0, stored: vec![] }, "{gas}");
        }
    }

    fn word(n: u64) -> U256 {
        U256::from(n)
    }

    /// Pushes `x` in a way that only the running contract can tell: the mock's call data ends before 0x100, so what is
    /// read there is zero.
    fn at_run_time(x: &U256) -> String {
        format!("0x{x:x} 0x100 CALLDATALOAD XOR ")
    }

    /// A word with four different limbs, so that a test notices if they change places.
    fn wide(n: u64) -> U256 {
        U256::from_limbs([n, n + 1, n + 2, n + 3])
    }

    #[test]
    fn divisions() {
        let one = U256::ONE;
        let near_powers = [0, 1, 2, 63, 64, 65, 126, 127, 128, 129, 191, 192, 254, 255]
            .map(|n| one << n)
            .into_iter()
            .flat_map(|x: U256| [x - one, x, x + one].into_iter().flat_map(|x| [x, x.wrapping_neg()]));
        let others = [10_u64.pow(18), 0x0123456789abcdef, 3].map(word).into_iter();
        let others = others.flat_map(|x: U256| [x, x.wrapping_mul(x), x.wrapping_mul(x) << 90, x.wrapping_neg()]);
        let numbers: Vec<U256> = near_powers.chain(others).collect();
        let magnitude = |x: U256| if x.bit(255) { x.wrapping_neg() } else { x };
        let div = |x: U256, y: U256| x.checked_div(y).unwrap_or(U256::ZERO);
        let sdiv = |x: U256, y: U256| {
            let quotient = div(magnitude(x), magnitude(y));
            if x.bit(255) != y.bit(255) { quotient.wrapping_neg() } else { quotient }
        };
        type Division<'a> = &'a dyn Fn(U256, U256) -> U256;
        for (name, divide) in [("DIV", &div as Division), ("SDIV", &sdiv)] {
            let load = "0x20 CALLDATALOAD 0x0 CALLDATALOAD";
            // Divide x by y, and their product by each. The second time, a branch comes between product and division.
            let src = format!(
                "{load} {name} 0x0 SSTORE {load} DUP2 DUP2 MUL {name} 0x1 SSTORE \
                 {load} DUP2 DUP2 MUL CALLVALUE @other JUMPI DUP3 SWAP1 {name} 0x2 SSTORE STOP other: STOP"
            );
            let contract = compile_asm(&src, &[]);
            for &x in &numbers {
                for &y in &numbers {
                    let input: &[u8] = [x.to_be_bytes::<32>(), y.to_be_bytes()].concat().leak();
                    let end = run_with(&contract, GAS, |ctx| (ctx.input, ctx.value) = (input.into(), U256::ZERO));
                    let product = x.wrapping_mul(y);
                    let expected = [divide(x, y), divide(product, x), divide(product, y)];
                    assert_eq!(end.stored, [0, 1, 2].map(|i| (i, expected[i as usize])), "{name} {x:x} {y:x}");
                }
            }
            for &y in &numbers {
                let contract = compile_asm(&format!("0x{y:x} 0x0 CALLDATALOAD {name} 0x0 SSTORE STOP"), &[]);
                for &x in &numbers {
                    let input: &[u8] = x.to_be_bytes::<32>().to_vec().leak();
                    let end = run_with(&contract, GAS, |ctx| ctx.input = input.into());
                    assert_eq!(end.stored, [(0, divide(x, y))], "{name} {x:x} by constant {y:x}");
                }
            }
        }
    }

    #[test]
    fn every_opt_level() {
        let (code, labels) = asm("@back 0x5 @f JUMP back: 0x0 SSTORE STOP f: 0x3 MUL 0x1 SHL SWAP1 JUMP");
        let functions = [function(&labels, "f", 1, 1)];
        for &opt_level in crate::OptLevel::all() {
            let options = Options { opt_level, ..test_utils::options() };
            let contract = compile_checked(&lift(&code, &functions, &[], &options).unwrap(), &options);
            assert_eq!(run(&contract, GAS).stored, [(0, word(30))], "{opt_level}");
        }
    }

    #[test]
    fn arithmetic() {
        let high = U256::ONE << 200;
        let minus = |n: u64| word(n).wrapping_neg();
        let expected: [(&str, &[U256], U256); 28] = [
            ("ADD", &[high, word(3)], high + word(3)),
            ("MUL", &[high, word(3)], high * word(3)),
            ("SUB", &[word(3), high], word(3).wrapping_sub(high)),
            ("DIV", &[high, word(4)], high >> 2),
            ("SDIV", &[minus(9), word(2)], minus(4)),
            ("MOD", &[word(17), word(10)], word(7)),
            ("SMOD", &[minus(17), word(10)], minus(7)),
            ("ADDMOD", &[word(17), word(5), word(10)], word(2)),
            ("MULMOD", &[word(17), word(5), word(10)], word(5)),
            ("EXP", &[word(2), word(200)], high),
            ("SIGNEXTEND", &[word(1), word(0x18000)], minus(0x8000)),
            ("LT", &[word(3), high], word(1)),
            ("GT", &[word(3), high], word(0)),
            ("SLT", &[minus(3), high], word(1)),
            ("SGT", &[minus(3), high], word(0)),
            ("EQ", &[high, high], word(1)),
            ("ISZERO", &[high], word(0)),
            ("AND", &[high | word(6), high | word(3)], high | word(2)),
            ("OR", &[high | word(6), word(3)], high | word(7)),
            ("XOR", &[high | word(6), high | word(3)], word(5)),
            ("NOT", &[word(5)], minus(6)),
            ("BYTE", &[word(30), word(0x1234)], word(0x12)),
            ("SHL", &[word(200), word(1)], high),
            ("SHR", &[word(254), minus(1)], word(3)),
            ("SAR", &[word(2), minus(16)], minus(4)),
            ("CLZ", &[high], word(55)),
            ("DUP2", &[word(7), word(9)], word(9)),
            ("PUSH0", &[], word(0)),
        ];
        for (name, operands, expected) in expected {
            let pushes: String = operands.iter().rev().map(|x| format!("0x{x:x} ")).collect();
            let constant = format!("{pushes} {name} 0x0 SSTORE STOP");
            assert_eq!(stored(&constant, &[]), [(0, expected)], "{name}");
            if name.starts_with("DUP") {
                continue;
            }
            // As arguments of a function, and unknown when compiling.
            let pushes: String = operands.iter().rev().map(at_run_time).collect();
            let src = format!("@back {pushes} @f JUMP back: 0x0 SSTORE STOP f: {name} SWAP1 JUMP");
            assert_eq!(stored(&src, &[("f", operands.len() as u16, 1)]), [(0, expected)], "{name} at run time");
        }
    }

    #[test]
    fn evm_stack_instructions() {
        let src = "0x1 0x2 0x3 0x4 SWAP2 DUP4 POP SWAP3 0x0 SSTORE 0x1 SSTORE 0x2 SSTORE 0x3 SSTORE PC 0x4 SSTORE STOP";
        assert_eq!(stored(src, &[]), [(0, word(1)), (1, word(3)), (2, word(4)), (3, word(2)), (4, word(24))]);
    }

    #[test]
    fn state_goes_through_the_host() {
        let contract = compile_asm("0x5 SLOAD 0x6 SSTORE STOP", &[]);
        with_ctx(|ctx| {
            contract.run(ctx, GAS);
            assert_eq!(ctx.host.asked, [Asked::Sload(ADDRESS, word(5)), Asked::Sstore(ADDRESS, word(6), ANSWER)]);
        });
    }

    #[test]
    fn evm_memory() {
        let x = wide(10);
        for offset in [0, 1, 31, 32, 100] {
            let src = format!("0x{x:x} 0x{offset:x} MSTORE 0x{offset:x} MLOAD 0x0 SSTORE STOP");
            assert_eq!(stored(&src, &[]), [(0, x)], "{offset}");
            let src = format!("0x{x:x} 0x{offset:x} MSTORE 0x{:x} MLOAD 0x0 SSTORE STOP", offset + 8);
            assert_eq!(stored(&src, &[]), [(0, x << 64)], "{offset}");
        }
        let src = format!("0x{x:x} 0x0 MSTORE 0x12ab 0x2 MSTORE8 0x0 MLOAD 0x0 SSTORE STOP");
        let mut bytes = x.to_be_bytes::<32>();
        bytes[2] = 0xab;
        assert_eq!(stored(&src, &[]), [(0, U256::from_be_bytes(bytes))]);
    }

    #[test]
    fn evm_memory_growth() {
        // The size after an access at an offset, which is only known at run time.
        for (access, offset, size) in [
            ("MLOAD POP", 0, 32),
            ("MLOAD POP", 1, 64),
            ("0x1 SWAP1 MSTORE", 32, 64),
            ("0x1 SWAP1 MSTORE", 33, 96),
            ("0x1 SWAP1 MSTORE8", 31, 32),
            ("0x1 SWAP1 MSTORE8", 32, 64),
        ] {
            let src = format!("@back 0x{offset:x} @f JUMP back: MSIZE 0x0 SSTORE STOP f: {access} JUMP");
            assert_eq!(stored(&src, &[("f", 1, 0)]), [(0, word(size))], "{access} {offset}");
        }
        assert_eq!(stored("MSIZE 0x0 SSTORE STOP", &[]), [(0, word(0))]);
        // 3 for each of 24 words and 24 * 24 / 512, once.
        check_cost("0x2e0 MLOAD POP 0x2e0 MLOAD POP 0x5 MLOAD POP STOP", &[], 3 * 8 + 73);
    }

    #[test]
    fn evm_memory_growth_at_every_size() {
        // Two accesses, at offsets that are only known at run time, so each has its own check. MSTORE grows
        // EVM memory without the helper, except the first time and from 4096 bytes on. MLOAD must do the same.
        let cost = |words: u64| 3 * words + words * words / 512;
        let sizes = [1, 2, 15, 16, 22, 23, 32, 33, 127, 128, 129, 200, 255, 256, 257, 600];
        let pairs = sizes.into_iter().flat_map(|a| sizes.map(|b| (a, b)));
        let accesses = [("MLOAD POP", 3 + 2), ("PUSH0 SWAP1 MSTORE", 2 + 3 + 3)];
        for ((first, second), (access, access_cost)) in pairs.flat_map(|pair| accesses.map(|access| (pair, access))) {
            let offset = |words: u64| at_run_time(&word(32 * words - 32 - 31 * (words % 2) * (words > 1) as u64));
            let src =
                format!("@back {} {} @f JUMP back: STOP f: {access} {access} JUMP", offset(second), offset(first));
            let contract = compile_asm(&src, &[("f", 2, 0)]);
            let words = first.max(second);
            // The jumps, the offsets, and the accesses.
            let fixed = 3 + 2 * (3 + 3 + 3 + 3) + 3 + 8 + 1 + 1 + 2 * access_cost + 8;
            // With 2 less, a growth cannot be paid: the last JUMPDEST, which costs 1, comes after it.
            for missing in [0, 2] {
                let memory: &EvmMemory = Box::leak(Box::new(EvmMemory::new(vec![0xff; 32 * 700].leak())));
                with_ctx(|ctx| {
                    ctx.memory = memory.start_call();
                    let left = contract.run(ctx, fixed + cost(words) - missing);
                    let end = if missing == 0 { (Status::Success, 0) } else { (Status::OutOfGas, left) };
                    assert_eq!((ctx.status, left), end, "{first} {second}");
                    // What was not paid for has not grown.
                    let paid = match missing {
                        0 => words,
                        _ if first < second => first,
                        _ => 0,
                    };
                    assert_eq!((ctx.memory.size() as u64, ctx.memory.gas), (32 * paid, cost(paid)), "{first} {second}");
                    assert!(unsafe { ctx.memory.bytes() }.iter().all(|b| *b == 0));
                });
            }
        }
    }

    #[test]
    fn several_accesses_from_one_pointer() {
        // One check may cover all accesses before the contract observes gas or size. `f` gets the pointer.
        let call = |pointer: U256, f: &str| format!("@back {} @f JUMP back: STOP f: {f} JUMP", at_run_time(&pointer));
        let at = |offset: u64| format!("0x7 DUP2 0x{offset:x} ADD MSTORE");
        let size = |slot: u64| format!("MSIZE 0x{slot} SSTORE");
        let functions = &[("f", 1, 0)];
        for (offsets, sizes) in [([0, 32, 64], [32, 64, 96]), ([64, 0, 32], [96, 96, 96]), ([1, 0, 40], [64, 64, 96])] {
            let accesses = offsets.map(at);
            let [a, b, c] = &accesses;
            let src = call(word(0), &format!("{a} {b} {c} {} POP", size(0)));
            assert_eq!(stored(&src, functions), [(0, word(sizes[2]))], "{offsets:?}");
            let src = call(word(0), &format!("{a} {} {b} {} {c} {} POP", size(0), size(1), size(2)));
            let expected = Vec::from_iter((0..).zip(sizes.map(word)));
            assert_eq!(stored(&src, functions), expected, "{offsets:?}");
            // The jumps, and per access five instructions; then EVM memory.
            let cost = 3 * 6 + 8 + 1 + 1 + 3 * 15 + 2 + 8 + 3 * (sizes[2] / 32);
            check_cost(&call(word(0), &format!("{} POP", accesses.join(" "))), functions, cost);
        }
        // Where the sum wraps around, the lower address is out of reach although the higher one is not.
        let wraps = U256::MAX - word(31);
        let end = |f: &str| run(&compile_asm(&call(wraps, f), functions), GAS).status;
        assert_eq!(end(&format!("{} POP", at(32))), Status::Success);
        for f in [[at(32), at(0)], [at(0), at(32)], [at(40), at(31)]] {
            assert_eq!(end(&format!("{} POP", f.join(" "))), Status::OutOfGas, "{f:?}");
        }
        // Also if only the lowest limb wraps around.
        let wraps = word(u64::MAX - 31);
        for offset in [0, 32, 64] {
            let contract = compile_asm(&call(wraps, &format!("{} POP", at(offset))), functions);
            assert_eq!(run(&contract, u64::MAX).status, Status::OutOfGas, "{offset}");
        }
    }

    /// Two ways lead to an access at 0x40, and one of them grows EVM memory beyond that before. `ways` gets what each
    /// does first. On the other way the access has to grow it, in whichever order the compiler sees them.
    fn check_smaller_way(ways: impl Fn(&str, &str) -> String, functions: &[Function]) {
        let store = "0x1 0x80 MSTORE";
        // The mock's call data is not zero at 0, and ends before 0x100.
        for (offset, first, second) in [(0x100, "", store), (0, store, "")] {
            let src = format!("0x{offset:x} CALLDATALOAD @second JUMPI {}", ways(first, second));
            assert_eq!(stored(&src, functions), [(0, word(96))], "{src}");
        }
    }

    #[test]
    fn evm_memory_known_from_earlier_blocks() {
        // One way to `join` leaves EVM memory smaller than the other.
        let src = |condition: u64| {
            format!(
                "@back 0x{condition:x} @f JUMP back: MSIZE 0x0 SSTORE STOP \
                 f: 0x1 0x20 MSTORE @more JUMPI @join JUMP more: 0x1 0x80 MSTORE @join JUMP \
                 join: 0x40 MLOAD POP JUMP"
            )
        };
        for (condition, size) in [(0, 96), (1, 160)] {
            assert_eq!(stored(&src(condition), &[("f", 1, 0)]), [(0, word(size))], "{condition}");
        }
    }

    #[test]
    fn evm_memory_known_from_all_blocks() {
        let ways = |first: &str, second: &str| {
            format!(
                "{first} @join JUMP second: {second} @join JUMP \
                 join: 0x40 MLOAD POP MSIZE 0x0 SSTORE STOP"
            )
        };
        check_smaller_way(ways, &[]);
    }

    #[test]
    fn evm_memory_known_from_all_calls() {
        let ways = |first: &str, second: &str| {
            format!(
                "{first} @back1 @f JUMP back1: MSIZE 0x0 SSTORE STOP \
                 second: {second} @back2 @f JUMP back2: MSIZE 0x0 SSTORE STOP f: 0x40 MLOAD POP JUMP"
            )
        };
        check_smaller_way(ways, &[("f", 0, 0)]);
    }

    #[test]
    fn evm_memory_known_from_all_tail_calls() {
        let ways = |first: &str, second: &str| {
            format!(
                "@back1 @g JUMP back1: MSIZE 0x0 SSTORE STOP second: @back2 @h JUMP back2: MSIZE 0x0 SSTORE STOP \
                 g: {first} @f JUMP h: {second} @f JUMP f: 0x40 MLOAD POP JUMP"
            )
        };
        check_smaller_way(ways, &[("f", 0, 0), ("g", 0, 0), ("h", 0, 0)]);
    }

    #[test]
    fn evm_memory_known_from_all_calls_that_never_return() {
        let ways = |first: &str, second: &str| {
            format!("{first} @f JUMP second: {second} @f JUMP f: 0x40 MLOAD POP MSIZE 0x0 SSTORE STOP")
        };
        check_smaller_way(ways, &[("f", 0, 0)]);
    }

    #[test]
    fn evm_memory_known_from_a_recursive_call() {
        // f(1) grows EVM memory before it calls f(0), but not before its own access.
        let src = "@back 0x1 @f JUMP back: STOP \
                   f: 0x40 MLOAD POP MSIZE DUP2 SSTORE DUP1 @again JUMPI POP JUMP \
                   again: 0x1 0x80 MSTORE @end 0x0 @f JUMP end: POP JUMP";
        assert_eq!(stored(src, &[("f", 1, 0)]), [(1, word(96)), (0, word(160))]);
    }

    #[test]
    fn evm_memory_out_of_reach() {
        let highest = U256::from(u64::MAX);
        let far =
            [highest - word(32), highest - word(31), highest - word(30), highest, U256::ONE << 64, U256::ONE << 128];
        for offset in far.into_iter().chain([U256::ONE << 192, U256::MAX]) {
            for access in ["MLOAD", "0x1 SWAP1 MSTORE", "0x1 SWAP1 MSTORE8"] {
                let constant = format!("0x{offset:x} {access} STOP");
                let argument = format!("@back {} @f JUMP back: STOP f: {access} STOP", at_run_time(&offset));
                for contract in [compile_asm(&constant, &[]), compile_asm(&argument, &[("f", 1, 0)])] {
                    assert_eq!(run(&contract, u64::MAX).status, Status::OutOfGas, "{offset} {access}");
                }
            }
        }
        // The mock's region is much smaller than what the gas pays for.
        assert_eq!(run(&compile_asm("0x100000 MLOAD STOP", &[]), u64::MAX).status, Status::OutOfMemory);
    }

    #[test]
    fn evm_memory_beyond_4_gib() {
        // Only touched where the contracts write, so it takes hardly any real memory.
        const SIZE: usize = (1 << 32) + 64;
        let memory: &EvmMemory = Box::leak(Box::new(EvmMemory::new(vec![0; SIZE + 32].leak())));
        let x = wide(10);
        for offset in [(1 << 31) - 16, 1_u64 << 31, (1 << 32) - 16, 1 << 32] {
            let constant = format!("0x{x:x} 0x{offset:x} MSTORE 0x{offset:x} MLOAD");
            let argument = format!("@back 0x{offset:x} @f JUMP back:");
            let end = "0x0 SSTORE 0x0 MLOAD 0x1 SSTORE STOP";
            let f = format!("f: 0x{x:x} DUP2 MSTORE MLOAD SWAP1 JUMP");
            for contract in [
                compile_asm(&format!("{constant} {end}"), &[]),
                compile_asm(&format!("{argument} {end} {f}"), &[("f", 1, 1)]),
            ] {
                with_ctx(|ctx| {
                    ctx.memory = memory.start_call();
                    ctx.memory.size = SIZE;
                    contract.run(ctx, GAS);
                    let stored = [Asked::Sstore(ADDRESS, word(0), x), Asked::Sstore(ADDRESS, word(1), word(0))];
                    assert_eq!(ctx.host.asked, stored, "{offset}");
                    // Clears by hand what the contract wrote, because the call would clear all 4 GiB.
                    let bytes = unsafe { ctx.memory.bytes() };
                    bytes[offset as usize..][..32].fill(0);
                    ctx.memory.size = 0;
                });
            }
        }
    }

    #[test]
    fn call_data() {
        // Reading beyond the input would find the other numbers.
        let input = &Vec::from_iter(1..=200).leak()[..70];
        let highest = U256::from(u64::MAX);
        for offset in [0, 1, 37, 38, 39, 69, 70, 71]
            .map(word)
            .into_iter()
            .chain([highest - word(31), highest])
            .chain([64, 128, 192, 255].map(|bit| U256::ONE << bit))
        {
            let expected: [u8; 32] = std::array::from_fn(|i| {
                offset.checked_add(word(i as u64)).and_then(|o| input.get(o.saturating_to::<usize>())).map_or(0, |b| *b)
            });
            // Longer than the input, so that mixing up the two lengths shows.
            for offset in [format!("0x{offset:x}"), at_run_time(&offset)] {
                let code = [0; 300][..].into();
                let src = format!("{offset} CALLDATALOAD 0x0 SSTORE CALLDATASIZE 0x1 SSTORE STOP");
                let end = run_with(&compile_asm(&src, &[]), GAS, |ctx| (ctx.input, ctx.code) = (input.into(), code));
                assert_eq!(end.stored, [(0, U256::from_be_bytes(expected)), (1, word(70))], "{offset}");
            }
        }
    }

    #[test]
    fn values_of_the_call_and_the_block() {
        let address = |first: u8| -> Address { std::array::from_fn(|i| first + i as u8) };
        let env: &Env = Box::leak(Box::new(Env {
            origin: address(1),
            gas_price: wide(100),
            coinbase: address(30),
            timestamp: wide(200),
            number: wide(300),
            prevrandao: wide(400),
            gas_limit: wide(500),
            chain_id: wide(600),
            base_fee: wide(700),
            blob_base_fee: wide(800),
        }));
        for (instruction, expected) in [
            ("ADDRESS", U256::from_be_slice(&ADDRESS)),
            ("CALLER", U256::from_be_slice(&address(60))),
            ("CALLVALUE", wide(900)),
            ("CODESIZE", word(77)),
            ("ORIGIN", U256::from_be_slice(&env.origin)),
            ("GASPRICE", env.gas_price),
            ("COINBASE", U256::from_be_slice(&env.coinbase)),
            ("TIMESTAMP", env.timestamp),
            ("NUMBER", env.number),
            ("PREVRANDAO", env.prevrandao),
            ("GASLIMIT", env.gas_limit),
            ("CHAINID", env.chain_id),
            ("BASEFEE", env.base_fee),
            ("BLOBBASEFEE", env.blob_base_fee),
        ] {
            // Through a function, which only passes the limbs that it takes to be more than zero.
            let src = format!("@back {instruction} @f JUMP back: 0x0 SSTORE STOP f: SWAP1 JUMP");
            let end = run_with(&compile_asm(&src, &[("f", 1, 1)]), GAS, |ctx| {
                (ctx.caller, ctx.value, ctx.env, ctx.code) = (address(60), wide(900), env, [0; 77][..].into());
            });
            assert_eq!(end.stored, [(0, expected)], "{instruction}");
        }
    }

    #[test]
    fn deploy_time_values() {
        // Two sites share a value. The bytes in the code do not count.
        let (code, _) = asm("0xaaaa 0xbbbb 0xcccc @next JUMP next: 0x2 SSTORE 0x1 SSTORE 0x0 SSTORE STOP");
        let sites = [(1, 1), (4, 0), (7, 1)].map(|(start, id)| DeployValue { id, start, len: 2 });
        let options = &test_utils::options();
        let contract = compile_checked(&lift(&code, &[], &sites, options).unwrap(), options);
        let values: &[U256] = vec![wide(10), wide(20)].leak();
        let end = run_with(&contract, GAS, |ctx| ctx.deploy_values = values.into());
        assert_eq!(end.stored, [(2, wide(20)), (1, wide(10)), (0, wide(20))]);
    }

    #[test]
    fn output() {
        for (instruction, status) in [("RETURN", Status::Success), ("REVERT", Status::Revert)] {
            // From an internal function, too.
            for src in ["0x1234 0x0 MSTORE 0x3 0x1f {} f: STOP", "0x1234 0x0 MSTORE 0x7 @f JUMP f: 0x3 0x1f {}"] {
                let contract = compile_asm(&src.replace("{}", instruction), &[("f", 1, 0)]);
                let mut output = Vec::new();
                with_ctx(|ctx| {
                    let gas_left = contract.run(ctx, 100);
                    let spent = if src.contains("@f") { 9 + 3 + 14 + 1 + 6 + 3 } else { 9 + 3 + 6 + 3 };
                    assert_eq!((ctx.status, gas_left, ctx.output.clone()), (status, 100 - spent, 31..34), "{src}");
                    // SAFETY: the contract has ended.
                    output.extend_from_slice(&unsafe { ctx.memory.bytes() }[ctx.output.clone()]);
                });
                assert_eq!(output, [0x34, 0, 0]);
            }
        }
        assert_eq!(run(&compile_asm("0x1 0x0 RETURN", &[]), 8).status, Status::OutOfGas);
    }

    fn low_address(last_byte: u8) -> Address {
        let mut address = [0; 20];
        address[19] = last_byte;
        address
    }

    /// Stores the bytes 0 to 31 in EVM memory.
    fn fill_first_word() -> String {
        format!("0x{} 0x0 MSTORE", (0..32).map(|i| format!("{i:02x}")).collect::<String>())
    }

    #[test]
    fn helpers_ask_the_host() {
        use crate::host::CallKind::*;
        let account = low_address(7);
        let (balance, target) = (Asked::Balance, Asked::CallTarget(account));
        let bytes = vec![2, 3, 4];
        let log = |topics| Asked::Log(ADDRESS, (1..=topics).map(word).collect(), bytes.clone());
        let call = |kind, gas, address, caller, value, is_static| {
            vec![target.clone(), Asked::Call(kind, gas, [account, address, caller], value, bytes.clone(), is_static)]
        };
        let expected = [
            ("0x7 BALANCE", vec![balance(account)]),
            ("SELFBALANCE", vec![balance(ADDRESS)]),
            ("0x7 EXTCODESIZE", vec![Asked::CodeSize(account)]),
            ("0x7 EXTCODEHASH", vec![Asked::CodeHash(account)]),
            ("0x3 0x2 0x1 0x7 EXTCODECOPY", vec![Asked::CodeSize(account), Asked::CodeCopy(account, 2, 3)]),
            ("0x7 BLOCKHASH", vec![Asked::BlockHash(word(7))]),
            ("0x7 BLOBHASH", vec![Asked::BlobHash(word(7))]),
            ("0x7 TLOAD", vec![Asked::Tload(ADDRESS, word(7))]),
            ("0x7 0x8 TSTORE", vec![Asked::Tstore(ADDRESS, word(8), word(7))]),
            ("0x3 0x2 LOG0", vec![log(0)]),
            ("0x1 0x3 0x2 LOG1", vec![log(1)]),
            ("0x2 0x1 0x3 0x2 LOG2", vec![log(2)]),
            ("0x3 0x2 0x1 0x3 0x2 LOG3", vec![log(3)]),
            ("0x4 0x3 0x2 0x1 0x3 0x2 LOG4", vec![log(4)]),
            // The value adds 2300 gas.
            ("0x0 0x0 0x3 0x2 0x1 0x7 0x9 CALL", call(Call, 2309, account, ADDRESS, word(1), false)),
            ("0x0 0x0 0x3 0x2 0x1 0x7 0x9 CALLCODE", call(CallCode, 2309, ADDRESS, ADDRESS, word(1), false)),
            ("0x0 0x0 0x3 0x2 0x7 0x9 DELEGATECALL", call(DelegateCall, 9, ADDRESS, CALLER, ANSWER, false)),
            ("0x0 0x0 0x3 0x2 0x7 0x9 STATICCALL", call(StaticCall, 9, account, ADDRESS, word(0), true)),
            ("0x7 SELFDESTRUCT", vec![Asked::Selfdestruct(ADDRESS, account)]),
        ];
        for (src, expected) in expected {
            let contract = compile_asm(&format!("{} {src} STOP", fill_first_word()), &[]);
            with_ctx(|ctx| {
                contract.run(ctx, GAS);
                assert_eq!((ctx.status, &ctx.host.asked), (Status::Success, &expected), "{src}");
            });
        }
        for (src, expected_salt) in [("0x3 0x2 0x1 CREATE", None), ("0x9 0x3 0x2 0x1 CREATE2", Some(word(9)))] {
            let contract = compile_asm(&format!("{} {src} STOP", fill_first_word()), &[]);
            with_ctx(|ctx| {
                contract.run(ctx, GAS);
                let [Asked::Create(_, caller, value, init_code, salt)] = &ctx.host.asked[..] else { panic!("{src}") };
                assert_eq!((*caller, *value, init_code, *salt), (ADDRESS, word(1), &bytes, expected_salt), "{src}");
            });
        }
    }

    #[test]
    fn helpers_end_the_contract() {
        let far = "0x10000000000"; // no gas pays for EVM memory up to there
        let copy = |instruction| (format!("0x1 PUSH0 {far} {instruction}"), Status::OutOfGas);
        let call = |instruction| (format!("PUSH0 PUSH0 0x1 {far} PUSH0 0x7 0x9 {instruction}"), Status::OutOfGas);
        let in_static_call = |src: &str| (src.to_string(), Status::StaticViolation);
        let if_host_fails = |src: &str| (src.to_string(), Status::InternalError);
        let sources = [
            in_static_call("PUSH0 PUSH0 SSTORE"),
            in_static_call("PUSH0 PUSH0 TSTORE"),
            in_static_call("PUSH0 PUSH0 LOG0"),
            in_static_call("PUSH0 PUSH0 PUSH0 LOG1"),
            in_static_call("PUSH0 PUSH0 PUSH0 PUSH0 LOG2"),
            in_static_call("PUSH0 PUSH0 PUSH0 PUSH0 PUSH0 LOG3"),
            in_static_call("PUSH0 PUSH0 PUSH0 PUSH0 PUSH0 PUSH0 LOG4"),
            in_static_call("PUSH0 PUSH0 PUSH0 CREATE"),
            in_static_call("PUSH0 PUSH0 PUSH0 PUSH0 CREATE2"),
            in_static_call("PUSH0 PUSH0 PUSH0 PUSH0 0x1 0x7 0x9 CALL"),
            in_static_call("0x7 SELFDESTRUCT"),
            if_host_fails("PUSH0 SLOAD"),
            if_host_fails("0x7 BALANCE"),
            if_host_fails("SELFBALANCE"),
            if_host_fails("0x7 EXTCODESIZE"),
            if_host_fails("0x7 EXTCODEHASH"),
            if_host_fails("0x7 BLOCKHASH"),
            copy("CALLDATACOPY"),
            copy("CODECOPY"),
            copy("MCOPY"),
            copy("0x7 EXTCODECOPY"),
            (format!("0x1 {far} KECCAK256"), Status::OutOfGas),
            call("CALLCODE"),
            call("DELEGATECALL"),
            call("STATICCALL"),
            ("0x1 PUSH0 PUSH0 RETURNDATACOPY".to_string(), Status::ReturnDataOutOfBounds),
        ];
        for (src, status) in sources {
            // From an internal function, too.
            for start in ["", "@f JUMP f:"] {
                let functions: &[Function] = if start.is_empty() { &[] } else { &[("f", 0, 0)] };
                let contract = compile_asm(&format!("{start} {src} 0x99 TLOAD STOP"), functions);
                with_ctx(|ctx| {
                    ctx.is_static = status == Status::StaticViolation;
                    ctx.host.fails_at = (status == Status::InternalError).then_some(0);
                    contract.run(ctx, GAS);
                    let goes_on = ctx.host.asked.contains(&Asked::Tload(ADDRESS, word(0x99)));
                    assert_eq!((ctx.status, goes_on), (status, false), "{src}");
                });
            }
        }
    }

    #[test]
    fn helpers_that_use_evm_memory() {
        let first_bytes = |bytes: &[u8]| {
            let mut word: [u8; 32] = std::array::from_fn(|i| i as u8);
            word[1..][..bytes.len()].copy_from_slice(bytes);
            U256::from_be_bytes(word)
        };
        // A call leaves "returned" as return data. The input is "input", and the code "code".
        let call = "PUSH0 PUSH0 PUSH0 PUSH0 0x7 0x9 STATICCALL POP";
        for (src, expected) in [
            ("0x3 0x2 0x1 CALLDATACOPY 0x0 MLOAD", first_bytes(b"put")),
            ("0x3 0x2 0x1 CODECOPY 0x0 MLOAD", first_bytes(b"de\0")),
            ("0x3 0x2 0x1 RETURNDATACOPY 0x0 MLOAD", first_bytes(b"tur")),
            ("0x3 0x2 0x1 MCOPY 0x0 MLOAD", first_bytes(&[2, 3, 4])),
            ("0x3 0x1 0x0 0x0 0x7 0x9 STATICCALL POP 0x0 MLOAD", first_bytes(b"ret")),
            ("RETURNDATASIZE", word(8)),
            ("0x3 0x2 KECCAK256", U256::from_be_bytes(helpers::keccak(&[2, 3, 4]))),
        ] {
            let contract = compile_asm(&format!("{} {call} {src} 0x0 SSTORE STOP", fill_first_word()), &[]);
            let end = run_with(&contract, GAS, |ctx| ctx.host.result.output = b"returned".to_vec());
            assert_eq!(end.stored, [(0, expected)], "{src}");
        }
    }

    #[test]
    fn offsets_and_lengths_have_256_bits() {
        let ends = |status| (status, vec![]);
        let goes_on = |value| (Status::Success, vec![(0, value)]);
        for bit in [64, 128, 192, 255] {
            let huge = &format!("0x{:x}", (U256::ONE << bit) + U256::ONE)[..];
            for (operands, instruction, expected) in [
                (&[huge, "0x1", "0x0"][..], "KECCAK256", ends(Status::OutOfGas)),
                (&["0x0", huge, "0x0"][..], "KECCAK256", ends(Status::OutOfGas)),
                (&[huge, "0x1", "0x0"][..], "RETURN", ends(Status::OutOfGas)),
                (&["0x0", huge, "0x0"][..], "REVERT", ends(Status::OutOfGas)),
                (&[huge, "0x1", "0x0"][..], "LOG1", ends(Status::OutOfGas)),
                (&["0x0", huge, "0x0"][..], "LOG0", ends(Status::OutOfGas)),
                (&[huge, "0x0", "0x1"][..], "CALLDATACOPY", ends(Status::OutOfGas)),
                (&["0x0", "0x0", huge][..], "CODECOPY", ends(Status::OutOfGas)),
                (&["0x0", huge, "0x1"][..], "MCOPY", ends(Status::OutOfGas)),
                (&["0x0", huge, "0x0"][..], "RETURNDATACOPY", ends(Status::ReturnDataOutOfBounds)),
                (&["0x7", huge, "0x0", "0x1"][..], "EXTCODECOPY", ends(Status::OutOfGas)),
                (&["0x7", "0x0", "0x0", huge][..], "EXTCODECOPY", ends(Status::OutOfGas)),
                (&["0x0", huge, "0x1"][..], "CREATE", ends(Status::OutOfGas)),
                (&["0x0", "0x0", huge][..], "CREATE", ends(Status::InitCodeTooLarge)),
                (&["0x9", "0x7", "0x0", huge, "0x1", "0x0", "0x0"][..], "CALL", ends(Status::OutOfGas)),
                (&["0x9", "0x7", "0x0", "0x0", huge, "0x0", "0x0"][..], "CALL", ends(Status::OutOfGas)),
                (&["0x9", "0x7", "0x0", "0x0", "0x0", huge, "0x1"][..], "CALL", ends(Status::OutOfGas)),
                (&["0x9", "0x7", "0x0", "0x0", "0x0", "0x0", huge][..], "CALL", ends(Status::OutOfGas)),
                // The mock has the byte 0xc0 at every offset.
                (&["0x7", "0x0", huge, "0x20"][..], "EXTCODECOPY", goes_on(U256::from_be_bytes([0xc0; 32]))),
                // These read zeros, or nothing at all.
                (&["0x0", huge, "0x20"][..], "CALLDATACOPY", goes_on(word(0))),
                (&["0x0", huge, "0x20"][..], "CODECOPY", goes_on(word(0))),
                (&[huge, huge, "0x0"][..], "MCOPY", goes_on(U256::MAX)),
                (&["0x9", "0x7", "0x0", huge, "0x0", huge, "0x0"][..], "CALL", goes_on(U256::MAX)),
            ] {
                let pushes = operands.iter().rev().copied().collect::<Vec<_>>().join(" ");
                let rest = format!("{instruction} 0x0 MLOAD 0x0 SSTORE STOP");
                let constant = format!("PUSH0 NOT 0x0 MSTORE {pushes} {rest}");
                let at_run_time = format!("PUSH0 NOT 0x0 MSTORE @back {pushes} @f JUMP back: STOP f: {rest}");
                for (src, functions) in [(constant, &[][..]), (at_run_time, &[("f", operands.len() as u16, 0)])] {
                    let end = run(&compile_asm(&src, functions), GAS);
                    assert_eq!((end.status, end.stored), expected, "{src}");
                }
            }
        }
    }

    #[test]
    fn returndatasize_changes_with_a_call() {
        let src =
            "RETURNDATASIZE PUSH0 PUSH0 PUSH0 PUSH0 0x7 0x9 STATICCALL POP RETURNDATASIZE 0x0 SSTORE 0x1 SSTORE STOP";
        let end = run_with(&compile_asm(src, &[]), GAS, |ctx| ctx.host.result.output = b"returned".to_vec());
        assert_eq!(end.stored, [(0, word(8)), (1, word(0))]);
    }

    #[test]
    fn results_of_helpers() {
        for (src, expected) in [
            ("0x7 BALANCE", ANSWER),
            ("SELFBALANCE", ANSWER),
            ("0x7 TLOAD", ANSWER),
            ("RETURNDATASIZE", word(0)),
            ("PUSH0 PUSH0 PUSH0 PUSH0 0x7 0x9 STATICCALL", word(1)),
            ("PUSH0 PUSH0 PUSH0 CREATE", U256::from_be_slice(&CALLER)),
            ("PUSH0 PUSH0 PUSH0 PUSH0 CREATE2", U256::from_be_slice(&CALLER)),
            ("0x7 EXTCODESIZE", word(0xc0de)),
            ("0x20 MLOAD POP MSIZE", word(64)),
            ("CALLDATASIZE", word(5)),
            ("GAS", word(10 * GAS - 3 - 3 - 2)),
        ] {
            let src = format!("0x99 @back {src} @f JUMP back: 0x0 SSTORE 0x1 SSTORE STOP f: SWAP1 JUMP");
            let contract = compile_asm(&src, &[("f", 1, 1)]);
            // The mock's callee uses up what it gets, which is all but 1/64.
            let end = run_with(&contract, 10 * GAS, |ctx| ctx.host.created = Some(CALLER));
            assert_eq!(end.stored, [(0, expected), (1, word(0x99))], "{src}");
        }
    }

    #[test]
    fn iszero_of_a_flag() {
        let src = "0x2 0x1 LT ISZERO 0x0 SSTORE 0x1 0x2 LT ISZERO 0x1 SSTORE STOP";
        assert_eq!(stored(src, &[]), [(0, word(0)), (1, word(1))]);
    }

    #[test]
    fn ways_to_end() {
        let end = |code: &[u8]| run(&compile_bytes(code, &[]), 100);
        let halt = |status| End { status, gas_left: 0, stored: vec![] };
        assert_eq!(end(&[]), End { status: Status::Success, gas_left: 100, stored: vec![] });
        assert_eq!(end(&asm("0x1 STOP").0), End { status: Status::Success, gas_left: 97, stored: vec![] });
        assert_eq!(end(&asm("0x1 INVALID").0), halt(Status::InvalidOpcode));
        assert_eq!(end(&[opcode::PUSH0, 0x0c]), halt(Status::InvalidOpcode));
        // The helper runs out of gas.
        let store_twice = compile_asm("0x1 0x0 SSTORE 0x1 0x1 SSTORE STOP", &[]);
        let both = vec![(0, word(1)), (1, word(1))];
        assert_eq!(run(&store_twice, 40_012), End { status: Status::Success, gas_left: 0, stored: both.clone() });
        assert_eq!(run(&store_twice, 40_011), End { status: Status::OutOfGas, gas_left: 0, stored: both });
    }

    #[test]
    fn branches() {
        let src = |condition: &str| {
            format!(
                "@back {condition} @f JUMP back: 0x0 SSTORE STOP
                 f: @one JUMPI 0x2 SWAP1 JUMP one: 0x1 SWAP1 JUMP"
            )
        };
        assert_eq!(stored(&src("0x0"), &[("f", 1, 1)]), [(0, word(2))]);
        for bit in [0, 8, 64, 128, 192, 255] {
            let condition = format!("0x{:x}", U256::ONE << bit);
            assert_eq!(stored(&src(&condition), &[("f", 1, 1)]), [(0, word(1))], "{condition}");
        }
        for (comparison, expected) in [("0x2 0x1 LT", 1), ("0x1 0x2 LT", 2), ("0x2 0x1 LT ISZERO", 2)] {
            let src = format!("{comparison} @one JUMPI 0x2 0x0 SSTORE STOP one: 0x1 0x0 SSTORE STOP");
            assert_eq!(stored(&src, &[]), [(0, word(expected))], "{comparison}");
        }
        // On a difference.
        let x = wide(10);
        let others = [0, 64, 128, 192].map(|bit| x ^ (U256::ONE << bit));
        for y in [x].into_iter().chain(others) {
            for (condition, if_equal, otherwise) in [("SUB", 2, 1), ("SUB ISZERO", 1, 2)] {
                let condition = format!("{} {} {condition}", at_run_time(&y), at_run_time(&x));
                let src = format!("{condition} @one JUMPI 0x2 0x0 SSTORE STOP one: 0x1 0x0 SSTORE STOP");
                assert_eq!(stored(&src, &[]), [(0, word(if x == y { if_equal } else { otherwise }))], "{condition}");
            }
        }
    }

    #[test]
    fn comparisons_of_a_result_with_an_operand() {
        type Operation<'a> = &'a dyn Fn(U256, U256) -> U256;
        let operations: [(&str, Operation); 3] = [
            ("ADD", &|x, y| x.wrapping_add(y)),
            ("SUB", &|x, y| x.wrapping_sub(y)),
            ("MUL", &|x, y| x.wrapping_mul(y)),
        ];
        let numbers = [U256::ZERO, word(1), wide(10), U256::ONE << 255, !wide(9), !wide(10), U256::MAX];
        for (x, y) in numbers.iter().flat_map(|&x| numbers.map(|y| (x, y))) {
            for (name, operation) in operations {
                // `x` stays on the EVM stack, below the result.
                for (operands, result) in [("DUP2", operation(x, y)), ("DUP2 SWAP1", operation(y, x))] {
                    let src = format!(
                        "{} {} {operands} {name} DUP2 DUP2 LT 0x0 SSTORE DUP2 DUP2 GT 0x1 SSTORE
                         SWAP1 DUP2 DUP2 LT 0x2 SSTORE GT 0x3 SSTORE STOP",
                        at_run_time(&x),
                        at_run_time(&y)
                    );
                    let expected = [result < x, result > x, x < result, x > result];
                    let expected = [0, 1, 2, 3].map(|i| (i, word(expected[i as usize].into())));
                    assert_eq!(stored(&src, &[]), expected, "{src}");
                }
            }
        }
        // The comparison is in a block that both ways lead to, or in one that only the addition leads to.
        for (x, expected) in [(U256::MAX, 1), (word(1), 0)] {
            let sum = format!("{} DUP1 0x2 ADD", at_run_time(&x));
            let both = format!("{sum} {} @j JUMPI j: LT 0x0 SSTORE STOP", at_run_time(&word(1)));
            let one = format!("{sum} {} @j JUMPI STOP j: LT 0x0 SSTORE STOP", at_run_time(&word(1)));
            for src in [both, one] {
                assert_eq!(stored(&src, &[]), [(0, word(expected))], "{src}");
            }
        }
        // An address has space for the carry.
        let src = "ADDRESS DUP1 0x1 ADD DUP2 DUP2 LT 0x0 SSTORE GT 0x1 SSTORE STOP";
        assert_eq!(stored(src, &[]), [(0, word(0)), (1, word(1))]);
    }

    #[test]
    fn a_loop_can_swap_slots() {
        // The two lowest slots change places in each of the rounds, so each needs the other's old value.
        let (a, b) = (wide(10), wide(20));
        for (rounds, expected) in [(1, [a, b]), (2, [b, a]), (3, [a, b])] {
            let src = format!(
                "0x{a:x} 0x{b:x} 0x{rounds} loop: SWAP2 SWAP1 SWAP2 0x1 SWAP1 SUB DUP1 @loop JUMPI
                 POP 0x0 SSTORE 0x1 SSTORE STOP"
            );
            assert_eq!(stored(&src, &[]), [(0, expected[0]), (1, expected[1])], "{rounds}");
        }
    }

    #[test]
    fn slots_that_differ_between_the_ways_to_a_block() {
        // 7 or a flag, depending on the argument. The constant 5 below is the same on both ways.
        let src = |n| {
            format!(
                "@back 0x{n} @f JUMP back: 0x0 SSTORE 0x1 SSTORE STOP
                 f: 0x5 SWAP2 SWAP1 @other JUMPI 0x7 @join JUMP other: 0x2 0x1 LT join: SWAP1 JUMP"
            )
        };
        for (n, expected) in [(0, 7), (1, 1)] {
            assert_eq!(stored(&src(n), &[("f", 1, 2)]), [(0, word(expected)), (1, word(5))]);
        }
    }

    #[test]
    fn slots_that_only_one_side_of_a_branch_needs() {
        // `both` is reached with 5 and with 6, and the other side of the branch in `first` only with 5.
        for (sides, expected) in [
            ("@both JUMPI 0x10 ADD SWAP1 JUMP both: 0x20 ADD SWAP1 JUMP", [0x15, 0x25]),
            ("@five JUMPI both: 0x20 ADD SWAP1 JUMP five: 0x10 ADD SWAP1 JUMP", [0x25, 0x15]),
        ] {
            for (goes_to_first, condition, expected) in [(1, 0, expected[0]), (1, 1, expected[1]), (0, 0, 0x26)] {
                let src = format!(
                    "@back 0x{condition} 0x{goes_to_first} @f JUMP back: 0x0 SSTORE STOP
                     f: @first JUMPI POP 0x6 @both JUMP first: 0x5 SWAP1 {sides}"
                );
                assert_eq!(stored(&src, &[("f", 2, 1)]), [(0, word(expected))]);
            }
        }
    }

    #[test]
    fn positions_as_data() {
        // The PUSH2 is at 0, so `next` is at 3.
        assert_eq!(stored("@next next: 0x0 SSTORE STOP", &[]), [(0, word(3))]);
    }

    #[test]
    fn arguments_and_results() {
        // f(x, y) returns x, y, and then 0x10, 0x11 and so on.
        let (x, y) = (wide(10), wide(20));
        for results in 0..=6u16 {
            let more: String = (2..results).map(|i| format!("0x1{} SWAP1 ", i - 2)).collect();
            let body = match results {
                0 => "POP POP".to_string(),
                1 => "SWAP2 SWAP1 POP".to_string(),
                _ => format!("SWAP2 {more}"),
            };
            let stores: String = (0..results).map(|i| format!("0x{i} SSTORE ")).collect();
            let src = format!("0x99 @back 0x{y:x} 0x{x:x} @f JUMP back: {stores} 0x9 SSTORE STOP f: {body} JUMP");
            let returned = [vec![x, y], (0x10..0x14).map(word).collect()].concat();
            let from_the_top = returned[..results as usize].iter().rev();
            let mut expected: Vec<_> = from_the_top.enumerate().map(|(i, x)| (i as u64, *x)).collect();
            expected.push((9, word(0x99)));
            assert_eq!(stored(&src, &[("f", 2, results)]), expected, "{results}");
        }
    }

    #[test]
    fn functions_end_the_contract() {
        for results in 0..=4 {
            let pushes = "0x1 SWAP1 ".repeat(results);
            let pops = "POP ".repeat(results);
            for (end, status) in [("STOP", Status::Success), ("INVALID", Status::InvalidOpcode)] {
                // g ends the contract if its argument is not 0, two calls deep.
                let src = format!(
                    "@back 0x1 @f JUMP back: {pops} 0x1 0x0 SSTORE STOP
                     f: @back2 SWAP1 @g JUMP back2: {pops} {pushes} JUMP
                     g: @end JUMPI {pushes} JUMP end: {end}"
                );
                let end = run(&compile_asm(&src, &[("f", 1, results as u16), ("g", 1, results as u16)]), 100);
                // 17 to call f, 18 there, 14 in g and 1 for the last JUMPDEST.
                let gas_left = if status == Status::Success { 100 - 50 } else { 0 };
                assert_eq!(end, End { status, gas_left, stored: vec![] }, "{results}");
            }
        }
    }

    #[test]
    fn every_function_is_inspected() {
        let (code, labels) = asm("@back @f JUMP back: STOP f: @back2 @g JUMP back2: JUMP g: JUMP");
        let functions = ["f", "g"].map(|name| function(&labels, name, 0, 0));
        let options = test_utils::options();
        let lifted = lift(&code, &functions, &[], &options).unwrap();
        let mut inspected = 0;
        compile_and_inspect::<Mock>(&lifted, &options, |_| inspected += 1).unwrap();
        assert_eq!(inspected, 3);
    }

    #[test]
    fn blocks_that_always_fail_are_cold() {
        let cold_blocks = |src: &str| {
            let mut cold = 0;
            let options = test_utils::options();
            let lifted = lift(&asm(src).0, &[], &[], &options).unwrap();
            compile_and_inspect::<Mock>(&lifted, &options, |f| {
                cold = f.layout.blocks().filter(|&block| f.layout.is_cold(block)).count();
            })
            .unwrap();
            cold
        };
        let src = |end| format!("0x0 CALLDATALOAD @last JUMPI STOP last: PUSH0 SLOAD PUSH0 {end}");
        assert!(cold_blocks(&src("REVERT")) > cold_blocks(&src("RETURN")));
    }

    #[test]
    fn tail_calls() {
        for results in 1..=4u16 {
            let more: String = (1..results).map(|i| format!("0x{i} SWAP1 ")).collect();
            let stores: String = (0..results).map(|i| format!("0x{i} SSTORE ")).collect();
            let src = format!(
                "@back 0x7 @f JUMP back: {stores} STOP
                 f: 0x1 ADD @g JUMP
                 g: SWAP1 {more} JUMP"
            );
            let mut expected: Vec<_> = (1..results as u64).rev().map(word).chain([word(8)]).collect();
            let expected: Vec<_> = expected.drain(..).enumerate().map(|(i, x)| (i as u64, x)).collect();
            assert_eq!(stored(&src, &[("f", 1, results), ("g", 1, results)]), expected, "{results}");
        }
    }

    /// f has results of its own below those of g. All are wide, and with many, some are returned in memory.
    #[test]
    fn results_below_those_of_a_tail_call() {
        for (below, results) in (1..=6u16).flat_map(|below| (0..=6u16).map(move |results| (below, results))) {
            // Puts results below what is on top.
            let insert = |results: std::ops::Range<u16>, swaps: &str| -> String {
                results.map(|i| format!("0x{:x} {swaps} ", wide(i as u64 + 1))).collect()
            };
            let stores: String = (0..below + results).map(|i| format!("0x{i:x} SSTORE ")).collect();
            let src = format!(
                "@back 0x7 @f JUMP back: {stores} STOP
                 f: SWAP1 {} SWAP1 @g JUMP
                 g: 0x64 SSTORE {} JUMP",
                insert(0..below, "SWAP2 SWAP1"),
                insert(below..below + results, "SWAP1")
            );
            // The argument of f goes to g, which stores it.
            let results_of_f = (0..below + results).rev().map(|i| wide(i as u64 + 1));
            let mut expected = vec![(100, word(7))];
            expected.extend(results_of_f.enumerate().map(|(i, x)| (i as u64, x)));
            assert_eq!(stored(&src, &[("f", 1, below + results), ("g", 1, results)]), expected, "{below} {results}");
        }
    }

    #[test]
    fn a_chain_of_tail_calls() {
        // Whatever order the functions are in.
        for functions in
            ["f: @g JUMP g: @h JUMP h: PUSH0 NOT SWAP1 JUMP", "h: PUSH0 NOT SWAP1 JUMP g: @h JUMP f: @g JUMP"]
        {
            let src = format!("@back @f JUMP back: 0x0 SSTORE STOP {functions}");
            assert_eq!(stored(&src, &[("f", 0, 1), ("g", 0, 1), ("h", 0, 1)]), [(0, U256::MAX)]);
        }
    }

    #[test]
    fn a_tail_call_from_a_function_that_nobody_calls() {
        let src = "@back @g JUMP back: 0x0 SSTORE STOP f: @g JUMP g: PUSH0 NOT SWAP1 JUMP";
        assert_eq!(stored(src, &[("f", 0, 1), ("g", 0, 1)]), [(0, U256::MAX)]);
    }

    #[test]
    fn functions_that_never_return() {
        // The first call gives no return address, the second does.
        for call in ["0x7 @f JUMP", "0x5 @back 0x7 @f JUMP back: STOP"] {
            for results in [0, 1, 4] {
                assert_eq!(stored(&format!("{call} f: 0x0 SSTORE STOP"), &[("f", 1, results)]), [(0, word(7))]);
            }
        }
    }

    #[test]
    fn recursion() {
        let src = "@back 0x5 @f JUMP back: 0x0 SSTORE STOP
                   f: DUP1 @more JUMPI POP 0x1 SWAP1 JUMP
                   more: @back2 0x1 DUP3 SUB @f JUMP back2: MUL SWAP1 JUMP";
        assert_eq!(stored(src, &[("f", 1, 1)]), [(0, word(120))]);
    }

    #[test]
    fn costs() {
        check_cost("STOP", &[], 0);
        check_cost("0x1 0x2 MUL POP STOP", &[], 13);
        check_cost("0x5 loop: 0x1 SWAP1 SUB DUP1 @loop JUMPI STOP", &[], 3 + 5 * 26);
        // 10 and 50 for each byte of the exponent, which the helper charges.
        check_cost("0x100 0x2 EXP POP STOP", &[], 6 + 10 + 2 * 50 + 2);
        // The caller pays 14 and then 1, f 15 for itself and g 9.
        check_cost(
            "@back @f JUMP back: STOP f: @back2 @g JUMP back2: JUMP g: JUMP",
            &[("f", 0, 0), ("g", 0, 0)],
            14 + 1 + 15 + 9 + 9,
        );
        // A tail call: f pays 12.
        check_cost("@back @f JUMP back: STOP f: @g JUMP g: JUMP", &[("f", 0, 0), ("g", 0, 0)], 14 + 1 + 12 + 9);
        // The function never returns.
        check_cost("0x7 @f JUMP f: POP STOP", &[("f", 1, 0)], 14 + 3);
    }

    /// Two programs that reach `end` after two blocks that only compute and branch, so that what these cost is still
    /// due there. `end` is on another side of the second branch in each. Also returns that cost.
    fn after_two_branches(end: &str) -> [(String, u64); 2] {
        // The mock's call data is not zero at 0, and ends before 0x100.
        let branch = |offset: &str, label: &str| format!("{offset} CALLDATALOAD {label} JUMPI");
        let first = branch("0x100", "@other");
        let other = "other: PUSH0 PUSH0 REVERT";
        [
            (format!("{first} {} {end} a: 0x7 POP INVALID {other}", branch("0x100", "@a")), 2 * 19),
            (format!("{first} {} 0x7 POP INVALID a: {end} {other}", branch("PUSH0", "@a")), 19 + 18 + 1),
        ]
    }

    #[test]
    fn costs_after_branches() {
        let f: &[Function] = &[("f", 0, 0)];
        for (end, functions, cost) in [
            ("STOP", &[][..], 0),
            ("PUSH0 PUSH0 RETURN", &[], 4),
            ("0x7 PUSH0 MSTORE STOP", &[], 3 + 2 + 3 + 3),
            ("PUSH0 PUSH0 SLOAD POP POP STOP", &[], 4 + 100 + 4),
            ("0x3 PUSH0 EXP POP STOP", &[], 3 + 2 + 10 + 50 + 2),
            // To a block that others lead to as well.
            ("0x3 loop: 0x1 SWAP1 SUB DUP1 @loop JUMPI STOP", &[], 3 + 3 * 26),
            ("0x100 CALLDATALOAD @join JUMPI 0x5 POP join: STOP", &[], 3 + 3 + 3 + 10 + 3 + 2 + 1),
            // To a function, back from it, and to one that never returns.
            ("@back @f JUMP back: STOP f: PUSH0 CALLDATALOAD @c JUMPI STOP c: JUMP", f, 14 + 1 + 1 + 18 + 1 + 8),
            ("@f JUMP f: STOP", f, 11 + 1),
        ] {
            for (src, before) in after_two_branches(end) {
                check_cost(&src, functions, before + cost);
            }
        }
        // Two branches lead to `join`, and what they owe differs.
        for (offset, cost) in [("PUSH0", 18 + 1 + 2 + 2 + 18 + 1), ("0x100", 19 + 18 + 1)] {
            let branch = "PUSH0 CALLDATALOAD @join JUMPI STOP";
            check_cost(&format!("{offset} CALLDATALOAD @a JUMPI {branch} a: PUSH0 POP {branch} join: STOP"), &[], cost);
        }
        // `x` comes before the only block that leads to it. It is found from a copy of `y` for the label `f`, which is
        // dropped when `j` turns out to be entered with another mask too.
        let branch = |label: &str| format!("PUSH0 CALLDATALOAD {label} JUMPI");
        let src = format!(
            "{} 0xff @j JUMP b: 0xfe @j JUMP j: @f AND {} STOP y: POP {} STOP x: STOP f: STOP",
            branch("@b"),
            branch("@y"),
            branch("@x")
        );
        check_cost(&src, &[], 18 + 1 + 3 + 3 + 8 + 1 + 3 + 3 + 18 + 1 + 2 + 18 + 1);
        for (src, before) in after_two_branches("PUSH0 PUSH0 REVERT") {
            let contract = compile_asm(&src, &[]);
            with_ctx(|ctx| {
                assert_eq!((contract.run(ctx, before + 4 + 7), ctx.status), (7, Status::Revert), "{src}");
            });
        }
    }

    /// Whatever others can see comes after the charge for the blocks before it.
    #[test]
    fn nothing_shows_before_it_is_paid() {
        for (src, before) in after_two_branches("GAS PUSH0 SSTORE STOP") {
            assert_eq!(stored(&src, &[]), [(0, word(GAS - before - 2))], "{src}");
        }
        // The last instruction costs as much as here. Without the blocks before, all would be paid.
        for (effect, cost) in [
            ("PUSH0 SLOAD", 2 + 100),
            ("PUSH0 PUSH0 TSTORE", 4 + 100),
            ("PUSH0 PUSH0 LOG0", 4 + 375),
            ("PUSH0 PUSH0 MSTORE", 4 + 3 + 3),
            ("PUSH0 MLOAD", 2 + 3 + 3),
            ("0x20 PUSH0 KECCAK256", 3 + 2 + 30 + 6 + 3),
        ] {
            for (src, before) in after_two_branches(&format!("{effect} STOP")) {
                let contract = compile_asm(&src, &[]);
                for (missing, status) in [(1, Status::OutOfGas), (0, Status::Success)] {
                    with_ctx(|ctx| {
                        contract.run(ctx, before + cost - missing);
                        let shows = !ctx.host.asked.is_empty() || ctx.memory.size() > 0;
                        assert_eq!((ctx.status, shows), (status, missing == 0), "{src}");
                    });
                }
            }
        }
    }

    /// Only the first block leads to the second, and so on, so they are generated as one.
    #[test]
    fn blocks_that_go_on() {
        // Also with any amount of gas that is enough for the first block but not for all.
        check_cost("PUSH0 POP a: PUSH0 POP b: STOP", &[], 2 + 2 + 1 + 2 + 2 + 1);
        // EVM memory grows to 9 words, and then to 3 words from a pointer that both blocks use.
        check_cost("0x7 PUSH0 MSTORE a: 0x7 0x100 MSTORE STOP", &[], 3 + 2 + 3 + 1 + 3 + 3 + 3 + 3 * 9);
        let pointer = at_run_time(&word(0));
        check_cost(&format!("{pointer} DUP1 MLOAD POP a: 0x40 ADD MLOAD POP STOP"), &[], 12 + 8 + 1 + 11 + 3 * 3);
        // f(x, 1) returns 1 - x and 1. In the second block, the small word is where x was at the start of f. The return
        // address stays on the EVM stack from block to block.
        let x = wide(10);
        let src = format!(
            "@back {} 0x100 CALLDATALOAD ISZERO @f JUMP back: 0x0 SSTORE 0x1 SSTORE STOP
             f: SWAP1 DUP2 a: SUB b: SWAP2 JUMP",
            at_run_time(&x)
        );
        assert_eq!(stored(&src, &[("f", 2, 2)]), [(0, word(1)), (1, word(1).wrapping_sub(x))]);
    }

    /// What the next block costs must not show, not even that it grows EVM memory.
    #[test]
    fn gas_at_the_end_of_a_block_that_goes_on() {
        let left = |before: u64| U256::from(GAS - before);
        let src = "PUSH0 PUSH0 MSTORE GAS a: GAS b: PUSH0 0x100 MSTORE 0x1 SSTORE PUSH0 SSTORE STOP";
        let first = 2 + 2 + 3 + 3 + 2;
        assert_eq!(stored(src, &[]), [(1, left(first + 1 + 2)), (0, left(first))]);
        // SSTORE needs more than 2300 gas, and here it takes 100. The call takes 100, and 63/64 of what is left.
        let call = "PUSH0 PUSH0 PUSH0 PUSH0 0x7 PUSH0 NOT STATICCALL";
        for (last, before, after) in [("PUSH0 PUSH0 SSTORE", 4 + 2301, 2301 - 100), (call, 16 + 100 + 6400, 100)] {
            let contract = compile_asm(&format!("PUSH0 MLOAD POP {last} a: 0x100 MLOAD POP STOP"), &[]);
            let end = run(&contract, 2 + 3 + 2 + 3 + before);
            // EVM memory grows from 1 word to 9.
            let next = 1 + 3 + 3 + 2 + 3 * 8;
            assert_eq!((end.status, end.gas_left), (Status::Success, after - next), "{last}");
        }
    }

    /// The blocks after `a` go on after it, and so come before the loop, which leads back to its start later.
    #[test]
    fn a_loop_after_blocks_that_go_on() {
        // The mock's call data is not zero at 0, and ends before 0x100.
        for (offset, expected) in [(0x100, (7, 0)), (0, (8, 49))] {
            let src = format!(
                "0x3 0x{offset:x} CALLDATALOAD @a JUMPI loop: DUP1 @more JUMPI 0x7 SSTORE STOP
                 more: 0x1 SWAP1 next: SUB @loop JUMP a: 0x4 b: ADD c: DUP1 d: MUL e: 0x8 SSTORE STOP"
            );
            assert_eq!(stored(&src, &[]), [(expected.0, word(expected.1))]);
        }
    }

    #[test]
    fn gas_instruction() {
        assert_eq!(stored("GAS 0x7 POP GAS 0x0 SSTORE 0x1 SSTORE STOP", &[]), [(0, word(GAS - 9)), (1, word(GAS - 2))]);
        // In a function, and after it has returned. `results` decides where the gas left is returned.
        for results in 0..=3 {
            let pops = "POP ".repeat(results);
            let pushes = "0x1 SWAP1 ".repeat(results);
            let src = format!(
                "@back @f JUMP back: GAS 0x0 SSTORE {pops} STOP
                 f: GAS 0x1 SSTORE {pushes} JUMP"
            );
            let inside = GAS - 14 - 3;
            let after = inside - 3 - 20_000 - 6 * results as u64 - 8 - 3;
            assert_eq!(stored(&src, &[("f", 0, results as u16)]), [(1, word(inside)), (0, word(after))], "{results}");
        }
    }

    #[test]
    fn small_and_large_words_from_different_ways() {
        // Each gets the word of the first way and of the second, and is told by the call data which way to go.
        let paths: [(fn(&str, &str) -> String, &[Function]); 6] = [
            (|x, y| format!("@second JUMPI {x} @join JUMP second: {y} join: 0x0 SSTORE STOP"), &[]),
            (
                |x, y| {
                    format!(
                        "@second JUMPI @back {x} @f JUMP second: @back {y} @f JUMP back: STOP \
                         f: 0x0 SSTORE JUMP"
                    )
                },
                &[("f", 1, 0)],
            ),
            // Without a return address. The other argument has another size.
            (
                |x, y| format!("@second JUMPI 0x0 {x} @f JUMP second: 0x0 {y} @f JUMP f: SWAP1 SSTORE STOP"),
                &[("f", 2, 0)],
            ),
            (
                |x, y| {
                    format!(
                        "@back SWAP1 @f JUMP back: 0x0 SSTORE STOP \
                         f: @second JUMPI {x} SWAP1 JUMP second: {y} SWAP1 JUMP"
                    )
                },
                &[("f", 1, 1)],
            ),
            // One way is a tail call, and `g` is also called by itself, where its result is not used.
            (
                |x, y| {
                    format!(
                        "@back SWAP1 @f JUMP back: @end @g JUMP end: POP 0x0 SSTORE STOP \
                         f: @second JUMPI @g JUMP second: {y} SWAP1 JUMP g: {x} SWAP1 JUMP"
                    )
                },
                &[("f", 1, 1), ("g", 0, 1)],
            ),
            // The second way comes after the first, in a loop.
            (
                |x, y| {
                    format!(
                        "{x} loop: SWAP1 @second JUMPI 0x0 SSTORE STOP \
                         second: POP 0x0 {y} @loop JUMP"
                    )
                },
                &[],
            ),
        ];
        let words = [word(0), word(7), U256::ONE << 64, U256::ONE << 159, wide(10)];
        for (path, functions) in paths {
            for (x, y) in words.iter().flat_map(|x| words.iter().map(move |y| (x, y))) {
                let src = path(&format!("0x{x:x}"), &format!("0x{y:x}"));
                let contract = compile_asm(&format!("0x0 CALLDATALOAD {src}"), functions);
                for (input, expected) in [(&[0; 32], x), (&[1; 32], y)] {
                    let end = run_with(&contract, GAS, |ctx| ctx.input = input[..].into());
                    assert_eq!(end.stored, [(0, *expected)], "{src}");
                }
            }
        }
    }

    #[test]
    fn a_small_word_in_a_slot_that_held_a_large_one() {
        // The slot has a large word, then 1 in `small`, which `join` takes over as it is. It gets a large one as well.
        let large = at_run_time(&wide(10));
        let src = format!(
            "{large} @first JUMP first: POP {} 0x1 AND @small JUMP \
             small: 0x100 CALLDATALOAD @other JUMPI @join JUMP other: POP {large} @join JUMP \
             join: 0x0 SSTORE STOP",
            at_run_time(&word(1))
        );
        assert_eq!(stored(&src, &[]), [(0, word(1))]);
    }

    #[test]
    fn an_offset_after_an_access() {
        // That the access did not end the contract limits the offset, to more than the largest one here.
        let offset = word(32 * 40);
        let src = format!("{} DUP1 MLOAD POP @next JUMP next: 0x0 SSTORE STOP", at_run_time(&offset));
        assert_eq!(stored(&src, &[]), [(0, offset)]);
    }

    #[test]
    fn words_that_grow() {
        let expected = [(0, U256::ONE << 200)];
        let recursion = "@back 0x5 @f JUMP back: 0x0 SSTORE STOP
                         f: DUP1 @more JUMPI POP 0x1 SWAP1 JUMP
                         more: @back2 SWAP1 0x1 SWAP1 SUB @f JUMP back2: 0x10000000000 MUL SWAP1 JUMP";
        assert_eq!(stored(recursion, &[("f", 1, 1)]), expected);
        let in_a_loop = "0x1 0x5 loop: SWAP1 0x10000000000 MUL SWAP1 0x1 SWAP1 SUB DUP1 @loop JUMPI
                         POP 0x0 SSTORE STOP";
        assert_eq!(stored(in_a_loop, &[]), expected);
    }

    #[test]
    fn words_after_a_branch_that_compares_them() {
        let largest = [word(1), word(u64::MAX), U256::MAX];
        let values = [word(0), word(1), word(u64::MAX), U256::ONE << 64, U256::MAX];
        let all = |numbers: &[U256]| -> Vec<[U256; 2]> {
            numbers.iter().flat_map(|x| numbers.iter().map(|y| [*x, *y])).collect()
        };
        const COMPARISONS: [&str; 4] = ["LT", "GT", "EQ", "XOR"];
        for n in 0..64 {
            let (one, other) = (COMPARISONS[n % 4], COMPARISONS[n / 4 % 4]);
            let (both, negation) = (["AND", "OR"][n / 16 % 2], ["", "ISZERO"][n / 32]);
            for max in all(&largest) {
                let src = format!(
                    "0x0 CALLDATALOAD 0x{:x} AND 0x20 CALLDATALOAD 0x{:x} AND
                     DUP2 DUP2 {one} DUP3 DUP3 {other} {both} {negation} @other JUMPI
                     0x1 SSTORE 0x0 SSTORE STOP other: 0x1 SSTORE 0x0 SSTORE STOP",
                    max[0], max[1]
                );
                let contract = compile_asm(&src, &[]);
                for x in all(&values) {
                    let input = x.map(|x| x.to_be_bytes::<32>()).concat().leak();
                    let end = run_with(&contract, GAS, |ctx| ctx.input = (&*input).into());
                    assert_eq!(end.stored, [(1, x[1] & max[1]), (0, x[0] & max[0])], "{src} {x:?}");
                }
            }
        }
    }

    #[test]
    fn evm_stack_limit_without_recursion() {
        for (pushes, status) in [(1023, Status::Success), (1024, Status::EvmStackOverflow)] {
            // GAS ends a gas segment, and each of them checks the limit.
            for src in ["GAS ".to_string() + &"PUSH0 ".repeat(pushes), "PUSH0 ".repeat(pushes) + "GAS "] {
                assert_eq!(run(&compile_asm(&(src + "STOP"), &[]), GAS).status, status);
            }
        }
    }

    #[test]
    fn evm_stack_limit_without_a_return_address() {
        // f never returns and gets no return address, so its argument is the lowest slot.
        for (pushes, status) in [(1023, Status::Success), (1024, Status::EvmStackOverflow)] {
            let pushes = "PUSH0 ".repeat(pushes);
            let src = format!("0x2 @f JUMP f: DUP1 ISZERO @done JUMPI 0x1 SWAP1 SUB @f JUMP done: {pushes} STOP");
            assert_eq!(run(&compile_asm(&src, &[("f", 1, 0)]), GAS).status, status);
        }
    }

    #[test]
    fn evm_stack_limit_in_recursion() {
        // f(n) calls f(n - 1). Each level adds two slots, and the innermost uses four.
        let f = "f: DUP1 ISZERO @done JUMPI @back2 0x1 DUP3 SUB @f JUMP back2: done: POP JUMP";
        let status = |src: String| run(&compile_asm(&src, &[("f", 1, 0), ("g", 1, 0)]), GAS).status;
        for (n, below, expected) in [
            (510, 0, Status::Success),
            (511, 0, Status::EvmStackOverflow),
            (509, 2, Status::Success),
            (509, 3, Status::EvmStackOverflow),
        ] {
            let push = "PUSH0 ".repeat(below);
            let pop = "POP ".repeat(below);
            assert_eq!(status(format!("{push} @back 0x{n:x} @f JUMP back: {pop} STOP {f} g: POP JUMP")), expected);
            // The slots in use below f are its caller's.
            let g = format!("g: {push} @back3 DUP{} @f JUMP back3: {pop} POP JUMP", below + 2);
            let expected = if n + below as u64 / 2 >= 510 { Status::EvmStackOverflow } else { expected };
            assert_eq!(status(format!("@back 0x{n:x} @g JUMP back: STOP {f} {g}")), expected);
        }
    }

    /// Each round calls the host. Only gas or the native stack ends these.
    const ENDLESS: [(&str, &[Function]); 3] = [
        // At a constant EVM stack depth: f gives up its return address and calls itself.
        ("@m @f JUMP m: STOP f: POP 0x7 SLOAD POP @m2 @f JUMP m2: STOP", &[("f", 0, 0)]),
        // f and g take turns, and g passes three words that do not all fit in registers.
        (
            "@m @f JUMP m: STOP
            f: POP @r 0x1 0x2 0x3 @g JUMP r: STOP
            g: 0x7 SLOAD POP POP POP POP POP @m2 @f JUMP m2: STOP",
            &[("f", 0, 0), ("g", 3, 0)],
        ),
        // f never returns. g gives up its return address and never comes back from f.
        ("@f JUMP f: @c @g JUMP c: STOP g: POP 0x7 SLOAD POP @f JUMP", &[("f", 0, 0), ("g", 0, 0)]),
    ];

    fn on_native_stack_of<T: Send>(size: usize, f: impl FnOnce() -> T + Send) -> T {
        std::thread::scope(|s| std::thread::Builder::new().stack_size(size).spawn_scoped(s, f).unwrap().join().unwrap())
    }

    #[test]
    fn endless_recursion_ends_before_the_native_stack_does() {
        for (src, functions) in ENDLESS {
            for size in [512 << 10, 2 << 20] {
                let (status, calls, native_stack) = on_native_stack_of(size, || {
                    let mut end = None;
                    with_ctx(|ctx| {
                        compile_asm(src, functions).run(ctx, u64::MAX);
                        end = Some((ctx.status, ctx.host.asked.len(), ctx.host.native_stack));
                    });
                    end.unwrap()
                });
                assert_eq!(status, Status::InternalError, "{src}");
                assert!(calls > 500, "{calls}");
                // The helper between native code and the host needs some of it.
                assert!(native_stack + (32 << 10) >= Options::default().host_native_stack, "{native_stack}");
            }
            // With less gas, that is what ends it.
            assert_eq!(run(&compile_asm(src, functions), 20_000).status, Status::OutOfGas);
        }

        let options = &Options { host_native_stack: usize::MAX, ..test_utils::options() };
        let contract = compile_checked(&lift(&[], &[], &[], options).unwrap(), options);
        assert_eq!(run(&contract, GAS).status, Status::InternalError);
    }

    /// Calls `f` when at most `free` bytes of native stack are left, and little less.
    fn with_only(free: usize, f: &mut dyn FnMut()) {
        let used = std::hint::black_box([1u8; 512]);
        if native_stack_left() > free {
            with_only(free, f)
        } else {
            f()
        }
        std::hint::black_box(used); // so that this is no tail call
    }

    #[test]
    fn values_that_wait_for_a_call_need_native_stack() {
        let hold = |call: &str| format!("{} {call} {} PUSH0 SSTORE JUMP", "0x7 SLOAD ".repeat(300), "ADD ".repeat(299));
        let (f, g) = (hold("@a @g JUMP a:"), hold("0x7 SLOAD POP"));
        let contract = compile_asm(&format!("@m @f JUMP m: STOP f: {f} g: {g}"), &[("f", 0, 0), ("g", 0, 0)]);
        let small = compile_asm("@m @f JUMP m: STOP f: @a @g JUMP a: JUMP g: JUMP", &[("f", 0, 0), ("g", 0, 0)]);
        let words = (contract.required_native_stack - small.required_native_stack) / 32;
        assert!((590..700).contains(&words), "{words}");
    }

    #[test]
    fn arguments_need_native_stack() {
        let required = |g: &str, functions: &[Function]| {
            compile_asm(&format!("@m @f JUMP m: STOP f: {g} g: {} JUMP", "POP ".repeat(100)), functions)
                .required_native_stack
        };
        // Not PUSH0: limbs that are known to be zero are not passed.
        let push = "PUSH0 NOT ".repeat(100);
        let bytes_of_100_words = 8 * 4 * 100;
        // Both frames have room for g's arguments: f's for the tail call, though f also waits for h.
        let tail_call =
            required(&format!("@r @h JUMP r: {push} @g JUMP h: JUMP"), &[("f", 0, 0), ("g", 100, 0), ("h", 0, 0)]);
        let none = required("@r @h JUMP r: JUMP h: JUMP", &[("f", 0, 0), ("h", 0, 0)]);
        assert!(tail_call - none >= 2 * bytes_of_100_words, "{}", tail_call - none);
    }

    /// Crashes if native code uses more native stack than `run` requires, or a helper more than 64 KiB.
    #[test]
    fn the_required_native_stack_is_enough() {
        // f passes 30 words to g, and most of them do not fit in registers.
        let (gas, pop) = ("GAS ".repeat(30), "POP ".repeat(30));
        let many_words = format!("@m @f JUMP m: STOP f: @r {gas} @g JUMP r: JUMP g: 0x7 SLOAD POP {pop} JUMP");
        let sources: [(&str, &[Function]); 7] = [
            ("0x5 0x6 0x7 MULMOD STOP", &[]),
            ("0x5 0x6 0x7 ADDMOD STOP", &[]),
            ("0x7 PUSH0 NOT EXP STOP", &[]),
            ("0x40 0x7 KECCAK256 STOP", &[]),
            ("PUSH0 PUSH0 0x40 PUSH0 0x1 0x7 0x9 CALL STOP", &[]),
            ("0x3 0x40 PUSH0 0x7 CREATE2 STOP", &[]),
            (&many_words, &[("f", 0, 0), ("g", 30, 0)]),
        ];
        let options = &Options { host_native_stack: 64 << 10, ..test_utils::options() };
        for (src, functions) in sources {
            on_native_stack_of(1 << 20, || {
                let (code, labels) = asm(src);
                let functions: Vec<_> = functions.iter().map(|&(name, p, r)| function(&labels, name, p, r)).collect();
                let contract = compile_checked(&lift(&code, &functions, &[], options).unwrap(), options);
                with_ctx(|ctx| {
                    let required = contract.required_native_stack;
                    with_only(required, &mut || _ = contract.run(ctx, GAS));
                    assert_eq!((ctx.status, ctx.host.asked.len()), (Status::InternalError, 0), "{src}");
                    ctx.status = Status::Running;
                    with_only(required + 4096, &mut || _ = contract.run(ctx, GAS));
                    assert_eq!(ctx.status, Status::Success, "{src}");
                });
            });
        }
    }

    #[test]
    fn a_host_panic_passes_through() {
        let sources: [(&str, &[Function]); 4] = [
            ("0x7 SLOAD STOP", &[]),
            // Through the dispatcher and two functions, which hold values in registers and in memory.
            (
                "CALLER 0x11 GAS @m 0x1 0x2 0x3 @f JUMP m: SSTORE SSTORE SSTORE STOP
                f: GAS CALLER ADDRESS @r 0x4 @g JUMP
                r: 0x21 SSTORE 0x22 SSTORE 0x23 SSTORE 0x24 SSTORE POP POP POP PUSH0 PUSH0 PUSH0 SWAP3 JUMP
                g: CALLER GAS 0x7 SLOAD 0x31 SSTORE 0x32 SSTORE 0x33 SSTORE SWAP1 JUMP",
                &[("f", 3, 3), ("g", 1, 1)],
            ),
            // From a tail call that passes more than its caller got.
            (
                "@m @f JUMP m: STOP
                f: 0x1 0x2 0x3 0x4 0x5 @g JUMP
                g: 0x7 SLOAD POP POP POP POP POP POP JUMP",
                &[("f", 0, 0), ("g", 5, 0)],
            ),
            // From a helper that calls the host while it holds a buffer.
            ("PUSH0 PUSH0 PUSH0 PUSH0 0x1 0x7 0x9 CALL STOP", &[]),
        ];
        for (src, functions) in sources {
            let contract = compile_asm(src, functions);
            let before = run(&contract, GAS);
            assert_eq!(before.status, Status::Success, "{src}");
            for _ in 0..3 {
                with_ctx(|ctx| {
                    (ctx.host.fails_at, ctx.host.panics) = (Some(0), true);
                    let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| contract.run(ctx, GAS)));
                    assert_eq!(panic.unwrap_err().downcast_ref(), Some(&"the host panics"), "{src}");
                    assert_eq!(ctx.host.asked.len(), 1);
                });
            }
            assert_eq!(run(&contract, GAS), before);
        }
    }

    #[test]
    #[should_panic(expected = "a deploy-time value is missing")]
    fn every_deploy_value_must_be_there() {
        let options = &test_utils::options();
        let mut code = [0; 67];
        (code[0], code[33]) = (0x7f, 0x7f); // two PUSH32, and then STOP
        let sites = [DeployValue { id: 1, start: 1, len: 32 }, DeployValue { id: 0, start: 34, len: 32 }];
        let contract = compile_checked(&lift(&code, &[], &sites, options).unwrap(), options);
        assert_eq!(
            run_with(&contract, GAS, |ctx| ctx.deploy_values = [U256::ZERO; 2][..].into()).status,
            Status::Success
        );
        with_ctx(|ctx| {
            ctx.deploy_values = [U256::ZERO][..].into();
            contract.run(ctx, GAS);
        });
    }

    #[test]
    fn live_ranges_of_a_loop() {
        let mut f = ir::Function::new();
        f.signature.params = vec![AbiParam::new(I64); 2];
        let mut context = FunctionBuilderContext::new();
        let mut b = FunctionBuilder::new(&mut f, &mut context);
        let [first, body, last] = std::array::from_fn(|_| b.create_block());
        b.append_block_params_for_function_params(first);
        let counter = b.append_block_param(body, I64);
        b.switch_to_block(first);
        let [start, result] = b.block_params(first).try_into().unwrap();
        b.ins().jump(body, &[start.into()]);
        b.switch_to_block(body);
        let next = b.ins().iadd_imm_s(counter, -1);
        b.ins().brif(next, body, &[next.into()], last, &[]);
        b.switch_to_block(last);
        b.ins().return_(&[result]);
        b.seal_all_blocks();
        let isa = cranelift_native::builder().unwrap().finish(settings::Flags::new(settings::builder())).unwrap();
        b.finalize(isa.frontend_config());
        // `result` is alive in all three blocks; `start`, `counter` and `next` in one each.
        let sum = 3 + 1 + 1 + 1;
        assert_eq!(live_ranges(&f, u64::MAX), sum);
        assert!((1..sum).contains(&live_ranges(&f, 0)), "does not stop early");
    }

    #[test]
    fn refuses_what_cranelift_can_hardly_compile() {
        let words = |n| "CALLVALUE CALLDATALOAD ".repeat(n);
        let compiles = |source: String, opt_level| {
            let options = Options { opt_level, ..Options::default() };
            let lifted = lift(&asm(&(source + "STOP")).0, &[], &[], &options).unwrap();
            let error = compile::<Mock>(&lifted, &options).err();
            assert!(error.iter().all(|e| e.contains("max_live_ranges")), "{error:?}");
            error.is_none()
        };
        let many_live_words = words(1000) + &"MLOAD ".repeat(3000) + &"SSTORE ".repeat(500);
        assert!(!compiles(many_live_words, crate::OptLevel::None));
        // Few words are alive here, until the optimizer moves instructions.
        let moved = words(8) + &"MLOAD SWAP2 AND CALLVALUE ".repeat(1600) + &"SSTORE ".repeat(4);
        assert!(compiles(moved.clone(), crate::OptLevel::None));
        assert!(!compiles(moved, crate::OptLevel::Speed));
    }

    #[test]
    fn live_ranges_add_up_over_functions() {
        let body = |name: &&str| format!("{name}: JUMPDEST {} SWAP1 JUMP ", "DUP1 MLOAD ADD ".repeat(50));
        let call =
            |name: &&str| format!("CALLVALUE @after_{name} SWAP1 @{name} JUMP after_{name}: JUMPDEST 0x0 SSTORE ");
        let needed = |names: &[&str]| {
            let (calls, bodies): (String, String) = names.iter().map(|name| (call(name), body(name))).unzip();
            let source = calls + "STOP " + &bodies;
            let (code, labels) = asm(&source);
            let functions: Vec<_> = names.iter().map(|name| function(&labels, name, 1, 1)).collect();
            let lifted = lift(&code, &functions, &[], &Options::default()).unwrap();
            let compiles =
                |max_live_ranges| compile::<Mock>(&lifted, &Options { max_live_ranges, ..Options::default() }).is_ok();
            let (mut too_low, mut enough) = (0, Options::default().max_live_ranges);
            while enough - too_low > 1 {
                let middle = (too_low + enough) / 2;
                *if compiles(middle) { &mut enough } else { &mut too_low } = middle;
            }
            enough
        };
        assert!(needed(&["f", "g"]) > needed(&["f"]) * 3 / 2);
    }
}
