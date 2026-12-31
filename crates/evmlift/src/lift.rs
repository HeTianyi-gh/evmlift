//! Verifier and lifter: abstract interpretation of the EVM stack per function, with one copy of a block per EVM stack
//! shape. A shape is the EVM stack depth plus the positions of jump labels and of the function's return address. A
//! function's frame is its part of the EVM stack, from its return address up.
//!
//! A contract is accepted only if every jump resolves statically, every function respects its stated arity, and
//! shapes stay bounded; anything else is an issue and the contract must not be compiled.

use crate::Options;
use crate::analysis::identify_functions;
use crate::opcode::{self, OpInfo, Spec};
use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::ops::Range;

pub const MAX_SHAPES_PER_BLOCK: usize = 64;

/// An internal function: found by `identify_functions`, or an entry of solc's `functionDebugData` with an `entryPoint`.
#[derive(Clone, Debug)]
pub struct FunctionInfo {
    pub name: String,
    pub entry: u32,
    pub params: u16,
    pub rets: u16,
}

/// Site of a deploy-time value: code bytes known only at deployment. Sites with the same `id` hold the same value.
#[derive(Clone, Copy, Debug)]
pub struct DeployValue {
    pub id: u32,
    pub start: u32,
    pub len: u32,
}

/// 256-bit constant, least significant limb first.
pub type Limbs = [u64; 4];

#[derive(Clone, Copy, Debug)]
pub struct Insn {
    pub pc: u32,
    pub op: u8,
    /// PUSH immediate (zero for other opcodes).
    pub imm: Limbs,
    pub deploy_value: Option<u32>,
}

pub struct Code {
    pub insns: Vec<Insn>,
    /// Instruction index by pc; `u32::MAX` inside PUSH immediates.
    idx_of_pc: Vec<u32>,
    pub jumpdests: HashSet<u32>,
}

impl Code {
    /// The whole byte string is decoded, trailing data included: the EVM accepts jumps to a JUMPDEST anywhere.
    pub fn decode(bytes: &[u8], deploy_values: &[DeployValue]) -> Code {
        let value_at: HashMap<u32, DeployValue> = deploy_values.iter().map(|v| (v.start, *v)).collect();
        let mut insns = Vec::new();
        let mut idx_of_pc = vec![u32::MAX; bytes.len()];
        let mut i = 0;
        while i < bytes.len() {
            let op = bytes[i];
            let n = opcode::push_len(op);
            let avail = n.min(bytes.len() - i - 1);
            // A PUSH cut off by the end of code reads zeros there.
            let mut be = [0u8; 32];
            be[32 - n..32 - n + avail].copy_from_slice(&bytes[i + 1..i + 1 + avail]);
            let mut imm = [0u64; 4];
            for (limb, chunk) in imm.iter_mut().zip(be.rchunks(8)) {
                *limb = u64::from_be_bytes(chunk.try_into().unwrap());
            }
            let value = value_at.get(&(i as u32 + 1)).filter(|v| n > 0 && v.len as usize == n && avail == n);
            idx_of_pc[i] = insns.len() as u32;
            insns.push(Insn { pc: i as u32, op, imm, deploy_value: value.map(|v| v.id) });
            i += 1 + n;
        }
        let jumpdests: HashSet<u32> = insns.iter().filter(|x| x.op == opcode::JUMPDEST).map(|x| x.pc).collect();
        Code { insns, idx_of_pc, jumpdests }
    }

    /// Whether `v` cannot change what runs: it is exactly the operand of a PUSH, or in the data from `end` on. Anywhere
    /// else its bytes could be read as instructions, or as a PUSH that swallows a JUMPDEST.
    fn allows(&self, v: &DeployValue, end: usize) -> bool {
        let (start, len) = (v.start as usize, v.len as usize);
        if start >= end {
            return len <= 32 && start + len <= self.idx_of_pc.len();
        }
        let push = v.start.checked_sub(1).and_then(|pc| self.idx(pc)).map(|i| self.insns[i]);
        push.is_some_and(|p| p.deploy_value == Some(v.id) && opcode::push_len(p.op) == len)
    }

    fn idx(&self, pc: u32) -> Option<usize> {
        self.idx_of_pc.get(pc as usize).filter(|&&i| i != u32::MAX).map(|&i| i as usize)
    }
}

/// Abstract value of an EVM stack slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AV {
    /// A pushed constant that is the position of a JUMPDEST.
    Label(u32),
    /// The current function's return address.
    Ret,
    Const(Limbs),
    /// Unknown data.
    V,
    /// Unknown data, but slots with the same number hold the same. Only while a block is followed.
    Tracked(usize),
    /// Whether the tracked data with this number is zero. Only while a block is followed.
    IsZero(usize),
}

impl AV {
    fn untracked(self) -> AV {
        if let AV::Tracked(_) | AV::IsZero(_) = self { AV::V } else { self }
    }
}

/// The value, if it is known.
fn limbs_of(v: &AV) -> Option<Limbs> {
    match *v {
        AV::Const(limbs) => Some(limbs),
        AV::Label(pc) => Some([pc as u64, 0, 0, 0]),
        _ => None,
    }
}

/// The value, if it is known and fits in an `i32`, like an offset in a machine instruction.
fn small_constant(v: &AV) -> Option<u64> {
    limbs_of(v).and_then(small)
}

/// The value, if it leaves room to add another one and still fits in an `i32`.
pub fn small(limbs: Limbs) -> Option<u64> {
    matches!(limbs, [..=0x3fff_ffff, 0, 0, 0]).then_some(limbs[0])
}

fn set_zero(st: &mut [AV], tracked: usize) {
    st.iter_mut().filter(|v| **v == AV::Tracked(tracked)).for_each(|v| *v = AV::Const([0; 4]));
}

/// One entry per EVM stack slot: 0 = data, 1 = return address, 2 + pc = label.
type Shape = Box<[u32]>;

fn shape_of(st: &[AV]) -> Shape {
    st.iter()
        .map(|v| match v {
            AV::Label(pc) => pc + 2,
            AV::Ret => 1,
            _ => 0,
        })
        .collect()
}

/// Where a resolved jump goes. Copies are indices into `LiftedFn::copies`, callees into `Lifted::fns`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Edge {
    Copy(usize),
    /// `base` is the caller's EVM stack depth below the callee's return address slot.
    Call { callee: usize, base: usize, cont: usize },
    /// The callee returns to our caller. Its results are ours, together with the `base` slots below them.
    TailCall { callee: usize, base: usize },
    /// Call of a function that never returns, so our frame is given up. solc may omit the return address: `base` is
    /// then -1 at the bottom of the frame, and the callee's return address slot does not exist.
    Diverge { callee: usize, base: isize },
    Return,
}

/// How a block copy ends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Exit {
    /// The last instruction ends the contract call.
    Halt,
    Jump(Edge),
    /// JUMPI, to copies of this function. If the condition is known, both are the same.
    Branch { taken: usize, fall: usize },
}

/// A block analysed under one entry shape.
#[derive(Clone, Debug)]
pub struct Copy {
    pub block: u32,
    pub entry: Vec<AV>,
    pub insns: Range<usize>,
    pub exit: Exit,
    /// Its accesses at constant offsets leave EVM memory with at least this many bytes.
    pub evm_memory_end: u64,
}

#[derive(Debug)]
pub struct LiftedFn {
    /// `None` for the dispatcher (code entry at pc 0).
    pub info: Option<FunctionInfo>,
    /// Some instruction accesses the return address slot, so it must exist.
    touches_return_address: bool,
    /// The function starts at copy 0. Only the dispatcher of empty code has none.
    pub copies: Vec<Copy>,
}

/// Why the verifier rejects a contract.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Issue {
    /// The target of a jump is not a constant.
    UnresolvedJump,
    TargetNotJumpdest,
    /// An instruction reads below the frame of its function.
    BelowFrame,
    ReturnAddressAsData,
    ReturnAddressAsArgument,
    ReturnAddressAsResult,
    /// The return address is an operand of the instruction that ends the contract call.
    ReturnAddressInTerminator,
    /// A function returns with an EVM stack that does not match the result count solc reports.
    ReturnDepth,
    /// A call lacks arguments or a return address.
    CallUnderflow,
    /// The return address of a call is not a known position.
    UnresolvedContinuation,
    /// The entry point solc reports for a function is not an instruction.
    EntryNotInstruction,
    RunsOffTheEnd,
    /// A deploy-time value is neither exactly the operand of a PUSH nor in the data after the code, or two share one.
    /// Or its id, which indexes a table, is not less than the number of places.
    InvalidDeployValue,
    /// A block is reached with more EVM stack shapes than we allow.
    TooManyShapes,
    /// The contract needs more than `Options::max_tracked_evm_stack_slots`.
    TooManyEvmStackSlots,
    /// The contract needs more than `Options::max_lifted_instructions`.
    TooManyInstructions,
}

/// Details, in words, for every kind of issue found.
pub type Issues = BTreeMap<Issue, Vec<String>>;

pub struct Lifted {
    pub code: Code,
    pub spec: Spec,
    pub fns: Vec<LiftedFn>,
    /// Index in `fns` of the dispatcher: the code at pc 0, where the EVM starts every run. Nothing calls it.
    pub dispatcher: usize,
}

impl Lifted {
    /// Position after the last instruction that can run. The rest is data, whatever it looks like.
    pub fn code_end(&self) -> usize {
        let last = self.fns.iter().flat_map(|f| &f.copies).map(|c| c.insns.end).max().unwrap_or(0);
        self.code.insns.get(last).map_or(self.code.idx_of_pc.len(), |ins| ins.pc as usize)
    }
}

/// What a JUMP calls.
pub(crate) struct Callee {
    pub function: usize,
    pub params: usize,
    /// `None` while the function is not known to return.
    pub rets: Option<usize>,
}

/// What an analysis has to know about functions. There are two answers: the list that the verifier was given, and what
/// `analysis::identify_functions` has learned so far.
pub(crate) trait Functions {
    fn info(&self, function: usize) -> &FunctionInfo;
    /// What a JUMP to `target` with EVM stack `st` calls, if anything.
    fn callee(&self, target: u32, st: &[AV]) -> Option<Callee>;
    /// Whether `function` may have this many results.
    fn may_return(&self, function: usize, results: usize) -> bool;
}

struct Funcs {
    info: Vec<FunctionInfo>,
    by_entry: HashMap<u32, usize>,
    returns: Vec<Cell<bool>>,
}

impl Functions for Funcs {
    fn info(&self, function: usize) -> &FunctionInfo {
        &self.info[function]
    }

    fn callee(&self, target: u32, _: &[AV]) -> Option<Callee> {
        let &function = self.by_entry.get(&target)?;
        let FunctionInfo { params, rets, .. } = self.info[function];
        let rets = self.returns[function].get().then_some(rets as usize);
        Some(Callee { function, params: params as usize, rets })
    }

    fn may_return(&self, function: usize, results: usize) -> bool {
        results == self.info[function].rets as usize
    }
}

pub fn lift(
    bytes: &[u8],
    functions: &[FunctionInfo],
    deploy_values: &[DeployValue],
    options: &Options,
) -> Result<Lifted, Issues> {
    let code = Code::decode(bytes, deploy_values);
    let by_pc: BTreeMap<u32, FunctionInfo> = functions.iter().map(|f| (f.entry, f.clone())).collect();
    let info: Vec<FunctionInfo> = by_pc.into_values().collect();
    let by_entry = info.iter().enumerate().map(|(i, f)| (f.entry, i)).collect();
    let funcs = Funcs { returns: vec![Cell::new(false); info.len()], info, by_entry };

    // Which functions can return: at first none, so that functions that only ever call each other do not. A function
    // with issues counts as not returning, and the contract is refused.
    //
    // What is found still covers all that can happen when more functions are known to return: entries only lose
    // precision, and an analysis goes on where a call of such a function ended it. Starting again each time could take
    // minutes for hostile code.
    let slots_left = Cell::new(options.max_tracked_evm_stack_slots);
    let instructions_left = Cell::new(options.max_lifted_instructions);
    let new = |f| Analysis::new(&code, &funcs, Some(f), options.spec, &slots_left, &instructions_left);
    let mut analyses: Vec<Analysis> = (0..funcs.info.len()).map(new).collect();
    // Indexed by callee: the function and the copy that end with the call.
    let mut calls: Vec<Vec<(usize, usize)>> = vec![Vec::new(); analyses.len()];
    // Round by round, and in the order of their entries within a round.
    let mut work: BTreeSet<(usize, usize)> = (0..analyses.len()).map(|f| (0, f)).collect();
    while let Some((round, f)) = work.pop_first() {
        let a = &mut analyses[f];
        a.run();
        for (callee, c) in std::mem::take(&mut a.diverges) {
            calls[callee].push((f, c));
        }
        if a.returns && a.issues.is_empty() {
            funcs.returns[f].set(true);
            for (caller, c) in std::mem::take(&mut calls[f]) {
                if !funcs.returns[caller].get() {
                    analyses[caller].work.push(c);
                    work.insert((round + (caller <= f) as usize, caller));
                }
            }
        }
    }
    let mut found: Vec<Issues> = analyses.into_iter().map(|a| a.issues).collect();

    // The dispatcher goes first, so function `f` of `funcs` is `f + 1` in edges.
    let (mut fns, mut issues) = (Vec::new(), Issues::new());
    slots_left.set(options.max_tracked_evm_stack_slots);
    instructions_left.set(options.max_lifted_instructions);
    for current_function in std::iter::once(None).chain((0..funcs.info.len()).map(Some)) {
        let mut a = Analysis::new(&code, &funcs, current_function, options.spec, &slots_left, &instructions_left);
        a.run();
        // In this order there may be fewer copies, and so no issue. But then callers do not know whether it returns.
        if let Some(f) = current_function
            && a.issues.is_empty()
        {
            a.issues = std::mem::take(&mut found[f]);
        }
        if a.issues.is_empty() {
            fns.push(a.finish());
        } else {
            a.issues.into_iter().for_each(|(kind, details)| issues.entry(kind).or_default().extend(details));
        }
    }
    if !issues.is_empty() {
        return Err(issues);
    }

    check_missing_return_addresses(&mut fns, &mut issues);
    let lifted = Lifted { code, spec: options.spec, fns, dispatcher: 0 };
    let end = lifted.code_end();
    let is_valid = |v: &DeployValue| (v.id as usize) < deploy_values.len() && lifted.code.allows(v, end);
    for v in deploy_values.iter().filter(|v| !is_valid(v)) {
        issue(&mut issues, Issue::InvalidDeployValue, format!("{v:?}"));
    }
    if issues.is_empty() { Ok(lifted) } else { Err(issues) }
}

/// Lift deployed bytecode, with nothing else known about it. Also returns what counts as deploy-time values.
pub(crate) fn lift_deployed(code: &[u8], options: &Options) -> Result<(Lifted, Vec<DeployValue>), Issues> {
    let mut deploy_values = push32_operands(code);
    loop {
        match lift_identified(code, &deploy_values, options) {
            Ok(lifted) => return Ok((lifted, deploy_values)),
            // An immutable may hold an internal function. Then only its value tells where the code jumps.
            Err(_) if !deploy_values.is_empty() => deploy_values.clear(),
            Err(issues) => return Err(issues),
        }
    }
}

fn lift_identified(code: &[u8], deploy_values: &[DeployValue], options: &Options) -> Result<Lifted, Issues> {
    let functions = identify_functions(&Code::decode(code, deploy_values), options);
    let lift_with = |is_function: fn(usize, bool) -> bool| {
        let functions = functions.iter().filter(|(_, labels, calls)| is_function(*labels, *calls));
        lift(code, &functions.map(|(f, ..)| f.clone()).collect::<Vec<_>>(), deploy_values, options)
    };
    // The verifier copies the others to their callers. With a single label, that is faster than a call, because code
    // that runs together is then close together. A function that calls nothing that returns is often so small that the
    // call is a large part of its cost. But it can take too many copies.
    lift_with(|labels, calls| labels >= 2 && calls)
        .or_else(|_| lift_with(|labels, _| labels >= 2))
        .or_else(|_| lift_with(|_, _| true))
}

/// In solc's metadata, what comes before a hash of the source. This is CBOR: the key as text, then the length of the
/// byte string. An IPFS hash starts with two bytes that say its kind.
pub(crate) const SOURCE_HASH_KEYS: [&[u8]; 2] = [b"\x64ipfs\x58\x22\x12\x20", b"\x65bzzr1\x58\x20"];

/// Where data begins, as far as the code alone shows it: at the first source hash.
pub(crate) fn first_source_hash(code: &[u8]) -> usize {
    let is_key = |&i: &usize| SOURCE_HASH_KEYS.iter().any(|key| code[i..].starts_with(key));
    (0..code.len()).find(is_key).unwrap_or(code.len())
}

/// The operands of PUSH32, each with an id of its own: that two are equal in one deployment says nothing about others.
/// Not in the metadata, where a source hash would decide what looks like a PUSH32.
pub(crate) fn push32_operands(code: &[u8]) -> Vec<DeployValue> {
    let end = first_source_hash(code);
    let mut operands = Vec::new();
    let mut pc = 0;
    while pc + 32 < end {
        if code[pc] == opcode::PUSH32 {
            operands.push(DeployValue { id: operands.len() as u32, start: pc as u32 + 1, len: 32 });
        }
        pc += 1 + opcode::push_len(code[pc]);
    }
    operands
}

fn check_missing_return_addresses(fns: &mut [LiftedFn], issues: &mut Issues) {
    let diverging = |f: &LiftedFn| -> Vec<(usize, isize)> {
        let edge = |c: &Copy| match c.exit {
            Exit::Jump(Edge::Diverge { callee, base }) => Some((callee, base)),
            _ => None,
        };
        f.copies.iter().filter_map(edge).collect()
    };
    // A call at base 0 hands our own return address slot on to the callee.
    loop {
        let hands_on = |&(callee, base): &(usize, isize)| base == 0 && fns[callee].touches_return_address;
        let touches = |f: &LiftedFn| diverging(f).iter().any(hands_on);
        let more: Vec<usize> = (0..fns.len()).filter(|&f| !fns[f].touches_return_address && touches(&fns[f])).collect();
        if more.is_empty() {
            break;
        }
        for f in more {
            fns[f].touches_return_address = true;
        }
    }
    for f in &*fns {
        for (callee, base) in diverging(f) {
            if base < 0 && fns[callee].touches_return_address {
                issue(issues, Issue::CallUnderflow, format!("callee={:?}", fns[callee].info));
            }
        }
    }
}

fn issue(issues: &mut Issues, kind: Issue, msg: String) {
    issues.entry(kind).or_default().push(msg);
}

/// State of the analysis of one function.
pub(crate) struct Analysis<'a> {
    code: &'a Code,
    funcs: &'a dyn Functions,
    /// `None` for the dispatcher.
    current_function: Option<usize>,
    spec: Spec,
    pub(crate) copies: Vec<Copy>,
    /// What is left of `Options::max_tracked_evm_stack_slots`.
    slots_left: &'a Cell<usize>,
    /// What is left of `Options::max_lifted_instructions`.
    instructions_left: &'a Cell<usize>,
    index: HashMap<(u32, Shape), usize>,
    shapes: HashMap<u32, usize>,
    /// Blocks reported for having too many shapes.
    blew: HashSet<u32>,
    /// Copies to follow.
    pub(crate) work: Vec<usize>,
    /// Calls of functions that are not known to return: the callee, and the copy that ends with the call.
    pub(crate) diverges: Vec<(usize, usize)>,
    returns: bool,
    touches_return_address: bool,
    /// How many values were tracked so far.
    tracked: usize,
    pub(crate) issues: Issues,
}

impl<'a> Analysis<'a> {
    pub(crate) fn new(
        code: &'a Code,
        funcs: &'a dyn Functions,
        current_function: Option<usize>,
        spec: Spec,
        slots_left: &'a Cell<usize>,
        instructions_left: &'a Cell<usize>,
    ) -> Analysis<'a> {
        let mut a = Analysis {
            code,
            funcs,
            current_function,
            spec,
            copies: Vec::new(),
            slots_left,
            instructions_left,
            index: HashMap::new(),
            shapes: HashMap::new(),
            blew: HashSet::new(),
            work: Vec::new(),
            diverges: Vec::new(),
            returns: false,
            touches_return_address: false,
            tracked: 0,
            issues: Issues::new(),
        };
        a.enter_function();
        a
    }

    fn run(&mut self) {
        while let Some(c) = self.work.pop() {
            self.visit(c);
        }
    }

    /// A label that `AND` made of constants is gone if one of them is forgotten later. Then nothing leads to the
    /// copies that were entered with it.
    fn drop_unreachable_copies(&mut self) {
        fn next(exit: &mut Exit) -> impl Iterator<Item = &mut usize> {
            let next = match exit {
                Exit::Jump(Edge::Copy(next) | Edge::Call { cont: next, .. }) => [Some(next), None],
                Exit::Branch { taken, fall } => [Some(taken), Some(fall)],
                Exit::Halt | Exit::Jump(_) => [None, None],
            };
            next.into_iter().flatten()
        }
        let mut reached = vec![false; self.copies.len()];
        let mut work = vec![0];
        while let Some(c) = work.pop() {
            if reached.get(c) == Some(&false) {
                reached[c] = true;
                work.extend(next(&mut self.copies[c].exit).map(|next| *next));
            }
        }
        let mut kept = 0;
        let mut new_index = Vec::new();
        for (c, reached) in reached.into_iter().enumerate() {
            new_index.push(kept);
            if reached {
                self.copies.swap(kept, c);
                kept += 1;
            }
        }
        self.copies.truncate(kept);
        self.copies.iter_mut().flat_map(|c| next(&mut c.exit)).for_each(|c| *c = new_index[*c]);
    }

    fn finish(mut self) -> LiftedFn {
        self.drop_unreachable_copies();
        LiftedFn {
            info: self.info().cloned(),
            touches_return_address: self.touches_return_address,
            copies: self.copies,
        }
    }

    fn info(&self) -> Option<&FunctionInfo> {
        self.current_function.map(|f| self.funcs.info(f))
    }

    fn issue(&mut self, kind: Issue, msg: String) {
        let name = self.info().map_or("<dispatch>", |f| &f.name);
        let msg = format!("{name} {msg}");
        issue(&mut self.issues, kind, msg);
    }

    /// Record an entry to block `pc` with EVM stack `st`; `None` if that exceeds a limit.
    fn enter(&mut self, pc: u32, st: &[AV]) -> Option<usize> {
        let key = (pc, shape_of(st));
        if let Some(&c) = self.index.get(&key) {
            let mut changed = false;
            for (old, new) in self.copies[c].entry.iter_mut().zip(st) {
                if *old != new.untracked() && *old != AV::V {
                    *old = AV::V;
                    changed = true;
                }
            }
            if changed {
                self.work.push(c);
            }
            return Some(c);
        }
        let n = self.shapes.entry(pc).or_default();
        if *n >= MAX_SHAPES_PER_BLOCK {
            if self.blew.insert(pc) {
                self.issue(Issue::TooManyShapes, format!("@{pc}"));
            }
            return None;
        }
        let slots = st.len() + 1;
        if slots > self.slots_left.get() {
            if !self.issues.contains_key(&Issue::TooManyEvmStackSlots) {
                self.issue(Issue::TooManyEvmStackSlots, format!("@{pc}"));
            }
            return None;
        }
        *n += 1;
        self.slots_left.set(self.slots_left.get() - slots);
        let c = self.copies.len();
        let entry = st.iter().map(|v| v.untracked()).collect();
        self.copies.push(Copy { block: pc, entry, insns: 0..0, exit: Exit::Halt, evm_memory_end: 0 });
        self.index.insert(key, c);
        self.work.push(c);
        Some(c)
    }

    /// The instruction that execution falls through to.
    fn next(&mut self, k: usize) -> Option<Insn> {
        let next = self.code.insns.get(k).copied();
        if next.is_none() {
            self.issue(Issue::RunsOffTheEnd, format!("pc={}", self.code.insns[k - 1].pc));
        }
        next
    }

    fn enter_function(&mut self) {
        let mut entry = Vec::new();
        if let Some(f) = self.info() {
            entry.push(AV::Ret);
            entry.resize(1 + f.params as usize, AV::V);
        }
        let start = self.info().map_or(0, |f| f.entry);
        if self.code.idx(start).is_some() {
            self.enter(start, &entry);
        } else if self.current_function.is_some() {
            self.issue(Issue::EntryNotInstruction, format!("entry={start}"));
        }
    }

    fn track(&mut self) -> AV {
        self.tracked += 1;
        AV::Tracked(self.tracked)
    }

    /// Follow copy `c` from its EVM stack at entry to its exit.
    pub(crate) fn visit(&mut self, c: usize) {
        let first = self.code.idx(self.copies[c].block).unwrap();
        let mut st = self.copies[c].entry.clone();
        st.iter_mut().filter(|v| **v == AV::V).for_each(|v| *v = self.track());
        let mut k = first;
        let mut evm_memory_end = 0;
        // A copy that is visited again counts once.
        let instructions_left = self.instructions_left.get() + self.copies[c].insns.len();
        let exit = loop {
            if k - first == instructions_left {
                self.issue(Issue::TooManyInstructions, format!("@{}", self.copies[c].block));
                self.instructions_left.set(0);
                self.work.clear();
                return;
            }
            let ins = &self.code.insns[k];
            let op = ins.op;
            k += 1;
            let Some(inf) = opcode::info(op, self.spec) else { break Exit::Halt };
            let inputs = inf.inputs as usize;
            if st.len() < inputs {
                self.issue(Issue::BelowFrame, format!("pc={} op={op:#x} have={} need={inputs}", ins.pc, st.len()));
                break Exit::Halt;
            }
            self.touches_return_address |= inputs > 0 && inputs == st.len();
            if op == opcode::JUMP || op == opcode::JUMPI {
                let target = st.pop().unwrap();
                if op == opcode::JUMP {
                    break self.jump(ins, target, &st).map_or(Exit::Halt, Exit::Jump);
                }
                let condition = st.pop().unwrap();
                if condition == AV::Ret {
                    self.issue(Issue::ReturnAddressAsData, format!("pc={} JUMPI condition", ins.pc));
                }
                // In solc's code for `try`, a failed call leads to a block that tests for failure again, with a shape
                // that only fits if it failed. So a known condition goes one way, and data that a branch finds to be
                // zero is a known zero there. If a constant is forgotten later, this copy is visited again.
                let (mut st_if_set, mut st_if_zero) = (st.clone(), st);
                match condition {
                    AV::IsZero(n) => set_zero(&mut st_if_set, n),
                    AV::Tracked(n) => set_zero(&mut st_if_zero, n),
                    _ => {}
                }
                let possible = |set: bool| !matches!(condition, AV::Const(c) if (c != [0; 4]) != set);
                let taken = possible(true).then(|| match self.jump(ins, target, &st_if_set) {
                    Some(Edge::Copy(copy)) => Some(copy),
                    _ => None,
                });
                let fall = possible(false).then(|| self.next(k).and_then(|next| self.enter(next.pc, &st_if_zero)));
                break match (taken.or(fall), fall.or(taken)) {
                    (Some(Some(taken)), Some(Some(fall))) => Exit::Branch { taken, fall },
                    _ => Exit::Halt,
                };
            }
            if let (Some(len), Some(offset)) = (inf.instruction.evm_memory_access(), st.last().and_then(small_constant))
            {
                evm_memory_end = evm_memory_end.max(offset + len);
            }
            if !self.step(&mut st, ins, inf) || inf.terminates {
                break Exit::Halt;
            }
            let Some(next) = self.next(k) else { break Exit::Halt };
            if next.op == opcode::JUMPDEST {
                break self.enter(next.pc, &st).map_or(Exit::Halt, |c| Exit::Jump(Edge::Copy(c)));
            }
        };
        match exit {
            // Callees are numbered as in `Lifted::fns`.
            Exit::Jump(Edge::Diverge { callee, .. }) => self.diverges.push((callee - 1, c)),
            Exit::Jump(Edge::Return | Edge::TailCall { .. }) => self.returns = true,
            _ => {}
        }
        self.instructions_left.set(instructions_left - (k - first));
        self.copies[c].insns = first..k;
        self.copies[c].exit = exit;
        self.copies[c].evm_memory_end = evm_memory_end;
    }

    /// False after an issue: the visit ends there. Going on would report an issue for every later instruction, and
    /// again whenever the copy is visited.
    fn step(&mut self, st: &mut Vec<AV>, ins: &Insn, inf: &OpInfo) -> bool {
        let (op, inputs) = (ins.op, inf.inputs as usize);
        let top = st.len();
        match op {
            opcode::PUSH0..=opcode::PUSH32 if ins.deploy_value.is_some() => st.push(AV::V),
            opcode::PUSH0..=opcode::PUSH32 => st.push(self.constant(ins.imm)),
            opcode::DUP1..=opcode::DUP16 => st.push(st[top - inputs]),
            opcode::SWAP1..=opcode::SWAP16 => st.swap(top - 1, top - inputs),
            opcode::POP => {
                st.pop();
            }
            // For conditions, see `visit`.
            opcode::ISZERO if let AV::Const(c) = st[top - 1] => {
                st[top - 1] = AV::Const([(c == [0; 4]) as u64, 0, 0, 0]);
            }
            // solc clears the upper bits of a pointer to an internal function before it jumps there.
            opcode::AND if let (Some(x), Some(y)) = (limbs_of(&st[top - 1]), limbs_of(&st[top - 2])) => {
                st.truncate(top - 2);
                st.push(self.constant(std::array::from_fn(|i| x[i] & y[i])));
            }
            opcode::ISZERO if let AV::Tracked(n) = st[top - 1] => st[top - 1] = AV::IsZero(n),
            _ => {
                if st[top - inputs..].contains(&AV::Ret) {
                    let kind = match inf.terminates {
                        true => Issue::ReturnAddressInTerminator,
                        false => Issue::ReturnAddressAsData,
                    };
                    self.issue(kind, format!("pc={} op={:?}", ins.pc, inf.instruction));
                    return false;
                }
                st.truncate(top - inputs);
                st.extend((0..inf.outputs).map(|_| self.track()));
            }
        }
        true
    }

    fn constant(&self, limbs: Limbs) -> AV {
        match limbs {
            [x, 0, 0, 0] if u32::try_from(x).is_ok_and(|x| self.code.jumpdests.contains(&x)) => AV::Label(x as u32),
            _ => AV::Const(limbs),
        }
    }

    /// Resolve a jump to `target` with `st` left on the EVM stack; `None` after reporting an issue.
    fn jump(&mut self, ins: &Insn, target: AV, st: &[AV]) -> Option<Edge> {
        let pc = ins.pc;
        let funcs = self.funcs;
        let rets = self.info().map_or(0, |f| f.rets as usize);
        match target {
            AV::Label(t) => {
                let callee = if ins.op == opcode::JUMP { funcs.callee(t, st) } else { None };
                if let Some(Callee { function: f, params: p, rets: r }) = callee {
                    let name = &funcs.info(f).name;
                    if r.is_none() && st.len() >= p {
                        let args = st.len() - p;
                        if st[args..].contains(&AV::Ret) {
                            self.issue(Issue::ReturnAddressAsArgument, format!("pc={pc} callee={name}"));
                        }
                        return Some(Edge::Diverge { callee: f + 1, base: args as isize - 1 });
                    }
                    let cont = st.len().checked_sub(p + 1).map(|base| (base, st[base]));
                    // A jump to our own entry with our return address where a call has the callee's is a loop.
                    if !(self.current_function == Some(f) && matches!(cont, Some((_, AV::Ret)))) {
                        let (Some((base, cont)), Some(r)) = (cont, r) else {
                            self.issue(Issue::CallUnderflow, format!("pc={pc} callee={name}"));
                            return None;
                        };
                        if st[base + 1..].contains(&AV::Ret) {
                            self.issue(Issue::ReturnAddressAsArgument, format!("pc={pc} callee={name}"));
                        }
                        let callee = f + 1;
                        return match cont {
                            AV::Ret => {
                                if !self.may_return(base + r) {
                                    let msg = format!("pc={pc} callee={name} base={base} results={r} rets={rets}");
                                    self.issue(Issue::ReturnDepth, msg);
                                }
                                if st[..base].contains(&AV::Ret) {
                                    self.issue(Issue::ReturnAddressAsResult, format!("pc={pc}"));
                                }
                                Some(Edge::TailCall { callee, base })
                            }
                            AV::Label(c) => {
                                let mut after = st[..base].to_vec();
                                after.resize(base + r, AV::V);
                                self.enter(c, &after).map(|cont| Edge::Call { callee, base, cont })
                            }
                            other => {
                                let msg = format!("pc={pc} callee={name} cont={:?}", other.untracked());
                                self.issue(Issue::UnresolvedContinuation, msg);
                                None
                            }
                        };
                    }
                }
                self.enter(t, st).map(Edge::Copy)
            }
            AV::Ret if ins.op == opcode::JUMP => {
                self.check_return(pc, st, rets);
                Some(Edge::Return)
            }
            AV::Const(c) => {
                self.issue(Issue::TargetNotJumpdest, format!("pc={pc} target={c:x?}"));
                None
            }
            _ => {
                self.issue(Issue::UnresolvedJump, format!("pc={pc} target={:?}", target.untracked()));
                None
            }
        }
    }

    fn may_return(&self, results: usize) -> bool {
        self.current_function.is_some_and(|f| self.funcs.may_return(f, results))
    }

    /// At a return the frame must hold exactly the results.
    fn check_return(&mut self, pc: u32, st: &[AV], rets: usize) {
        if !self.may_return(st.len()) {
            self.issue(Issue::ReturnDepth, format!("pc={pc} depth={} rets={rets}", st.len()));
        }
        if st.contains(&AV::Ret) {
            self.issue(Issue::ReturnAddressAsResult, format!("pc={pc}"));
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::Issue::*;
    use super::*;
    use crate::test_utils::{asm, function, unhex};

    /// `fns`: name, parameters, results.
    fn lift_asm(src: &str, fns: &[(&str, u16, u16)]) -> Result<Lifted, Issues> {
        let (code, labels) = asm(src);
        let fns: Vec<_> = fns.iter().map(|&(n, p, r)| function(&labels, n, p, r)).collect();
        lift(&code, &fns, &[], &Options::default())
    }

    pub fn lifted(src: &str, fns: &[(&str, u16, u16)]) -> Lifted {
        lift_asm(src, fns).unwrap_or_else(|issues| panic!("{issues:?}"))
    }

    fn kinds(r: Result<Lifted, Issues>) -> Vec<Issue> {
        r.err().unwrap_or_default().into_keys().collect()
    }

    fn issues(src: &str, fns: &[(&str, u16, u16)]) -> Vec<Issue> {
        kinds(lift_asm(src, fns))
    }

    /// Otherwise a long block that is visited often would fill the memory with issues.
    #[test]
    fn an_instruction_with_an_issue_ends_the_visit() {
        for (block, kind) in [("POP ", Issue::BelowFrame), ("DUP1 ISZERO POP ", Issue::ReturnAddressAsData)] {
            let (code, labels) = asm(&format!("@r @f JUMP r: STOP f: {} JUMP", block.repeat(1000)));
            let f = FunctionInfo { name: "f".into(), entry: labels["f"], params: 0, rets: 0 };
            let issues = lift(&code, &[f], &[], &Options::default()).err().unwrap();
            assert_eq!(issues[&kind].len(), 1);
        }
    }

    const CALL_INC: &str = "@back 0x05 @inc JUMP back: STOP inc: 0x01 ADD SWAP1 JUMP";

    #[test]
    fn calls_and_returns() {
        let l = lifted(CALL_INC, &[("inc", 1, 1)]);
        let Exit::Jump(Edge::Call { callee: 1, base: 0, cont }) = l.fns[0].copies[0].exit else { panic!() };
        assert_eq!(l.fns[0].copies[cont].entry.len(), 1);
        assert_eq!(l.fns[1].copies[0].exit, Exit::Jump(Edge::Return));
    }

    /// Lifting reports exactly these issues, and does not panic.
    #[track_caller]
    fn refused(src: &str, fns: &[(&str, u16, u16)], expected: &[Issue]) {
        let (code, labels) = asm(src);
        let fns: Vec<_> = fns.iter().map(|&(n, p, r)| function(&labels, n, p, r)).collect();
        refused_code(&code, &fns, &[], expected);
    }

    #[track_caller]
    fn refused_code(code: &[u8], fns: &[FunctionInfo], deploy_values: &[DeployValue], expected: &[Issue]) {
        let Err(issues) = lift(code, fns, deploy_values, &Options::default()) else { panic!("accepted") };
        assert_eq!(issues.into_keys().collect::<Vec<_>>(), expected);
    }

    #[test]
    fn refuses_bad_jumps() {
        refused("0x00 CALLDATALOAD JUMP", &[], &[UnresolvedJump]);
        // Not a JUMPDEST, a JUMPDEST byte in push data, beyond the code, and a target that agrees in the low bits only.
        refused("0x00 JUMP", &[], &[TargetNotJumpdest]);
        refused("0x5b 0x01 JUMP", &[], &[TargetNotJumpdest]);
        refused("0xffff JUMP", &[], &[TargetNotJumpdest]);
        let (code, labels) = asm("0x100000000000000000000000000000013 JUMP a: STOP");
        assert_eq!(labels["a"], 0x13);
        refused_code(&code, &[], &[], &[TargetNotJumpdest]);
        let (code, labels) = asm("0x100000007 JUMP a: STOP");
        assert_eq!(labels["a"], 7);
        refused_code(&code, &[], &[], &[TargetNotJumpdest]);
        refused("0x01 0x00 JUMPI STOP", &[], &[TargetNotJumpdest]);
        refused("a: 0x01 @a JUMP", &[], &[TooManyShapes]);
        for off_the_end in ["0x01", "a: 0x00 CALLDATALOAD @a JUMPI", "JUMPDEST"] {
            refused(off_the_end, &[], &[RunsOffTheEnd]);
        }
    }

    #[test]
    fn refuses_calls_that_do_not_fit() {
        refused("POP STOP", &[], &[BelowFrame]);
        refused("0x01 @r @f JUMP r: STOP f: DUP2 0x00 0x00 REVERT", &[("f", 0, 0)], &[BelowFrame]);
        refused(CALL_INC, &[("inc", 1, 2)], &[ReturnDepth]);
        refused(CALL_INC, &[("inc", 1, 0)], &[ReturnDepth]);
        // With two parameters `inc` would jump to one of them; with none, its argument is its return address.
        refused(CALL_INC, &[("inc", 2, 1)], &[UnresolvedJump]);
        refused("@back 0x05 @f JUMP back: STOP f: JUMP", &[("f", 0, 0)], &[UnresolvedContinuation]);
        refused("@f JUMP f: POP JUMP", &[("f", 1, 0)], &[CallUnderflow]);
        refused("0x01 0x02 @f JUMP f: POP JUMP", &[("f", 1, 0)], &[UnresolvedContinuation]);
    }

    const CALL_F: &str = "@back @f JUMP back: STOP f:";

    #[test]
    fn refuses_misuse_of_the_return_address() {
        // As an operand, a branch condition, an operand of the last instruction, a result and an argument.
        refused(&format!("{CALL_F} DUP1 0x01 ADD POP JUMP"), &[("f", 0, 0)], &[ReturnAddressAsData]);
        refused(&format!("{CALL_F} DUP1 @f JUMPI JUMP"), &[("f", 0, 0)], &[ReturnAddressAsData]);
        refused(&format!("{CALL_F} 0x00 RETURN"), &[("f", 0, 0)], &[ReturnAddressInTerminator]);
        refused(&format!("{CALL_F} DUP1 JUMP"), &[("f", 0, 1)], &[ReturnAddressAsResult]);
        let g = "@c DUP2 @g JUMP c: JUMP g: POP JUMP";
        refused(&format!("{CALL_F} {g}"), &[("f", 0, 0), ("g", 1, 0)], &[ReturnAddressAsArgument]);
        // Only an unconditional jump returns.
        refused(&format!("{CALL_F} 0x01 SWAP1 JUMPI STOP"), &[("f", 0, 0)], &[UnresolvedJump]);
        let tail = "@g JUMP g: 0x01 SWAP1 JUMP";
        assert_eq!(issues(&format!("{CALL_F} {tail}"), &[("f", 0, 1), ("g", 0, 1)]), []);
        // g returns fewer results than f must, unless f has one below them.
        refused(&format!("{CALL_F} {tail}"), &[("f", 0, 2), ("g", 0, 1)], &[ReturnDepth]);
        let one_below = format!("{CALL_F} 0x07 SWAP1 {tail}");
        assert_eq!(issues(&one_below, &[("f", 0, 2), ("g", 0, 1)]), []);
        refused(&one_below, &[("f", 0, 1), ("g", 0, 1)], &[ReturnDepth]);
        refused(&format!("{CALL_F} DUP1 {tail}"), &[("f", 0, 2), ("g", 0, 1)], &[ReturnAddressAsResult]);
        // g never returns, and stores its argument.
        let store = "0x00 MSTORE 0x00 0x00 REVERT";
        let g = format!("DUP1 @g JUMP g: {store}");
        refused(&format!("{CALL_F} {g}"), &[("f", 0, 0), ("g", 1, 0)], &[ReturnAddressAsArgument]);
        // j is entered with data in its top slot first, and with the return address second.
        let f = format!("f: 0x00 CALLDATALOAD @x JUMPI DUP1 @j JUMP x: DUP2 @j JUMP j: {store}");
        refused(&format!("@back 0x09 @f JUMP back: STOP {f}"), &[("f", 1, 0)], &[ReturnAddressAsData]);
    }

    #[test]
    fn refuses_wrong_descriptions() {
        let (code, _) = asm("0x5b POP STOP");
        let at = |entry| [FunctionInfo { name: "f".into(), entry, params: 0, rets: 0 }];
        for nowhere in [1, 4, 1000, u32::MAX] {
            refused_code(&code, &at(nowhere), &[], &[EntryNotInstruction]);
        }
        refused_code(&[], &at(0), &[], &[EntryNotInstruction]);
        assert!(lift(&[], &[], &[], &Options::default()).is_ok());
        // An instruction that nothing jumps to is harmless.
        assert!(lift(&code, &at(3), &[], &Options::default()).is_ok());
        // Half of an operand, an opcode, beyond the code, nothing at all.
        let (code, _) = asm("0x1122 POP STOP");
        for (start, len) in [(1, 1), (0, 1), (100, 32), (u32::MAX, 1), (4, 0)] {
            refused_code(&code, &[], &[DeployValue { id: 0, start, len }], &[InvalidDeployValue]);
        }
    }

    /// Every deploy-time value is checked, not one per position: `bind` ignores the bytes of all of them.
    #[test]
    fn refuses_deploy_values_with_a_high_id() {
        let (code, _) = asm("0x1 0x2 STOP");
        let values = |id| [DeployValue { id: 0, start: 1, len: 1 }, DeployValue { id, start: 3, len: 1 }];
        assert!(lift(&code, &[], &values(1), &Options::default()).is_ok());
        for id in [2, u32::MAX] {
            refused_code(&code, &[], &values(id), &[InvalidDeployValue]);
        }
    }

    #[test]
    fn refuses_overlapping_deploy_values() {
        let (code, _) = asm("0x05 PUSH0 MSTORE 0x20 PUSH0 RETURN");
        let value = |id, len| DeployValue { id, start: 1, len };
        let refused = |values: &[DeployValue]| refused_code(&code, &[], values, &[InvalidDeployValue]);
        for wrong in [(1, 7), (1, 70), (1, 1), (0, 7)].map(|(id, len)| [value(id, len), value(0, 1)]) {
            refused(&wrong);
            refused(&[wrong[1], wrong[0]]);
        }
    }

    /// `sol/Factory.sol` compiled by solc 0.8.35 with 200 runs. The bytecode of `Second`, with a library's address, is
    /// data there, after the metadata of `First`, whose hash happens to end in 0x7f. Read as a PUSH32, that swallows
    /// the PUSH20 before the address.
    #[test]
    fn deploy_time_values_in_data_need_no_push() {
        let code = unhex(include_str!("../tests/sol/Factory.hex").trim());
        assert_eq!((code[366], code[398]), (0x7f, 0x73));
        let library = DeployValue { id: 0, start: 399, len: 20 };
        let l = lift(&code, &[], &[library], &Options::default()).unwrap_or_else(|issues| panic!("{issues:?}"));
        assert!(l.code_end() <= 366);
        assert!(l.code.insns.iter().all(|i| i.deploy_value.is_none()));
    }

    #[test]
    fn only_data_after_the_code_may_hold_any_deploy_time_value() {
        let refused = |src: &str, start, len| {
            kinds(lift(&asm(src).0, &[], &[DeployValue { id: 0, start, len }], &Options::default()))
        };
        // The value is at 2 to 4, in the operand of a PUSH4 that never runs.
        assert_eq!(refused("STOP 0x11223344", 2, 3), []);
        assert_eq!(refused("STOP 0x11223344", 2, 4), []);
        // Beyond the code, or longer than a word.
        assert_eq!(refused("STOP 0x11223344", 2, 5), [InvalidDeployValue]);
        assert_eq!(refused(&format!("STOP {}", "STOP ".repeat(40)), 2, 33), [InvalidDeployValue]);
        // Between code that runs: a 0x63 among these bytes would swallow the JUMPDEST.
        let gap = "@after JUMP 0x11223344 after: STOP";
        assert_eq!(refused(gap, 6, 3), [InvalidDeployValue]);
        assert_eq!(refused(gap, 5, 4), []);
    }

    /// f returns through block b. Once g is known to return, 64 other ways into b come first and use up its shapes.
    #[test]
    fn refuses_too_many_shapes_that_appear_late() {
        let ways: String = (0..64).map(|i| format!("0x00 CALLDATALOAD @w{i} JUMPI ")).collect();
        let blocks: String = (0..64).map(|i| format!("w{i}: @l{i} @b JUMP ")).collect();
        let labels: String = (0..64).map(|i| format!("l{i}: ")).collect();
        let src = format!(
            "@m @f JUMP m: STOP
             f: 0x00 CALLDATALOAD @direct JUMPI @c @g JUMP c: {ways} 0x00 0x00 REVERT
             direct: @out @b JUMP out: JUMP
             b: JUMP {blocks} {labels} 0x00 0x00 REVERT
             g: JUMP"
        );
        refused(&src, &[("f", 0, 0), ("g", 0, 0)], &[TooManyShapes]);
    }

    #[test]
    fn a_chain_of_calls_next_to_long_functions() {
        // Of f0 to f2000, each returns if the next one does. None of the 100 g returns, and each has 60 copies of a
        // long block. Analysing them again for every link of the chain would take minutes.
        let chain: String = (0..2000).map(|i| format!("f{i}: @f{} JUMP ", i + 1)).collect();
        let g: String = (0..100).map(|i| format!("g{i}: @ways JUMP ")).collect();
        let ways: String = (0..60).map(|i| format!("0x00 CALLDATALOAD @w{i} JUMPI ")).collect();
        let shapes: String = (0..60).map(|i| format!("w{i}: @w{i} @long JUMP ")).collect();
        let long = "CALLER POP ".repeat(1000);
        let src =
            format!("@back @f0 JUMP back: STOP {chain} f2000: JUMP {g} ways: {ways} STOP {shapes} long: {long} STOP");
        let (code, labels) = asm(&src);
        let f = (0..=2000).map(|i| format!("f{i}"));
        let functions: Vec<_> =
            f.chain((0..100).map(|i| format!("g{i}"))).map(|name| function(&labels, &name, 0, 0)).collect();
        let options = Options { max_lifted_instructions: usize::MAX, ..Options::default() };
        let l = lift(&code, &functions, &[], &options).unwrap();
        assert!(matches!(l.fns[0].copies[0].exit, Exit::Jump(Edge::Call { callee: 1, .. })));
        assert_eq!(l.fns[2002..].iter().flat_map(|g| &g.copies).filter(|c| c.insns.len() > 2000).count(), 100 * 60);
    }

    #[test]
    fn refuses_contracts_that_need_too_many_slots() {
        // Every round pushes 400 more values: without the limit this takes gigabytes.
        let grows = format!("loop: {} @loop JUMP", "PUSH0 JUMPDEST ".repeat(400));
        assert_eq!(issues(&grows, &[]), [TooManyEvmStackSlots]);
        let with = |src: &str, names: &[&str], max_tracked_evm_stack_slots| {
            let (code, labels) = asm(src);
            let entry = |n: &&str| FunctionInfo { name: n.to_string(), entry: labels[*n], params: 0, rets: 0 };
            let functions: Vec<_> = names.iter().map(entry).collect();
            lift(&code, &functions, &[], &Options { max_tracked_evm_stack_slots, ..Options::default() })
        };
        // Three copies, entered at EVM stack depths 0, 1 and 2.
        let src = "PUSH0 a: PUSH0 b: STOP";
        assert!(with(src, &[], 3 + 3).is_ok());
        assert_eq!(kinds(with(src, &[], 3 + 2)), [TooManyEvmStackSlots]);
        // Each function has its own copy of the block they share. The dispatcher has one, each function two at depth 1.
        let src = "STOP f: @both JUMP g: @both JUMP both: JUMP";
        assert!(with(src, &["f", "g"], 1 + 4 + 4).is_ok());
        assert_eq!(kinds(with(src, &["f", "g"], 1 + 4 + 3)), [TooManyEvmStackSlots]);
    }

    #[test]
    fn refuses_contracts_with_too_many_instructions() {
        // Less than 4 KB, but the long block is copied for each of 60 EVM stack shapes.
        let ways: String = (0..60).map(|i| format!("0x00 CALLDATALOAD @w{i} JUMPI ")).collect();
        let shapes: String = (0..60).map(|i| format!("w{i}: @w{i} @long JUMP ")).collect();
        let long = "DUP1 POP ".repeat(1000);
        assert_eq!(issues(&format!("{ways} STOP {shapes} long: {long} STOP"), &[]), [TooManyInstructions]);
        // The dispatcher has 3 + 2 instructions, f has 4 + 2, and g has 2. The first copy of f is visited again once g
        // is known to return, but counts once.
        let (code, labels) = asm("@back @f JUMP back: STOP f: @c @g JUMP c: JUMP g: JUMP");
        let functions = ["f", "g"].map(|name| function(&labels, name, 0, 0));
        let with = |max_lifted_instructions| {
            lift(&code, &functions, &[], &Options { max_lifted_instructions, ..Options::default() })
        };
        let all: usize = with(1000).unwrap().fns.iter().flat_map(|f| &f.copies).map(|c| c.insns.len()).sum();
        assert_eq!(all, 3 + 2 + 4 + 2 + 2);
        assert!(with(all).is_ok());
        for fewer in 0..all {
            assert_eq!(kinds(with(fewer)), [TooManyInstructions]);
        }
    }

    #[test]
    fn a_call_that_never_returns_may_lack_a_return_address() {
        assert_eq!(issues("0x07 @f JUMP f: POP 0x00 0x00 REVERT", &[("f", 1, 0)]), []);
        // This one pops its return address, so it needs one.
        let pops = "f: POP POP 0x00 0x00 REVERT";
        assert_eq!(issues(&format!("0x07 @f JUMP {pops}"), &[("f", 1, 0)]), [CallUnderflow]);
        assert_eq!(issues(&format!("0x00 0x07 @f JUMP {pops}"), &[("f", 1, 0)]), []);
        // Through functions that hand their own on.
        let via = "0x07 @h JUMP h: @g JUMP g: @f JUMP";
        assert_eq!(issues(&format!("{via} {pops}"), &[("f", 1, 0), ("g", 1, 0), ("h", 1, 0)]), [CallUnderflow]);
        // Here g hands on a slot that it pushed itself.
        let via = "0x07 @g JUMP g: 0x07 @f JUMP";
        assert_eq!(issues(&format!("{via} {pops}"), &[("f", 1, 0), ("g", 1, 0)]), []);
    }

    #[test]
    fn a_label_may_be_masked() {
        for masked in ["@f 0xffffffff AND", "0xff @f AND", "0xff 0x01 POP @f AND"] {
            let l = lifted(&format!("@back {masked} JUMP back: STOP f: JUMP"), &[("f", 0, 0)]);
            assert!(matches!(l.fns[0].copies[0].exit, Exit::Jump(Edge::Call { callee: 1, .. })));
        }
        refused("0x01 @f AND JUMP f: STOP", &[], &[TargetNotJumpdest]);
    }

    /// `next` gets a copy for the label, which nothing leads to once `j` is entered with the other mask.
    #[test]
    fn copies_that_nothing_leads_to_are_dropped() {
        let l = lifted("0x00 CALLDATALOAD @b JUMPI 0xff @j JUMP b: 0xfe @j JUMP j: @f AND next: POP STOP f: STOP", &[]);
        let pops = |c: &&Copy| l.code.insns[c.insns.start + 1].op == opcode::POP;
        let next: Vec<_> = l.fns[0].copies.iter().filter(pops).collect();
        assert!(matches!(next[..], [c] if c.entry == [AV::V]));
    }

    /// While g is not known to return, `j` only gets a mask that keeps labels, and enters `b` with 65 of them. Later
    /// the mask is unknown, and `b` has one shape. So a limit is only exceeded at first, when f seems not to return.
    #[test]
    fn a_limit_that_holds_only_at_the_end() {
        let ways: String = (0..65).map(|i| format!("DUP1 @x{i} AND 0x00 CALLDATALOAD @b JUMPI POP ")).collect();
        let labels: String = (0..65).map(|i| format!("x{i}: STOP ")).collect();
        let src = format!(
            "@back @f JUMP back: STOP
            f: 0x00 CALLDATALOAD @t JUMPI @c @g JUMP c: 0x00 @j JUMP t: 0xffff @j JUMP
            j: {ways} 0x00 @b JUMP b: POP POP JUMP
            g: JUMP {labels}"
        );
        assert_eq!(issues(&src, &[("f", 0, 0), ("g", 0, 0)]), [TooManyShapes]);
    }

    /// `catch` is entered with 0 or with 1 on top, and holds a result only below the 1.
    #[test]
    fn known_conditions_go_one_way() {
        let test = |result: &str| {
            let success = "POP 0x07 0x01";
            format!("0x00 CALLDATALOAD {result} @catch JUMPI {success} catch: @ok JUMPI 0x00 0x00 REVERT ok: POP STOP")
        };
        assert_eq!(issues(&test("DUP1 ISZERO"), &[]), []);
        assert_eq!(issues(&test("DUP1 ISZERO").replace("@ok", "ISZERO ISZERO @ok"), &[]), []);
        assert_eq!(issues(&test("DUP1 ISZERO").replace("DUP1 ISZERO @catch", "@catch DUP2 ISZERO SWAP1"), &[]), []);
        assert_eq!(issues(&test("DUP1 0x01 EQ"), &[]), [BelowFrame]);
        let not_set = "0x00 CALLDATALOAD DUP1 @set JUMPI @never JUMPI STOP never: POP set: STOP";
        assert_eq!(issues(not_set, &[]), []);
        assert_eq!(issues("0x00 0x01 JUMPI STOP", &[]), []);
        // The loop forgets that the condition is zero in the first round, and then leaves.
        let l = lifted("0x00 loop: DUP1 @out JUMPI POP CALLVALUE @loop JUMP out: STOP", &[]);
        assert!(l.fns[0].copies.iter().any(|c| matches!(c.exit, Exit::Branch { taken, fall } if taken != fall)));
    }

    #[test]
    fn blocks_are_copied_per_shape() {
        // `shared` is entered with one and with two values, and jumps to a different label each time.
        let l = lifted(
            "0x00 CALLDATALOAD @two JUMPI @a 0x01 @shared JUMP \
             two: 0x02 @b 0x01 @shared JUMP shared: POP JUMP a: STOP b: STOP",
            &[],
        );
        let mut blocks: Vec<u32> = l.fns[0].copies.iter().map(|c| c.block).collect();
        let n = blocks.len();
        blocks.sort();
        blocks.dedup();
        assert_eq!(n, blocks.len() + 1);
    }

    #[test]
    fn finds_every_function_that_returns() {
        // f returns only after g does, and g comes later: that takes a second round.
        let l = lifted(&format!("{CALL_F} @c @g JUMP c: JUMP g: JUMP"), &[("f", 0, 0), ("g", 0, 0)]);
        assert!(matches!(l.fns[0].copies[0].exit, Exit::Jump(Edge::Call { callee: 1, .. })));
        // The only way back from f is a tail call.
        let l = lifted("@back @f JUMP back: STOP g: JUMP f: @g JUMP", &[("f", 0, 0), ("g", 0, 0)]);
        assert!(matches!(l.fns[0].copies[0].exit, Exit::Jump(Edge::Call { callee: 2, .. })));
        assert_eq!(l.fns[2].copies[0].exit, Exit::Jump(Edge::TailCall { callee: 1, base: 0 }));
    }

    #[test]
    fn some_jumps_to_an_entry_are_not_calls() {
        let l = lifted(&format!("{CALL_F} 0x00 CALLDATALOAD @g JUMPI JUMP g: JUMP"), &[("f", 0, 0), ("g", 0, 0)]);
        assert!(matches!(l.fns[1].copies[0].exit, Exit::Branch { .. }));
        let l = lifted("@back 0x05 @f JUMP back: STOP f: DUP1 @x JUMPI @f JUMP x: POP JUMP", &[("f", 1, 0)]);
        assert!(l.fns[1].copies.iter().any(|c| c.exit == Exit::Jump(Edge::Copy(0))));
    }

    #[test]
    fn constants_that_differ_are_forgotten() {
        let src = "0x00 CALLDATALOAD @a JUMPI 0x01 @j JUMP a: 0x02 @j JUMP j: k: POP STOP";
        let (_, labels) = asm(src);
        for block in ["j", "k"] {
            let l = lifted(src, &[]);
            let copies: Vec<_> = l.fns[0].copies.iter().filter(|c| c.block == labels[block]).collect();
            assert_eq!(copies.len(), 1);
            assert_eq!(copies[0].entry, [AV::V]);
        }
    }

    #[test]
    fn unknown_instructions_halt() {
        let clz = asm("0x01 CLZ POP STOP").0;
        for (code, spec, runs) in [
            (&[0x0c, 0x50, 0x00][..], Spec::Osaka, 1),
            (&clz, Spec::Osaka, 4),
            (&clz, Spec::Prague, 2),
            (&clz, Spec::Cancun, 2),
        ] {
            let l = lift(code, &[], &[], &Options { spec, ..Options::default() }).unwrap_or_else(|e| panic!("{e:?}"));
            assert_eq!((l.fns[0].copies[0].insns.clone(), l.fns[0].copies[0].exit), (0..runs, Exit::Halt));
        }
    }

    /// f calls nothing. g calls it, h jumps to it, and both are called from two places. The function `once` is not.
    #[test]
    fn functions_that_call_nothing_are_copied() {
        let functions = |calls_of_f: usize| {
            let calls: String = (0..calls_of_f).map(|i| format!("@r{i} @f JUMP r{i}: ")).collect();
            let once = "@c @once JUMP c:";
            let twice = "@a @g JUMP a: @b @g JUMP b: @d @h JUMP d: @e @h JUMP e:";
            let code_of_functions = "once: @t @f JUMP t: JUMP g: @s @f JUMP s: JUMP h: @f JUMP f: JUMP";
            let (code, labels) = asm(&format!("{twice} {once} {calls} STOP {code_of_functions}"));
            let (lifted, _) = lift_deployed(&code, &Options::default()).unwrap();
            let names = lifted.fns.iter().filter_map(|f| f.info.as_ref()).map(|info| {
                labels.iter().find(|(_, pc)| **pc == info.entry).unwrap().0.clone()
            });
            names.collect::<Vec<_>>()
        };
        // There is one more copy of f in that of once.
        assert_eq!(functions(MAX_SHAPES_PER_BLOCK - 1), ["g", "h"]);
        assert_eq!(functions(MAX_SHAPES_PER_BLOCK), ["g", "h", "f"]);
    }

    #[test]
    fn deploy_time_values_are_unknown_data() {
        let (code, labels) = asm("0x0000000000000000000000000000000000000005 JUMP");
        assert!(labels.is_empty());
        let value = |start, len| [DeployValue { id: 0, start, len }];
        let kinds = |v: &[DeployValue]| kinds(lift(&code, &[], v, &Options::default()));
        assert_eq!(kinds(&[]), [TargetNotJumpdest]);
        assert_eq!(kinds(&value(1, 20)), [UnresolvedJump]);
    }
}
