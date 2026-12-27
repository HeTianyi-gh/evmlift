//! Verifier and lifter: abstract interpretation of the EVM stack per function, with one copy of a block per EVM stack
//! shape. A shape is the EVM stack depth plus the positions of jump labels and of the function's return address. A
//! function's frame is its part of the EVM stack, from its return address up.
//!
//! A contract is accepted only if every jump resolves statically, every function respects the arity solc reports, and
//! shapes stay bounded; anything else is an issue and the contract must not be compiled.

use crate::Options;
use crate::opcode::{self, OpInfo, Spec};
use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::ops::Range;

pub const MAX_SHAPES_PER_BLOCK: usize = 64;

/// One function as reported by solc's `functionDebugData` (only entries with an `entryPoint`).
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
}

/// The value, if it is known and fits in an `i32`, like an offset in a machine instruction.
fn small_constant(v: &AV) -> Option<u64> {
    let limbs = match *v {
        AV::Const(limbs) => limbs,
        AV::Label(pc) => [pc as u64, 0, 0, 0],
        AV::Ret | AV::V => return None,
    };
    small(limbs)
}

/// The value, if it leaves room to add another one and still fits in an `i32`.
pub fn small(limbs: Limbs) -> Option<u64> {
    matches!(limbs, [..=0x3fff_ffff, 0, 0, 0]).then_some(limbs[0])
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
    /// Nothing but the arguments is left in our frame, and the callee's results are ours.
    TailCall { callee: usize },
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
    /// JUMPI, to copies of this function.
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

struct Funcs {
    info: Vec<FunctionInfo>,
    by_entry: HashMap<u32, usize>,
    returns: Vec<Cell<bool>>,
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

    // Least fixpoint of "can return", so that functions that only ever call each other do not. A function with issues
    // counts as not returning. If it still has them at the end, the contract is refused.
    //
    // What is found stays true when more functions are known to return. So an analysis goes on where a call of such a
    // function ended it, because starting again each time could take minutes for hostile code.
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
    drop(analyses);

    // The dispatcher goes first, so function `f` of `funcs` is `f + 1` in edges.
    let (mut fns, mut issues) = (Vec::new(), Issues::new());
    slots_left.set(options.max_tracked_evm_stack_slots);
    instructions_left.set(options.max_lifted_instructions);
    for current_function in std::iter::once(None).chain((0..funcs.info.len()).map(Some)) {
        let mut a = Analysis::new(&code, &funcs, current_function, options.spec, &slots_left, &instructions_left);
        a.run();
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
struct Analysis<'a> {
    code: &'a Code,
    funcs: &'a Funcs,
    /// `None` for the dispatcher.
    current_function: Option<usize>,
    spec: Spec,
    copies: Vec<Copy>,
    /// What is left of `Options::max_tracked_evm_stack_slots`.
    slots_left: &'a Cell<usize>,
    /// What is left of `Options::max_lifted_instructions`.
    instructions_left: &'a Cell<usize>,
    index: HashMap<(u32, Shape), usize>,
    shapes: HashMap<u32, usize>,
    /// Blocks reported for having too many shapes.
    blew: HashSet<u32>,
    work: Vec<usize>,
    /// Calls of functions that are not known to return: the callee, and the copy that ends with the call.
    diverges: Vec<(usize, usize)>,
    returns: bool,
    touches_return_address: bool,
    issues: Issues,
}

impl<'a> Analysis<'a> {
    fn new(
        code: &'a Code,
        funcs: &'a Funcs,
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

    fn finish(self) -> LiftedFn {
        LiftedFn {
            info: self.info().cloned(),
            touches_return_address: self.touches_return_address,
            copies: self.copies,
        }
    }

    fn info(&self) -> Option<&FunctionInfo> {
        self.current_function.map(|f| &self.funcs.info[f])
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
                if *old != *new && *old != AV::V {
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
        self.copies.push(Copy { block: pc, entry: st.to_vec(), insns: 0..0, exit: Exit::Halt, evm_memory_end: 0 });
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

    fn need(&mut self, st: &mut Vec<AV>, n: usize, ins: &Insn) {
        if st.len() < n {
            self.issue(Issue::BelowFrame, format!("pc={} op={:#x} have={} need={n}", ins.pc, ins.op, st.len()));
            st.splice(0..0, std::iter::repeat_n(AV::V, n - st.len()));
        }
        self.touches_return_address |= n > 0 && n == st.len();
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

    /// Follow copy `c` from its EVM stack at entry to its exit.
    fn visit(&mut self, c: usize) {
        let first = self.code.idx(self.copies[c].block).unwrap();
        let mut st = self.copies[c].entry.clone();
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
            if op == opcode::JUMP || op == opcode::JUMPI {
                self.need(&mut st, if op == opcode::JUMP { 1 } else { 2 }, ins);
                let target = st.pop().unwrap();
                if op == opcode::JUMPI && st.pop() == Some(AV::Ret) {
                    self.issue(Issue::ReturnAddressAsData, format!("pc={} JUMPI condition", ins.pc));
                }
                let taken = self.jump(ins, target, &st);
                if op == opcode::JUMP {
                    break taken.map_or(Exit::Halt, Exit::Jump);
                }
                let fall = self.next(k).and_then(|next| self.enter(next.pc, &st));
                break match (taken, fall) {
                    (Some(Edge::Copy(taken)), Some(fall)) => Exit::Branch { taken, fall },
                    _ => Exit::Halt,
                };
            }
            let Some(inf) = opcode::info(op, self.spec) else { break Exit::Halt };
            if let (Some(len), Some(offset)) = (inf.instruction.evm_memory_access(), st.last().and_then(small_constant))
            {
                evm_memory_end = evm_memory_end.max(offset + len);
            }
            self.step(&mut st, ins, inf);
            if inf.terminates {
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

    fn step(&mut self, st: &mut Vec<AV>, ins: &Insn, inf: &OpInfo) {
        let (op, inputs) = (ins.op, inf.inputs as usize);
        self.need(st, inputs, ins);
        let top = st.len();
        match op {
            opcode::PUSH0..=opcode::PUSH32 => st.push(match ins.imm {
                _ if ins.deploy_value.is_some() => AV::V,
                [x, 0, 0, 0] if u32::try_from(x).is_ok_and(|x| self.code.jumpdests.contains(&x)) => AV::Label(x as u32),
                imm => AV::Const(imm),
            }),
            opcode::DUP1..=opcode::DUP16 => st.push(st[top - inputs]),
            opcode::SWAP1..=opcode::SWAP16 => st.swap(top - 1, top - inputs),
            opcode::POP => {
                st.pop();
            }
            _ => {
                if !inf.terminates {
                    for _ in st[top - inputs..].iter().filter(|v| **v == AV::Ret) {
                        self.issue(Issue::ReturnAddressAsData, format!("pc={} op={:?}", ins.pc, inf.instruction));
                    }
                } else if st[top - inputs..].contains(&AV::Ret) {
                    self.issue(Issue::ReturnAddressInTerminator, format!("pc={} op={:?}", ins.pc, inf.instruction));
                }
                st.truncate(top - inputs);
                st.resize(top - inputs + inf.outputs as usize, AV::V);
            }
        }
    }

    /// Resolve a jump to `target` with `st` left on the EVM stack; `None` after reporting an issue.
    fn jump(&mut self, ins: &Insn, target: AV, st: &[AV]) -> Option<Edge> {
        let pc = ins.pc;
        let funcs = self.funcs;
        let rets = self.info().map_or(0, |f| f.rets as usize);
        match target {
            AV::Label(t) => {
                let callee = funcs.by_entry.get(&t).copied().filter(|_| ins.op == opcode::JUMP);
                if let Some(f) = callee {
                    let FunctionInfo { name, params, rets: r, .. } = &funcs.info[f];
                    let (p, r) = (*params as usize, *r as usize);
                    if !funcs.returns[f].get() && st.len() >= p {
                        let args = st.len() - p;
                        if st[args..].contains(&AV::Ret) {
                            self.issue(Issue::ReturnAddressAsArgument, format!("pc={pc} callee={name}"));
                        }
                        return Some(Edge::Diverge { callee: f + 1, base: args as isize - 1 });
                    }
                    let cont = st.len().checked_sub(p + 1).map(|base| (base, st[base]));
                    // A jump to our own entry with our return address where a call has the callee's is a loop.
                    if !(callee == self.current_function && matches!(cont, Some((_, AV::Ret)))) {
                        let Some((base, cont)) = cont else {
                            self.issue(Issue::CallUnderflow, format!("pc={pc} callee={name}"));
                            return None;
                        };
                        if st[base + 1..].contains(&AV::Ret) {
                            self.issue(Issue::ReturnAddressAsArgument, format!("pc={pc} callee={name}"));
                        }
                        let callee = f + 1;
                        return match cont {
                            AV::Ret => {
                                if base != 0 || r != rets {
                                    let msg = format!("pc={pc} callee={name} base={base} results={r} rets={rets}");
                                    self.issue(Issue::ReturnDepth, msg);
                                }
                                Some(Edge::TailCall { callee })
                            }
                            AV::Label(c) => {
                                let mut after = st[..base].to_vec();
                                after.resize(base + r, AV::V);
                                self.enter(c, &after).map(|cont| Edge::Call { callee, base, cont })
                            }
                            other => {
                                let msg = format!("pc={pc} callee={name} cont={other:?}");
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
            AV::Ret | AV::V => {
                self.issue(Issue::UnresolvedJump, format!("pc={pc} target={target:?}"));
                None
            }
        }
    }

    /// At a return the frame must hold exactly the results.
    fn check_return(&mut self, pc: u32, st: &[AV], rets: usize) {
        if st.len() != rets {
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
        for off_the_end in ["0x01", "a: 0x01 @a JUMPI", "JUMPDEST"] {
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
        // Only an unconditional jump returns, and only a frame that holds nothing else is given up in a tail call.
        refused(&format!("{CALL_F} 0x01 SWAP1 JUMPI STOP"), &[("f", 0, 0)], &[UnresolvedJump]);
        let tail = "@g JUMP g: 0x01 SWAP1 JUMP";
        assert_eq!(issues(&format!("{CALL_F} {tail}"), &[("f", 0, 1), ("g", 0, 1)]), []);
        refused(&format!("{CALL_F} 0x07 DUP2 {tail}"), &[("f", 0, 1), ("g", 0, 1)], &[ReturnDepth]);
        // g returns fewer results than f must.
        refused(&format!("{CALL_F} {tail}"), &[("f", 0, 2), ("g", 0, 1)], &[ReturnDepth]);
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
        assert_eq!(l.fns[2].copies[0].exit, Exit::Jump(Edge::TailCall { callee: 1 }));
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
