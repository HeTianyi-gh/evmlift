//! Verifier and lifter: abstract interpretation of the EVM stack per function, with one context per
//! (block, stack shape). A shape is the stack depth plus the positions of jump labels and of the function's
//! return address. A contract is accepted only if every jump resolves statically, every function respects
//! the arity solc reports, and shapes stay bounded; anything else is reported as an issue and the contract
//! must not be compiled.

use crate::opcode::{self, Spec};
use std::collections::{BTreeSet, HashMap, HashSet};

pub const MAX_SHAPES_PER_BLOCK: usize = 64;

/// One function as reported by solc's `functionDebugData` (only entries with an `entryPoint`).
#[derive(Clone, Debug)]
pub struct FunctionInfo {
    pub name: String,
    pub entry: u32,
    pub params: u16,
    pub rets: u16,
}

#[derive(Clone, Copy, Debug)]
pub struct Insn {
    pub pc: u32,
    pub op: u8,
    /// PUSH immediate as little-endian u64 limbs (zero for other opcodes).
    pub imm: [u64; 4],
}

/// Decoded bytecode.
pub struct Code {
    pub bytes: Vec<u8>,
    pub insns: Vec<Insn>,
    /// Instruction index by pc (`u32::MAX` for bytes inside PUSH immediates).
    pub idx_of_pc: Vec<u32>,
    pub jumpdests: HashSet<u32>,
    pub leaders: BTreeSet<u32>,
}

impl Code {
    pub fn decode(bytes: &[u8], spec: Spec) -> Code {
        let mut insns = Vec::new();
        let mut idx_of_pc = vec![u32::MAX; bytes.len() + 1];
        let mut i = 0usize;
        while i < bytes.len() {
            let op = bytes[i];
            let n = opcode::push_len(op);
            let mut be = [0u8; 32];
            let avail = n.min(bytes.len() - i - 1);
            // immediates past the end of code read as zero (EVM semantics), right-padded
            be[32 - n..32 - n + avail].copy_from_slice(&bytes[i + 1..i + 1 + avail]);
            let mut imm = [0u64; 4];
            for (l, limb) in imm.iter_mut().enumerate() {
                let off = 32 - 8 * (l + 1);
                *limb = u64::from_be_bytes(be[off..off + 8].try_into().unwrap());
            }
            idx_of_pc[i] = insns.len() as u32;
            insns.push(Insn { pc: i as u32, op, imm });
            i += 1 + n;
        }
        let jumpdests: HashSet<u32> = insns.iter().filter(|x| x.op == opcode::JUMPDEST).map(|x| x.pc).collect();
        let mut leaders: BTreeSet<u32> = jumpdests.iter().copied().collect();
        leaders.insert(0);
        for (k, x) in insns.iter().enumerate() {
            let ends = x.op == opcode::JUMP || x.op == opcode::JUMPI || opcode::info(x.op, spec).map_or(true, |i| i.terminates);
            if ends && k + 1 < insns.len() {
                leaders.insert(insns[k + 1].pc);
            }
        }
        Code { bytes: bytes.to_vec(), insns, idx_of_pc, jumpdests, leaders }
    }

    pub fn idx(&self, pc: u32) -> Option<usize> {
        self.idx_of_pc.get(pc as usize).copied().filter(|&i| i != u32::MAX).map(|i| i as usize)
    }
}

/// Abstract stack value.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AV {
    /// A pushed constant that is a JUMPDEST: a code label.
    Label(u32),
    /// The current function's return address.
    Ret,
    /// Another pushed constant (values above u64 are `V`).
    Const(u64),
    /// The i-th parameter slot of the current function, as on entry.
    Param(u16),
    /// Anything else.
    V,
}

/// Shape key: depth plus label / return-address positions. Encoded as one u32 per slot:
/// 0 = data, 1 = return address, 2 + pc = label.
pub type Shape = Box<[u32]>;

fn shape_of(st: &[AV]) -> Shape {
    st.iter()
        .map(|v| match v {
            AV::Label(pc) => pc + 2,
            AV::Ret => 1,
            _ => 0,
        })
        .collect()
}

fn join(a: AV, b: AV) -> AV {
    if a == b { a } else { AV::V }
}

/// A block analysed under one entry shape.
#[derive(Clone, Debug)]
pub struct Clone_ {
    pub block: u32,
    pub entry: Vec<AV>,
    /// Maximum stack height (relative to the function's slot 0) reached inside the block.
    pub max_height: usize,
}

#[derive(Debug)]
pub struct LiftedFn {
    /// `None` for the dispatcher (code entry at pc 0).
    pub info: Option<FunctionInfo>,
    pub returns: bool,
    pub clones: HashMap<(u32, Shape), Clone_>,
}

#[derive(Debug, Default)]
pub struct Report {
    pub issues: HashMap<&'static str, Vec<String>>,
    pub stats: HashMap<&'static str, u64>,
    pub blocks: usize,
    pub block_copies: usize,
    pub max_shapes_per_block: usize,
    pub unreached_blocks: usize,
}

impl Report {
    fn issue(&mut self, kind: &'static str, msg: String) {
        self.issues.entry(kind).or_default().push(msg);
    }
    fn stat(&mut self, kind: &'static str) {
        *self.stats.entry(kind).or_default() += 1;
    }
    pub fn ok(&self) -> bool {
        self.issues.is_empty()
    }
}

pub struct Lifted {
    pub code: Code,
    pub spec: Spec,
    /// Index 0 is the dispatcher; the rest follow `funcs` order.
    pub fns: Vec<LiftedFn>,
    pub fn_index: HashMap<u32, usize>,
    pub report: Report,
}

/// What a JUMP at the end of a clone does, resolved against the abstract stack.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Flow {
    Jump { target: u32 },
    Call { callee: u32, cont: Option<u32> },
    TailCall { callee: u32 },
    Return,
    Unresolved(AV),
    NotJumpdest(u64),
}

/// Resolve the transfer of control of a `JUMP`/`JUMPI` whose target operand is `tgt`, with the stack
/// (after popping the target and, for JUMPI, the condition) being `st`.
pub fn resolve(
    code: &Code,
    funcs: &HashMap<u32, FunctionInfo>,
    returns: &HashMap<u32, bool>,
    fentry: Option<u32>,
    is_jumpi: bool,
    tgt: AV,
    st: &[AV],
) -> Flow {
    match tgt {
        AV::Label(t) => {
            if !is_jumpi {
                if let Some(f) = funcs.get(&t) {
                    let p = f.params as usize;
                    // A jump to a function entry is a call when a continuation sits below its arguments.
                    // A jump to the current function's own entry with its own return address there is a loop.
                    let cont = if st.len() > p { Some(st[st.len() - 1 - p]) } else { None };
                    let self_loop = Some(t) == fentry && cont == Some(AV::Ret);
                    if !self_loop {
                        if !returns.get(&t).copied().unwrap_or(true) {
                            return Flow::Call { callee: t, cont: None };
                        }
                        return match cont {
                            Some(AV::Ret) => Flow::TailCall { callee: t },
                            Some(AV::Label(c)) => Flow::Call { callee: t, cont: Some(c) },
                            Some(other) => Flow::Unresolved(other),
                            None => Flow::Unresolved(AV::V),
                        };
                    }
                }
            }
            Flow::Jump { target: t }
        }
        AV::Ret if fentry.is_some() => Flow::Return,
        AV::Const(c) => {
            if code.jumpdests.contains(&(c as u32)) && c <= u32::MAX as u64 {
                Flow::Jump { target: c as u32 }
            } else {
                Flow::NotJumpdest(c)
            }
        }
        other => Flow::Unresolved(other),
    }
}

/// Lift `bytes` given solc's function table. Always returns the analysis; check `report.ok()` before
/// compiling. `code_len_hint` limits "unreached block" accounting to the code part (statistics only).
pub fn lift(bytes: &[u8], functions: &[FunctionInfo], spec: Spec, code_len_hint: Option<usize>) -> Lifted {
    let code = Code::decode(bytes, spec);
    let funcs: HashMap<u32, FunctionInfo> = functions.iter().map(|f| (f.entry, f.clone())).collect();
    let mut entries: Vec<u32> = funcs.keys().copied().collect();
    entries.sort_unstable();
    let mut returns: HashMap<u32, bool> = entries.iter().map(|&e| (e, true)).collect();
    // Greatest fixpoint of "function can return": start optimistic, only flip to false when no path
    // reaches the return. Errors can only add paths.
    for _ in 0..16 {
        let mut changed = false;
        for &e in &entries {
            let mut scratch = Report::default();
            let f = analyze(&code, &funcs, &returns, Some(e), spec, &mut scratch, false);
            if f.returns != returns[&e] {
                returns.insert(e, f.returns);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let mut report = Report::default();
    let mut fns = vec![analyze(&code, &funcs, &returns, None, spec, &mut report, true)];
    let mut fn_index = HashMap::new();
    for &e in &entries {
        fn_index.insert(e, fns.len());
        fns.push(analyze(&code, &funcs, &returns, Some(e), spec, &mut report, true));
    }
    let limit = code_len_hint.unwrap_or(bytes.len()) as u32;
    let leaders: BTreeSet<u32> = code.leaders.iter().copied().filter(|&pc| pc < limit).collect();
    let mut per_block: HashMap<(usize, u32), usize> = HashMap::new();
    let mut reached = HashSet::new();
    for (fi, f) in fns.iter().enumerate() {
        for (block, _) in f.clones.keys() {
            *per_block.entry((fi, *block)).or_default() += 1;
            reached.insert(*block);
        }
    }
    report.blocks = leaders.len();
    report.block_copies = per_block.values().sum();
    report.max_shapes_per_block = per_block.values().copied().max().unwrap_or(0);
    report.unreached_blocks = leaders.iter().filter(|pc| !reached.contains(pc)).count();
    Lifted { code, spec, fns, fn_index, report }
}

fn analyze(
    code: &Code,
    funcs: &HashMap<u32, FunctionInfo>,
    returns: &HashMap<u32, bool>,
    fentry: Option<u32>,
    spec: Spec,
    rep: &mut Report,
    rec: bool,
) -> LiftedFn {
    let (info, entry_stack, rets) = match fentry {
        None => (None, vec![], None),
        Some(e) => {
            let f = funcs[&e].clone();
            let mut st = vec![AV::Ret];
            st.extend((0..f.params).map(AV::Param));
            let r = f.rets as usize;
            (Some(f), st, Some(r))
        }
    };
    let fname = info.as_ref().map_or("<dispatch>".to_string(), |f| f.name.clone());
    let mut clones: HashMap<(u32, Shape), Clone_> = HashMap::new();
    let mut per_block: HashMap<u32, usize> = HashMap::new();
    let mut blew: HashSet<u32> = HashSet::new();
    let mut work: Vec<(u32, Shape)> = Vec::new();
    let mut reached_ret = false;

    let mut merge = |t: u32, st: &[AV], clones: &mut HashMap<(u32, Shape), Clone_>, work: &mut Vec<(u32, Shape)>, rep: &mut Report| {
        if code.idx(t).is_none() {
            return;
        }
        let key = (t, shape_of(st));
        if let Some(c) = clones.get_mut(&key) {
            let new: Vec<AV> = c.entry.iter().zip(st).map(|(a, b)| join(*a, *b)).collect();
            if new != c.entry {
                c.entry = new;
                work.push(key);
            }
        } else {
            let n = per_block.entry(t).or_default();
            if *n >= MAX_SHAPES_PER_BLOCK {
                if blew.insert(t) && rec {
                    rep.issue("X_context_blowup", format!("{fname} @{t}"));
                }
                return;
            }
            *n += 1;
            clones.insert(key.clone(), Clone_ { block: t, entry: st.to_vec(), max_height: st.len() });
            work.push(key);
        }
    };

    merge(fentry.unwrap_or(0), &entry_stack, &mut clones, &mut work, rep);
    while let Some(key) = work.pop() {
        let mut st = clones[&key].entry.clone();
        let mut max_h = st.len();
        let mut k = code.idx(key.0).unwrap();
        loop {
            let ins = code.insns[k];
            let op = ins.op;
            macro_rules! need {
                ($n:expr) => {
                    if st.len() < $n {
                        if rec {
                            rep.issue("C_below_baseline", format!("{fname} pc={} op={:#x} have={} need={}", ins.pc, op, st.len(), $n));
                        }
                        while st.len() < $n {
                            st.insert(0, AV::V);
                        }
                    }
                };
            }
            if (opcode::PUSH1..=opcode::PUSH32).contains(&op) || op == opcode::PUSH0 {
                let small = ins.imm[1] == 0 && ins.imm[2] == 0 && ins.imm[3] == 0;
                let v = if !small {
                    AV::V
                } else if ins.imm[0] <= u32::MAX as u64 && code.jumpdests.contains(&(ins.imm[0] as u32)) {
                    AV::Label(ins.imm[0] as u32)
                } else {
                    AV::Const(ins.imm[0])
                };
                st.push(v);
            } else if (opcode::DUP1..=opcode::DUP16).contains(&op) {
                let n = (op - opcode::DUP1 + 1) as usize;
                need!(n);
                st.push(st[st.len() - n]);
            } else if (opcode::SWAP1..=opcode::SWAP16).contains(&op) {
                let n = (op - opcode::SWAP1 + 1) as usize;
                need!(n + 1);
                let l = st.len();
                st.swap(l - 1, l - 1 - n);
            } else if op == opcode::JUMP || op == opcode::JUMPI {
                need!(if op == opcode::JUMP { 1 } else { 2 });
                let tgt = st.pop().unwrap();
                if op == opcode::JUMPI {
                    st.pop();
                }
                if rec && !(k > 0 && (opcode::PUSH0..=opcode::PUSH32).contains(&code.insns[k - 1].op)) {
                    rep.stat(match tgt {
                        AV::Ret => "jump_target_not_pushed_immediately_before:ret",
                        AV::Label(_) => "jump_target_not_pushed_immediately_before:label",
                        _ => "jump_target_not_pushed_immediately_before:other",
                    });
                }
                match resolve(code, funcs, returns, fentry, op == opcode::JUMPI, tgt, &st) {
                    Flow::Jump { target } => {
                        if rec {
                            rep.stat("jump");
                        }
                        merge(target, &st, &mut clones, &mut work, rep);
                    }
                    Flow::Call { callee, cont } => {
                        let f = &funcs[&callee];
                        let (p, r) = (f.params as usize, f.rets as usize);
                        match cont {
                            None => {
                                if rec {
                                    rep.stat("call_to_nonreturning");
                                }
                            }
                            Some(c) => {
                                if rec {
                                    rep.stat("call");
                                }
                                let mut nst = st[..st.len() - 1 - p].to_vec();
                                nst.extend(std::iter::repeat_n(AV::V, r));
                                max_h = max_h.max(nst.len());
                                merge(c, &nst, &mut clones, &mut work, rep);
                            }
                        }
                    }
                    Flow::TailCall { .. } => {
                        if rec {
                            rep.stat("tailcall");
                        }
                        reached_ret = true;
                    }
                    Flow::Return => {
                        reached_ret = true;
                        if rec {
                            rep.stat("return");
                            if Some(st.len()) != rets {
                                rep.issue("E_return_depth", format!("{fname} pc={} depth={} rets={:?}", ins.pc, st.len(), rets));
                            }
                        }
                    }
                    Flow::Unresolved(v) => {
                        if rec {
                            rep.issue("A_unresolved_jump", format!("{fname} pc={} target={v:?}", ins.pc));
                        }
                    }
                    Flow::NotJumpdest(c) => {
                        if rec {
                            rep.issue("A_target_not_jumpdest", format!("{fname} pc={} target={c:#x}", ins.pc));
                        }
                    }
                }
                if op == opcode::JUMPI {
                    merge(code.insns[k + 1].pc, &st, &mut clones, &mut work, rep);
                }
                break;
            } else {
                let Some(inf) = opcode::info(op, spec) else {
                    if rec {
                        rep.stat("undefined_opcode_halts");
                    }
                    break;
                };
                need!(inf.inputs as usize);
                for _ in 0..inf.inputs {
                    if st.pop() == Some(AV::Ret) && rec {
                        let left = st.iter().filter(|v| **v == AV::Ret).count();
                        if op == opcode::POP {
                            rep.stat(if left > 0 { "ret_dropped_duplicate" } else { "ret_dropped_last_copy" });
                        } else if inf.terminates {
                            rep.stat("ret_discarded_by_terminator");
                        } else {
                            rep.issue("D_ret_used_as_data", format!("{fname} pc={} op={}", ins.pc, inf.name));
                        }
                    }
                }
                if inf.terminates {
                    if rec {
                        rep.stat("terminate");
                    }
                    break;
                }
                for _ in 0..inf.outputs {
                    st.push(AV::V);
                }
            }
            max_h = max_h.max(st.len());
            k += 1;
            if k >= code.insns.len() {
                break; // running off the end of code is STOP
            }
            if code.leaders.contains(&code.insns[k].pc) {
                merge(code.insns[k].pc, &st, &mut clones, &mut work, rep);
                break;
            }
        }
        if let Some(c) = clones.get_mut(&key) {
            c.max_height = c.max_height.max(max_h);
        }
    }
    LiftedFn { info, returns: reached_ret, clones }
}
