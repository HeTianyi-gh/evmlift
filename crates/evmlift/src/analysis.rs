//! Function identification, for bytecode that comes without solc's description. And what code generation needs beyond
//! the lifted functions: gas segments, and which functions must check the EVM stack limit at run time.

use crate::Options;
use crate::lift::{AV, Analysis, Callee, Code, Copy, Edge, Exit, FunctionInfo, Functions, Insn, Lifted, LiftedFn};
use crate::opcode::{self, Instruction, Spec};
use ruint::aliases::U256;
use std::cell::{Cell, OnceCell};
use std::collections::{HashMap, HashSet};
use std::ops::Range;

pub const EVM_STACK_LIMIT: usize = 1024;

/// Instructions whose fixed gas is charged together on entry. Only the last one may observe gas.
pub struct GasSegment {
    pub insns: Range<usize>,
    pub gas: u64,
    /// Most EVM stack slots in use on entry or after any instruction, counted from the bottom of the function's frame.
    pub max_evm_stack_height: usize,
}

pub fn gas_segments(l: &Lifted, copy: &Copy) -> Vec<GasSegment> {
    let mut out = Vec::new();
    let mut height = copy.entry.len();
    let mut seg = GasSegment { insns: copy.insns.start..copy.insns.start, gas: 0, max_evm_stack_height: height };
    for k in copy.insns.clone() {
        seg.insns.end = k + 1;
        let Some(inf) = opcode::info(l.code.insns[k].op, l.spec) else { break };
        height = height - inf.inputs as usize + inf.outputs as usize;
        seg.gas += inf.static_gas as u64;
        seg.max_evm_stack_height = seg.max_evm_stack_height.max(height);
        if inf.observes_gas && k + 1 < copy.insns.end {
            out.push(seg);
            seg = GasSegment { insns: k + 1..k + 1, gas: 0, max_evm_stack_height: height };
        }
    }
    out.push(seg);
    out
}

/// A call from one lifted function to another.
struct Call {
    callee: usize,
    /// EVM stack depth of the bottom of the callee's frame, relative to the caller's.
    base: isize,
}

/// Call graph over `Lifted::fns`. The vectors are indexed by function, and say nothing about functions that are not
/// `reachable`.
pub struct CallGraph {
    calls: Vec<Vec<Call>>,
    /// The reachable functions that are neither in a call cycle nor called from one. Callers come before callees.
    non_recursive_functions: Vec<usize>,
    /// From the dispatcher, through calls.
    pub reachable: Vec<bool>,
    /// Checks the EVM stack limit at run time, in each segment, because the depth is not known to stay within it.
    pub checks_evm_stack_limit: Vec<bool>,
    /// Takes as an argument how many EVM stack slots are in use below its frame: checks the limit, or calls a function
    /// that takes it. The dispatcher takes no argument: its base is 0.
    pub needs_evm_stack_base: Vec<bool>,
    /// Deepest EVM stack, in slots, over the functions that are neither in a call cycle nor called from one.
    pub static_evm_stack_depth: usize,
}

impl CallGraph {
    pub fn new(l: &Lifted) -> CallGraph {
        let n = l.fns.len();
        let calls: Vec<Vec<Call>> = l.fns.iter().map(|f| f.copies.iter().filter_map(call_of).collect()).collect();
        let mut reachable = vec![false; n];
        let mut work = vec![l.dispatcher];
        while let Some(f) = work.pop() {
            if !std::mem::replace(&mut reachable[f], true) {
                work.extend(calls[f].iter().map(|c| c.callee));
            }
        }

        // Kahn's algorithm: what is never freed of callers is in a cycle or reachable from one.
        let mut callers = vec![0usize; n];
        for f in (0..n).filter(|&f| reachable[f]) {
            calls[f].iter().for_each(|c| callers[c.callee] += 1);
        }
        let mut order = vec![l.dispatcher];
        let mut base = vec![isize::MIN; n];
        base[l.dispatcher] = 0;
        let mut static_evm_stack_depth = 0;
        let mut i = 0;
        while let Some(&f) = order.get(i) {
            i += 1;
            let segments = l.fns[f].copies.iter().flat_map(|c| gas_segments(l, c));
            let height = segments.map(|s| s.max_evm_stack_height).max().unwrap_or(0);
            static_evm_stack_depth = static_evm_stack_depth.max((base[f] + height as isize) as usize);
            for c in &calls[f] {
                base[c.callee] = base[c.callee].max(base[f] + c.base);
                callers[c.callee] -= 1;
                if callers[c.callee] == 0 {
                    order.push(c.callee);
                }
            }
        }
        let mut checks_evm_stack_limit = reachable.clone();
        if static_evm_stack_depth <= EVM_STACK_LIMIT {
            order.iter().for_each(|&f| checks_evm_stack_limit[f] = false);
        }
        let mut needs_evm_stack_base = checks_evm_stack_limit.clone();
        for &f in order.iter().rev() {
            needs_evm_stack_base[f] |= calls[f].iter().any(|c| needs_evm_stack_base[c.callee]);
        }
        CallGraph {
            calls,
            non_recursive_functions: order,
            reachable,
            checks_evm_stack_limit,
            needs_evm_stack_base,
            static_evm_stack_depth,
        }
    }

    /// The most native stack that a contract uses before a recursive function checks how much is left. That function's
    /// frame counts, because it exists before the check. `frames` has the size of each function's native frame.
    pub fn native_stack_before_check(&self, frames: &[usize]) -> usize {
        let mut most = frames.to_vec();
        for &f in self.non_recursive_functions.iter().rev() {
            // A tail call replaces the frame, but may need more space for its arguments. Counting both is enough.
            most[f] += self.calls[f].iter().map(|c| most[c.callee]).max().unwrap_or(0);
        }
        most.into_iter().max().unwrap_or(0)
    }
}

/// All copies, in the order in which to generate them. True for a copy that goes on where the one before it ends:
/// nothing else leads to it, and that one leads nowhere else. Together they are like one block.
pub fn order_of_copies(copies: &[Copy]) -> Vec<(usize, bool)> {
    let mut ways = vec![0; copies.len()];
    for copy in copies {
        match copy.exit {
            Exit::Jump(Edge::Copy(next) | Edge::Call { cont: next, .. }) => ways[next] += 1,
            Exit::Branch { taken, fall } => [taken, fall].iter().for_each(|&next| ways[next] += 1),
            Exit::Halt | Exit::Jump(_) => {}
        }
    }
    // The function itself leads to its first copy.
    if let Some(first) = ways.first_mut() {
        *first += 1;
    }
    let continuation = |&c: &usize| match copies[c].exit {
        Exit::Jump(Edge::Copy(next)) if ways[next] == 1 => Some(next),
        _ => None,
    };
    let mut goes_on = vec![false; copies.len()];
    (0..copies.len()).filter_map(|c| continuation(&c)).for_each(|next| goes_on[next] = true);
    let first = (0..copies.len()).filter(|&c| !goes_on[c]);
    first.flat_map(|c| std::iter::successors(Some(c), continuation)).map(|c| (c, goes_on[c])).collect()
}

/// How many bytes EVM memory has at least where each copy of a block starts, indexed by function and copy. EVM memory
/// never shrinks, so it holds everything that was accessed on all paths there.
pub fn evm_memory_at_entry(l: &Lifted) -> Vec<Vec<u64>> {
    // Not reached yet.
    const NONE: u64 = u64::MAX;
    let mut at: Vec<Vec<u64>> = l.fns.iter().map(|f| vec![NONE; f.copies.len()]).collect();
    if let Some(first) = at[l.dispatcher].first_mut() {
        *first = 0;
    }
    let mut work = vec![(l.dispatcher, 0)];
    while let Some((f, c)) = work.pop() {
        let Some(copy) = l.fns[f].copies.get(c) else { continue };
        let end = at[f][c].max(copy.evm_memory_end);
        let next = match copy.exit {
            Exit::Halt | Exit::Jump(Edge::Return) => [None, None],
            Exit::Jump(Edge::Copy(copy)) => [Some((f, copy)), None],
            Exit::Jump(Edge::Call { callee, cont, .. }) => [Some((callee, 0)), Some((f, cont))],
            Exit::Jump(Edge::TailCall { callee, .. } | Edge::Diverge { callee, .. }) => [Some((callee, 0)), None],
            Exit::Branch { taken, fall } => [Some((f, taken)), Some((f, fall))],
        };
        for (f, c) in next.into_iter().flatten() {
            if end < at[f][c] {
                at[f][c] = end;
                work.push((f, c));
            }
        }
    }
    at
}

/// Which copies of blocks lead to REVERT, INVALID or an unknown instruction on every path, by function and copy. They
/// seldom run. It may miss some, and it takes calls as returning if they can, although they may also end the contract.
pub fn always_fails(l: &Lifted) -> Vec<Vec<bool>> {
    let mut fails: Vec<Vec<bool>> = l.fns.iter().map(|f| vec![false; f.copies.len()]).collect();
    // Most edges lead to a later copy, so one round in reverse order nearly does it. Others lead back, or to a function
    // that fails and comes later: three rounds find all in the contract corpus. Going on until nothing changes would
    // take quadratic time if a hostile contract has a long chain of such functions.
    for _ in 0..4 {
        for (f, function) in l.fns.iter().enumerate() {
            for (c, copy) in function.copies.iter().enumerate().rev() {
                let last = opcode::info(l.code.insns[copy.insns.end - 1].op, l.spec).map(|i| i.instruction);
                fails[f][c] = match copy.exit {
                    Exit::Halt => matches!(last, None | Some(Instruction::REVERT | Instruction::INVALID)),
                    Exit::Branch { taken, fall } => fails[f][taken] && fails[f][fall],
                    Exit::Jump(Edge::Copy(copy)) => fails[f][copy],
                    Exit::Jump(Edge::Call { cont, .. }) => fails[f][cont],
                    Exit::Jump(Edge::TailCall { .. } | Edge::Return) => false,
                    Exit::Jump(Edge::Diverge { callee, .. }) => fails[callee][0],
                };
            }
        }
    }
    fails
}

/// The result of an instruction with constant operands, topmost first. solc writes masks this way, `(1 << 160) - 1` for
/// example, because that is shorter than the constant.
pub fn fold(instruction: Instruction, operands: &[U256]) -> Option<U256> {
    let amount = |n: U256| n.saturating_to::<usize>().min(256);
    Some(match (instruction, operands) {
        (Instruction::ADD, [x, y]) => x.wrapping_add(*y),
        (Instruction::SUB, [x, y]) => x.wrapping_sub(*y),
        (Instruction::MUL, [x, y]) => x.wrapping_mul(*y),
        (Instruction::AND, [x, y]) => x & y,
        (Instruction::OR, [x, y]) => x | y,
        (Instruction::XOR, [x, y]) => x ^ y,
        (Instruction::NOT, [x]) => !x,
        (Instruction::SHL, [n, x]) => *x << amount(*n),
        (Instruction::SHR, [n, x]) => *x >> amount(*n),
        _ => return None,
    })
}

/// How large the words that functions and blocks pass on can be, so that limbs which are always zero need not be
/// passed.
pub struct Maxima {
    /// Indexed by function, copy of a block, and EVM stack slot where the copy starts.
    pub at_entry: Vec<Vec<Vec<U256>>>,
    /// Indexed by function and result.
    pub results: Vec<Vec<U256>>,
}

impl Maxima {
    /// Starts with zeros, and raises them until they hold on every path. `reachable` is that of `CallGraph`.
    pub fn new(l: &Lifted, reachable: &[bool]) -> Maxima {
        let zeros = |c: &Copy| vec![U256::ZERO; c.entry.len()];
        let mut at_entry: Vec<Vec<_>> = l.fns.iter().map(|f| f.copies.iter().map(zeros).collect()).collect();
        let rets = |f: &LiftedFn| f.info.as_ref().map_or(0, |i| i.rets as usize);
        let mut results: Vec<_> = l.fns.iter().map(|f| vec![U256::ZERO; rets(f)]).collect();

        // The lifter only keeps copies that another one leads to, so all of them run if their function does.
        let mut work: Vec<(usize, usize)> = Vec::new();
        for f in (0..l.fns.len()).rev().filter(|&f| reachable[f]) {
            work.extend((0..l.fns[f].copies.len()).rev().map(|c| (f, c)));
        }
        let mut waits: Vec<Vec<bool>> = l.fns.iter().map(|f| vec![true; f.copies.len()]).collect();

        // With nothing below the results of a tail call, the callee writes them for our caller, so both must return the
        // same limbs. Functions with the same number here share the bounds of their results.
        let mut group: Vec<usize> = (0..l.fns.len()).collect();
        for &(f, c) in &work {
            if let Exit::Jump(Edge::TailCall { callee, base: 0 }) = l.fns[f].copies[c].exit
                && group[f] != group[callee]
            {
                let (old, new) = (group[f], group[callee]);
                group.iter_mut().filter(|g| **g == old).for_each(|g| *g = new);
            }
        }
        let mut callers: Vec<Vec<(usize, usize)>> = vec![Vec::new(); l.fns.len()];
        for &(f, c) in &work {
            if let Exit::Jump(Edge::Call { callee, .. } | Edge::TailCall { callee, base: 1.. }) =
                l.fns[f].copies[c].exit
            {
                callers[group[callee]].push((f, c));
            }
        }

        let size = |c: &Copy| c.insns.len() + c.entry.len();
        let total: usize = work.iter().map(|&(f, c)| size(&l.fns[f].copies[c])).sum();
        let mut steps = 0;
        while let Some((f, c)) = work.pop() {
            waits[f][c] = false;
            let copy = &l.fns[f].copies[c];
            steps += size(copy);
            let give_up = steps > MAX_STEPS * total;
            let mut words = Words::at_entry(copy, &at_entry[f][c]);
            for ins in &l.code.insns[copy.insns.clone()] {
                words.step(ins, l.spec);
            }
            let mut visit = |f: usize, c: usize| {
                if !std::mem::replace(&mut waits[f][c], true) {
                    work.push((f, c));
                }
            };
            let mut enter = |f: usize, c: usize, from: Vec<U256>| {
                if raise(&mut at_entry[f][c], &from, give_up) {
                    visit(f, c);
                }
            };
            match copy.exit {
                Exit::Halt => {}
                Exit::Branch { taken, fall } => {
                    let condition = words.stack.pop().unwrap();
                    let mut otherwise = words.clone();
                    words.assume(condition, true);
                    otherwise.assume(condition, false);
                    enter(f, taken, words.maxima());
                    enter(f, fall, otherwise.maxima());
                }
                Exit::Jump(Edge::Copy(copy)) => enter(f, copy, words.maxima()),
                Exit::Jump(Edge::Call { callee, base, cont }) => {
                    let mut slots = words.maxima();
                    enter(callee, 0, slots.split_off(base));
                    slots.extend(&results[group[callee]]);
                    enter(f, cont, slots);
                }
                Exit::Jump(Edge::Diverge { callee, base }) => {
                    // Without a return address, our frame lacks the callee's first slot.
                    let mut slots = words.maxima();
                    let arguments = slots.split_off((base + 1) as usize);
                    enter(callee, 0, [U256::ZERO].into_iter().chain(arguments).collect());
                }
                Exit::Jump(Edge::TailCall { callee, base: 0 }) => enter(callee, 0, words.maxima()),
                Exit::Jump(Edge::TailCall { callee, base }) => {
                    let mut slots = words.maxima();
                    enter(callee, 0, slots.split_off(base));
                    slots.extend(&results[group[callee]]);
                    if raise(&mut results[group[f]], &slots, give_up) {
                        callers[group[f]].iter().for_each(|&(f, c)| visit(f, c));
                    }
                }
                Exit::Jump(Edge::Return) => {
                    if raise(&mut results[group[f]], &words.maxima(), give_up) {
                        callers[group[f]].iter().for_each(|&(f, c)| visit(f, c));
                    }
                }
            }
        }
        Maxima { at_entry, results: group.iter().map(|&g| results[g].clone()).collect() }
    }
}

/// How often `Maxima::new` may go over the whole contract, on average, before it gives up on bounds that still rise.
/// Otherwise hostile code could keep the compiler busy. Contracts need about 2, and at most 7 in the corpus.
const MAX_STEPS: usize = 16;

/// How many limbs hold every number up to `max`.
pub fn limbs(max: U256) -> usize {
    max.bit_len().div_ceil(64)
}

/// Whether anything has changed. With `give_up`, everything rises at once.
fn raise(maxima: &mut [U256], to: &[U256], give_up: bool) -> bool {
    assert_eq!(maxima.len(), to.len());
    let mut changed = false;
    for (old, new) in maxima.iter_mut().zip(to).filter(|(old, new)| *new > &**old) {
        // In few steps, so that a loop that counts does not take long.
        let steps = [1, 32, 63, 64, 128, 160, 192];
        let step = steps.into_iter().map(|bits| (U256::ONE << bits) - U256::ONE).find(|step| step >= new);
        *old = step.unwrap_or(U256::MAX);
        changed = true;
    }
    if changed && give_up {
        maxima.fill(U256::MAX);
    }
    changed
}

/// What is known about the words on the EVM stack while a block runs.
#[derive(Clone)]
struct Words {
    words: Vec<KnownWord>,
    /// Indices in `words`: slots with the same index hold the same word.
    stack: Vec<usize>,
}

#[derive(Clone)]
struct KnownWord {
    max: U256,
    is_constant: bool,
    from: From,
}

/// How a word was made, if knowing whether it is zero tells something about its operands.
#[derive(Clone, std::marker::Copy)]
enum From {
    Greater(usize, usize),
    Equal(usize, usize),
    IsZero(usize),
    /// Zero if and only if the operands are equal.
    Difference(usize, usize),
    And(usize, usize),
    Or(usize, usize),
    Other,
}

/// EVM memory, call data and the like are in one allocation each, which cannot be larger.
const MAX_SIZE: U256 = U256::from_limbs([isize::MAX as u64, 0, 0, 0]);

impl Words {
    fn at_entry(copy: &Copy, maxima: &[U256]) -> Words {
        let word = |(v, max): (&AV, &U256)| match *v {
            AV::Const(c) => KnownWord { max: U256::from_limbs(c), is_constant: true, from: From::Other },
            AV::Label(pc) => KnownWord { max: U256::from(pc), is_constant: true, from: From::Other },
            _ => KnownWord { max: *max, is_constant: false, from: From::Other },
        };
        let words: Vec<_> = copy.entry.iter().zip(maxima).map(word).collect();
        Words { stack: (0..words.len()).collect(), words }
    }

    fn maxima(&self) -> Vec<U256> {
        self.stack.iter().map(|&w| self.words[w].max).collect()
    }

    fn lower(&mut self, word: usize, max: U256) {
        self.words[word].max = self.words[word].max.min(max);
    }

    /// `word` is not zero, or it is.
    fn assume(&mut self, word: usize, is_set: bool) {
        let mut facts = vec![(word, is_set)];
        // Each fact once: in `DUP1 OR DUP1 OR ..`, the number of ways to an operand doubles with every `OR`.
        let mut seen = HashSet::new();
        while let Some((word, is_set)) = facts.pop() {
            if !seen.insert((word, is_set)) {
                continue;
            }
            if !is_set {
                self.lower(word, U256::ZERO);
            }
            match (self.words[word].from, is_set) {
                (From::Greater(x, y), true) => self.lower(y, self.words[x].max.saturating_sub(U256::ONE)),
                (From::Greater(x, y), false) => self.lower(x, self.words[y].max),
                (From::Equal(x, y), true) | (From::Difference(x, y), false) => {
                    self.lower(x, self.words[y].max);
                    self.lower(y, self.words[x].max);
                }
                (From::IsZero(x), is_set) => facts.push((x, !is_set)),
                (From::And(x, y), true) | (From::Or(x, y), false) => facts.extend([(y, is_set), (x, is_set)]),
                _ => {}
            }
        }
    }

    /// Of a JUMPI, this only pops the target.
    fn step(&mut self, ins: &Insn, spec: Spec) {
        use Instruction::*;
        let Some(info) = opcode::info(ins.op, spec) else { return };
        let (top, inputs) = (self.stack.len(), info.inputs as usize);
        match info.instruction {
            DUP => return self.stack.push(self.stack[top - inputs]),
            SWAP => return self.stack.swap(top - 1, top - inputs),
            JUMPI => return self.stack.truncate(top - 1),
            _ => {}
        }
        let operand = |i: usize| self.stack[top - 1 - i];
        let max = |i: usize| self.words[operand(i)].max;
        let constant = |i: usize| self.words[operand(i)].is_constant.then(|| max(i));
        let all_bits = |max: U256| U256::MAX >> (256 - max.bit_len());
        let from = match info.instruction {
            GT => From::Greater(operand(0), operand(1)),
            LT => From::Greater(operand(1), operand(0)),
            EQ => From::Equal(operand(0), operand(1)),
            ISZERO => From::IsZero(operand(0)),
            SUB | XOR => From::Difference(operand(0), operand(1)),
            AND => From::And(operand(0), operand(1)),
            OR => From::Or(operand(0), operand(1)),
            _ => From::Other,
        };
        let result = match info.instruction {
            PUSH | PUSH0 if ins.deploy_value.is_none() => U256::from_limbs(ins.imm),
            ADD => max(0).saturating_add(max(1)),
            MUL => max(0).saturating_mul(max(1)),
            DIV => constant(1).and_then(|y| max(0).checked_div(y)).unwrap_or(max(0)),
            MOD => max(0).min(max(1).saturating_sub(U256::ONE)),
            ADDMOD | MULMOD => max(2).saturating_sub(U256::ONE),
            AND => max(0).min(max(1)),
            OR | XOR => all_bits(max(0).max(max(1))),
            SHL => match constant(0) {
                Some(n) if n < U256::from(256) => max(1).checked_shl(n.to()).unwrap_or(U256::MAX),
                Some(_) => U256::ZERO,
                None => U256::MAX,
            },
            SHR => constant(0).map_or(max(1), |n| max(1) >> n.saturating_to::<usize>().min(256)),
            LT | GT | SLT | SGT | EQ | ISZERO | CALL | CALLCODE | DELEGATECALL | STATICCALL => U256::ONE,
            BYTE => U256::from(255),
            CLZ => U256::from(256),
            PC | MSIZE | CALLDATASIZE | CODESIZE | RETURNDATASIZE => MAX_SIZE,
            GAS | EXTCODESIZE => U256::from(u64::MAX),
            ADDRESS | ORIGIN | CALLER | COINBASE | CREATE | CREATE2 => U256::MAX >> 96,
            _ => U256::MAX,
        };
        let operands: Option<Vec<U256>> = (0..inputs).map(constant).collect();
        let folded = operands.and_then(|operands| fold(info.instruction, &operands));
        let is_push = matches!(info.instruction, PUSH | PUSH0) && ins.deploy_value.is_none();
        let (result, is_constant) = (folded.unwrap_or(result), is_push || folded.is_some());
        if info.instruction.evm_memory_access().is_some() {
            // Otherwise, it has ended the contract.
            self.lower(operand(0), MAX_SIZE);
        }
        self.stack.truncate(top - inputs);
        for _ in 0..info.outputs {
            self.stack.push(self.words.len());
            self.words.push(KnownWord { max: result, is_constant, from });
        }
    }
}

fn call_of(c: &Copy) -> Option<Call> {
    let edge = match c.exit {
        Exit::Jump(e) => e,
        Exit::Branch { .. } | Exit::Halt => return None, // a JUMPI never calls
    };
    match edge {
        Edge::Call { callee, base, .. } | Edge::TailCall { callee, base } => Some(Call { callee, base: base as isize }),
        Edge::Diverge { callee, base } => Some(Call { callee, base }),
        Edge::Copy(_) | Edge::Return => None,
    }
}

/// What `identify_functions` knows about a JUMPDEST.
#[derive(Clone, Default)]
struct FunctionCandidate {
    jumpdest: u32,
    /// Without the results. `callee` sets it, and only `callee` makes a JUMPDEST a candidate.
    info: OnceCell<FunctionInfo>,
    rets: OnceCell<u16>,
    refused: Cell<bool>,
}

struct FunctionCandidates {
    /// Sorted by `jumpdest`.
    list: Vec<FunctionCandidate>,
}

impl Functions for FunctionCandidates {
    fn info(&self, function: usize) -> &FunctionInfo {
        self.list[function].info.get().unwrap()
    }

    fn callee(&self, target: u32, st: &[AV]) -> Option<Callee> {
        let function = self.list.binary_search_by_key(&target, |c| c.jumpdest).unwrap();
        let candidate = &self.list[function];
        if candidate.refused.get() {
            return None;
        }
        let above = st.iter().rev().position(|v| matches!(v, AV::Label(_) | AV::Ret))?;
        let params = u16::try_from(above).ok()?;
        let new = || FunctionInfo { name: format!("f{target}"), entry: target, params, rets: 0 };
        let info = candidate.info.get_or_init(new);
        let rets = candidate.rets.get().map(|&rets| rets as usize);
        // A function that never returns needs no return address. What looks like one may then be any label of the
        // caller, at another depth for each call, and that is no issue of the callers.
        let params = if rets.is_some() { info.params as usize } else { above };
        Some(Callee { function, params, rets })
    }

    fn may_return(&self, function: usize, results: usize) -> bool {
        u16::try_from(results).is_ok_and(|n| *self.list[function].rets.get_or_init(|| n) == n)
    }
}

/// Guess the functions of `code`, which comes without solc's description of them. A wrong guess is harmless, because
/// the verifier checks it.
///
/// A function may start where a JUMP goes with a label on the EVM stack. The topmost one is taken for the return
/// address. With each function comes the number of labels that calls to it return to, and whether it calls others
/// that return.
pub(crate) fn identify_functions(code: &Code, options: &Options) -> Vec<(FunctionInfo, usize, bool)> {
    let candidate = |&jumpdest: &u32| FunctionCandidate { jumpdest, ..Default::default() };
    let mut candidates = FunctionCandidates { list: code.jumpdests.iter().map(candidate).collect() };
    candidates.list.sort_unstable_by_key(|c| c.jumpdest);
    let slots_left = Cell::new(options.max_tracked_evm_stack_slots);
    let instructions_left = Cell::new(options.max_lifted_instructions);
    let new = |f| Analysis::new(code, &candidates, f, options.spec, &slots_left, &instructions_left);

    // By `Analysis::current_function`, so the dispatcher is `None`.
    let mut analyses: HashMap<Option<usize>, Analysis> = HashMap::from([(None, new(None))]);
    // For each candidate: the caller, and the copy that ends with the call.
    let mut waiting: Vec<Vec<(Option<usize>, usize)>> = vec![Vec::new(); candidates.list.len()];
    // The last one goes on, so a call is followed by what it calls, and then by what comes after it.
    let mut unfinished = vec![None];
    while let Some(&current) = unfinished.last() {
        let a = analyses.get_mut(&current).unwrap();
        // The dispatcher is no guess, so its issues do not matter here.
        if let Some(f) = current
            && !a.issues.is_empty()
        {
            candidates.list[f].refused.set(true);
            // The limits are better spent on its callers, which follow the same blocks.
            a.work.clear();
        }
        if let Some(c) = a.work.pop() {
            a.visit(c);
            for (callee, c) in std::mem::take(&mut a.diverges) {
                waiting[callee].push((current, c));
                analyses.entry(Some(callee)).or_insert_with(|| {
                    unfinished.push(Some(callee));
                    new(Some(callee))
                });
            }
            continue;
        }
        unfinished.pop();
        if let Some(f) = current
            && (candidates.list[f].refused.get() || candidates.list[f].rets.get().is_some())
        {
            for (caller, c) in std::mem::take(&mut waiting[f]) {
                analyses.get_mut(&caller).unwrap().work.push(c);
                unfinished.push(caller);
            }
        }
    }

    let mut returns_to = vec![HashSet::new(); candidates.list.len()];
    for a in analyses.values() {
        for c in &a.copies {
            if let Exit::Jump(Edge::Call { callee, cont, .. }) = c.exit {
                // Edges number callees as `Lifted::fns` does, where the dispatcher is 0.
                returns_to[callee - 1].insert(a.copies[cont].block);
            }
        }
    }
    // In recursion, a call can be older than the issue that refused the callee.
    let is_function = |&f: &usize| !returns_to[f].is_empty() && !candidates.list[f].refused.get();
    let function = |f: usize| {
        let rets = candidates.list[f].rets.get().copied().unwrap();
        let is_call = |c: &Copy| matches!(c.exit, Exit::Jump(Edge::Call { .. } | Edge::TailCall { .. }));
        let calls = analyses[&Some(f)].copies.iter().any(is_call);
        (FunctionInfo { rets, ..candidates.info(f).clone() }, returns_to[f].len(), calls)
    };
    (0..candidates.list.len()).filter(is_function).map(function).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lift::{DeployValue, lift, tests::lifted};
    use crate::test_utils::asm;

    #[test]
    fn blocks_that_always_fail() {
        let src = "0x0 CALLDATALOAD @calls JUMPI 0x1 CALLDATALOAD @both JUMPI @one JUMP
            both: 0x2 CALLDATALOAD @reverts JUMPI PUSH0 INVALID
            reverts: PUSH0 PUSH0 REVERT
            one: 0x3 CALLDATALOAD @reverts JUMPI @ends JUMP
            calls: 0x4 CALLDATALOAD @returns JUMPI @back @fails JUMP back: STOP
            returns: @fails_after @works JUMP fails_after: 0x5 CALLDATALOAD @diverges JUMPI @reverts JUMP
            diverges: @never JUMP
            fails: @never2 JUMP never2: 0x6 INVALID
            works: 0x7 CALLDATALOAD @tail JUMPI return: JUMP tail: @works2 JUMP
            works2: 0x8 CALLDATALOAD @tail2 JUMPI JUMP tail2: @fails JUMP
            ends: PUSH0 PUSH0 RETURN
            never: PUSH0 PUSH0 REVERT";
        let functions = [("fails", 0, 0), ("works", 0, 0), ("works2", 0, 0), ("ends", 0, 0), ("never", 0, 0)];
        let l = lifted(src, &functions);
        let (_, labels) = asm(src);
        let mut failing: Vec<&str> = Vec::new();
        for (function, fails) in l.fns.iter().zip(always_fails(&l)) {
            for (copy, _) in function.copies.iter().zip(fails).filter(|(_, fails)| *fails) {
                failing.extend(labels.iter().filter(|(_, pc)| **pc == copy.block).map(|(name, _)| name.as_str()));
            }
        }
        failing.sort();
        let expected =
            ["both", "calls", "diverges", "fails", "fails_after", "never", "never2", "returns", "reverts", "tail2"];
        assert_eq!(failing, expected);
        let unknown_instruction = lift(&[0x0c], &[], &[], &Options::default()).unwrap();
        assert_eq!(always_fails(&unknown_instruction), [[true]]);
    }

    /// Every instruction whose result the analysis bounds, run on many operands: no result is above its bound.
    #[test]
    fn no_result_is_above_its_maximum() {
        let n = |x: u64| U256::from(x);
        let numbers =
            [n(0), n(1), n(5), n(31), n(255), n(256), n(u64::MAX), n(1) << 64, U256::MAX >> 96, n(1) << 255, U256::MAX];
        type Operation = fn(U256, U256) -> U256;
        const SIGN: U256 = U256::from_limbs([0, 0, 0, 1 << 63]);
        let operations: [(u8, Operation); 20] = [
            (0x01, |x, y| x.wrapping_add(y)),
            (0x02, |x, y| x.wrapping_mul(y)),
            (0x03, |x, y| x.wrapping_sub(y)),
            (0x04, |x, y| x.checked_div(y).unwrap_or_default()),
            (0x06, |x, y| x.checked_rem(y).unwrap_or_default()),
            (0x10, |x, y| U256::from(x < y)),
            (0x11, |x, y| U256::from(x > y)),
            (0x14, |x, y| U256::from(x == y)),
            (0x16, |x, y| x & y),
            (0x17, |x, y| x | y),
            (0x18, |x, y| x ^ y),
            (0x1b, |n, x| x << n.saturating_to::<usize>().min(256)),
            (0x1c, |n, x| x >> n.saturating_to::<usize>().min(256)),
            (0x12, |x, y| U256::from(x ^ SIGN < y ^ SIGN)),
            (0x13, |x, y| U256::from(x ^ SIGN > y ^ SIGN)),
            (0x15, |x, _| U256::from(x.is_zero())),
            (0x19, |x, _| !x),
            (
                0x1a,
                |i, x| if i < U256::from(32) { U256::from(x.to_be_bytes::<32>()[i.to::<usize>()]) } else { U256::ZERO },
            ),
            (0x1d, |n, x| x.arithmetic_shr(n.saturating_to::<usize>().min(256))),
            (0x1e, |x, _| U256::from(x.leading_zeros())),
        ];
        let ins = |op| Insn { pc: 0, op, imm: [0; 4], deploy_value: None };
        // Each operand is a constant, or anything up to a maximum.
        for (max_x, max_y, constants) in
            numbers.iter().flat_map(|x| numbers.iter().flat_map(move |y| (0..4).map(move |c| (*x, *y, c))))
        {
            let is_constant = [constants & 1 != 0, constants & 2 != 0];
            let up_to = |max: U256, is_constant: bool| {
                numbers.iter().copied().filter(move |v| if is_constant { *v == max } else { *v <= max })
            };
            for (op, run) in operations {
                let word = |max, is_constant| KnownWord { max, is_constant, from: From::Other };
                let words = vec![word(max_y, is_constant[1]), word(max_x, is_constant[0])];
                let mut before = Words { words, stack: vec![0, 1] };
                before.step(&ins(op), Spec::Osaka);
                for (x, y) in
                    up_to(max_x, is_constant[0]).flat_map(|x| up_to(max_y, is_constant[1]).map(move |y| (x, y)))
                {
                    let result = run(x, y);
                    let bound = &before.words[2];
                    assert!(result <= bound.max && (!bound.is_constant || result == bound.max), "{op:#x} {x} {y}");
                    // What the result being zero or not says about the operands holds too.
                    let mut after = before.clone();
                    after.assume(2, !result.is_zero());
                    assert!(x <= after.words[1].max && y <= after.words[0].max, "{op:#x} {x} {y} after a branch");
                }
            }
        }
    }

    #[test]
    fn a_remainder_is_below_the_modulus() {
        let up_to = |max| KnownWord { max, is_constant: false, from: From::Other };
        for modulus in [0, 1, 1u64 << 32].map(U256::from) {
            for op in [0x08, 0x09] {
                let mut words = Words { words: vec![up_to(modulus), up_to(U256::MAX)], stack: vec![0, 1, 1] };
                words.step(&Insn { pc: 0, op, imm: [0; 4], deploy_value: None }, Spec::Osaka);
                assert_eq!(words.maxima(), [modulus.saturating_sub(U256::ONE)]);
            }
        }
    }

    #[test]
    fn many_returns_behind_a_tail_call() {
        // Each return raises one result. Were each to double the visits of the tail call, this would not end.
        let results = 8;
        let (mut branches, mut returns) = (String::new(), String::new());
        for i in 0..7 * results {
            branches += &format!("0x{i:x} CALLDATALOAD @r{i} JUMPI ");
            // The last return is analysed first, so it has the smallest words.
            let rises = 7 * results - 1 - i;
            let bits = |result: usize| [0, 1, 32, 63, 64, 128, 160, 192][(rises + results - result) / results];
            let words: String = (0..results).map(|r| format!("0x{:x} ", (U256::ONE << bits(r)) - U256::ONE)).collect();
            returns += &format!("r{i}: {words} SWAP{results} JUMP ");
        }
        let src = format!("@back @f JUMP back: STOP f: @g JUMP g: {branches} STOP {returns}");
        let l = lifted(&src, &[("f", 0, results as u16), ("g", 0, results as u16)]);
        let maxima = Maxima::new(&l, &[true; 3]);
        assert_eq!(maxima.results[1], maxima.results[2]);
        assert_eq!(maxima.results[1], [(U256::ONE << 192) - U256::ONE; 8]);
    }

    #[test]
    fn bounds_that_rise_too_often_are_given_up() {
        // The first slot stays 0 or 1. Each round of the loop raises one of the others.
        let largest_first_slot = |rotate: &str| {
            let src = format!(
                "0x0 CALLDATALOAD ISZERO {} 0x1 @loop JUMP
                 loop: 0x100000000 MUL {rotate} 0x0 CALLDATALOAD @loop JUMPI STOP",
                "PUSH0 ".repeat(15)
            );
            let l = lifted(&src, &[]);
            let entry = l.fns[0].copies.iter().position(|c| c.entry.len() == 17).unwrap();
            Maxima::new(&l, &[true]).at_entry[0][entry][0]
        };
        assert_eq!(largest_first_slot(""), U256::ONE);
        let rotate: String = (1..16).map(|i| format!("SWAP{i} ")).collect();
        assert_eq!(largest_first_slot(&rotate), U256::MAX);
    }

    #[test]
    fn conditions_made_of_many_others() {
        // The first has 2^10000 ways from the condition to the call data. The second overflows the native stack if
        // every step is a call.
        for condition in ["DUP1 OR ".repeat(10_000), "ISZERO ".repeat(24_000)] {
            let l = lifted(&format!("0x0 CALLDATALOAD DUP1 {condition} @set JUMPI STOP set: STOP"), &[]);
            let maxima = Maxima::new(&l, &[true]);
            assert!(maxima.at_entry[0].contains(&vec![U256::ZERO]) && maxima.at_entry[0].contains(&vec![U256::MAX]));
        }
    }

    #[test]
    fn copies_that_go_on() {
        // Blocks a, b and d each have one way there, but only d goes on: a call and a branch lead to the others.
        let src = "@a @f JUMP a: 0x00 CALLDATALOAD @b JUMPI @c JUMP b: @c JUMP d: STOP c: @d JUMP f: JUMP";
        let (l, labels) = (lifted(src, &[("f", 0, 0)]), asm(src).1);
        let copies = &l.fns[0].copies;
        let order = order_of_copies(copies);
        let block = |place: usize| copies[order[place].0].block;
        let goes_on: Vec<usize> = (0..order.len()).filter(|&place| order[place].1).collect();
        assert_eq!((order.len(), goes_on.len()), (copies.len(), 1));
        assert_eq!((block(goes_on[0]), block(goes_on[0] - 1)), (labels["d"], labels["c"]));
        // The start of a function is a second way there.
        assert_eq!(order_of_copies(&lifted("a: @b JUMP b: @a JUMP", &[]).fns[0].copies), [(0, false), (1, true)]);
        assert_eq!(order_of_copies(&[]), []);
    }

    #[test]
    fn segments_end_after_instructions_that_observe_gas() {
        let l = lifted("0x01 0x02 ADD POP GAS 0x03 SSTORE STOP", &[]);
        let segs = gas_segments(&l, &l.fns[0].copies[0]);
        let got: Vec<_> = segs.iter().map(|s| (s.insns.clone(), s.gas, s.max_evm_stack_height)).collect();
        assert_eq!(got, [(0..5, 3 + 3 + 3 + 2 + 2, 2), (5..7, 3, 2), (7..8, 0, 0)]);
        let l = lifted("GAS a: STOP", &[]);
        assert_eq!(gas_segments(&l, &l.fns[0].copies[0]).len(), 1);
        // The last instruction of a segment may be the one that reaches its greatest height.
        let l = lifted("0x01 GAS POP POP STOP", &[]);
        let heights: Vec<_> = gas_segments(&l, &l.fns[0].copies[0]).iter().map(|s| s.max_evm_stack_height).collect();
        assert_eq!(heights, [2, 2]);
        // An unknown instruction costs nothing, but it runs: it halts.
        let l = lift(&[0x5a, 0x0c], &[], &[], &Options::default()).unwrap();
        let got: Vec<_> = gas_segments(&l, &l.fns[0].copies[0]).iter().map(|s| (s.insns.clone(), s.gas)).collect();
        assert_eq!(got, [(0..1, 2), (1..2, 0)]);
    }

    #[test]
    fn static_evm_stack_depth_adds_up_along_calls() {
        let l = lifted("0x01 0x02 @back 0x05 @inc JUMP back: STOP inc: 0x01 0x01 ADD ADD SWAP1 JUMP", &[("inc", 1, 1)]);
        let g = CallGraph::new(&l);
        // Two values below inc's frame of return address, parameter and two constants.
        assert_eq!(g.static_evm_stack_depth, 6);
        assert_eq!((g.checks_evm_stack_limit, g.needs_evm_stack_base), (vec![false; 2], vec![false; 2]));
    }

    #[test]
    fn static_evm_stack_depth_is_the_deepest_of_all_paths() {
        // f is called at EVM stack depth 3, then at 0, and is deepest in its second block, after a GAS.
        let src = "0x01 0x02 0x03 @a @f JUMP a: POP POP POP @b @f JUMP b: STOP
            f: 0x00 CALLDATALOAD @x JUMPI JUMP x: GAS 0x01 0x02 POP POP POP JUMP";
        assert_eq!(CallGraph::new(&lifted(src, &[("f", 0, 0)])).static_evm_stack_depth, 3 + 4);
        // Without a return address, f starts one lower: its 1024 values just fit.
        let l = lifted(&format!("@f JUMP f: {} STOP", "PUSH0 ".repeat(1024)), &[("f", 0, 0)]);
        let g = CallGraph::new(&l);
        assert_eq!((g.static_evm_stack_depth, g.checks_evm_stack_limit), (1024, vec![false; 2]));
    }

    #[test]
    fn native_stack_adds_up_along_calls() {
        // The dispatcher calls f, which calls h, and then goes on as g.
        let src = "@m @f JUMP m: @n @h JUMP n: STOP f: @r @h JUMP r: @g JUMP g: JUMP h: JUMP";
        let g = CallGraph::new(&lifted(src, &[("f", 0, 0), ("g", 0, 0), ("h", 0, 0)]));
        assert_eq!(g.native_stack_before_check(&[1, 10, 100, 1000]), 1 + 10 + 1000);
        assert_eq!(g.native_stack_before_check(&[1, 10, 5000, 1000]), 1 + 10 + 5000);
    }

    #[test]
    fn recursion_checks_the_evm_stack_limit() {
        // main -> outer -> rec -> rec, leaf; main -> free
        let src = "@m1 @outer JUMP m1: @m2 @free JUMP m2: STOP
            free: JUMP
            outer: @o1 @rec JUMP o1: JUMP
            rec: @r1 @leaf JUMP r1: 0x00 CALLDATALOAD @r2 JUMPI @r2 @rec JUMP r2: JUMP
            leaf: JUMP";
        let names = ["free", "outer", "rec", "leaf"];
        let l = lifted(src, &names.map(|n| (n, 0, 0)));
        let g = CallGraph::new(&l);
        assert_eq!(g.checks_evm_stack_limit, [false, false, false, true, true]);
        assert_eq!(g.needs_evm_stack_base, [true, false, true, true, true]);
        // The dispatcher and outer wait for rec, which checks, as does leaf.
        assert_eq!(g.native_stack_before_check(&[1, 10, 100, 1000, 0]), 1 + 100 + 1000);
        assert_eq!(g.native_stack_before_check(&[1, 10, 100, 1000, 9000]), 9000);
    }

    #[test]
    fn an_evm_stack_too_deep_without_recursion_checks_the_limit() {
        // f runs above n values and adds its return address and one value.
        let checks = |n: usize| {
            let l = lifted(&format!("{} @m @f JUMP m: STOP f: 0x01 POP JUMP", "PUSH0 ".repeat(n)), &[("f", 0, 0)]);
            CallGraph::new(&l).checks_evm_stack_limit
        };
        assert_eq!(checks(1022), [false, false]);
        assert_eq!(checks(1023), [true, true]);
    }

    #[test]
    fn the_last_instruction_of_a_block_counts() {
        let segments = |src: &str, copy: usize| -> Vec<_> {
            let l = lifted(src, &[]);
            gas_segments(&l, &l.fns[0].copies[copy]).iter().map(|s| (s.gas, s.max_evm_stack_height)).collect()
        };
        assert_eq!(segments("@a JUMP a: 0x00 SELFDESTRUCT", 0), [(3 + 8, 1)]);
        assert_eq!(segments("@a JUMP a: 0x00 SELFDESTRUCT", 1), [(1 + 3 + 5000, 1)]);
        assert_eq!(segments("CALLDATASIZE @a JUMPI a: STOP", 0), [(2 + 3 + 10, 2)]);
        // The first block falls into the second, right after a push.
        assert_eq!(segments("PUSH0 a: POP STOP", 0), [(2, 1)]);
        assert_eq!(segments("PUSH0 a: POP STOP", 1), [(1 + 2, 1)]);
    }

    #[test]
    fn a_caller_may_be_deeper_than_its_callees() {
        // The dispatcher holds five values before it calls f, which holds one.
        let src = format!("{}{}@m @f JUMP m: STOP f: JUMP", "PUSH0 ".repeat(5), "POP ".repeat(5));
        assert_eq!(CallGraph::new(&lifted(&src, &[("f", 0, 0)])).static_evm_stack_depth, 5);
    }

    #[test]
    fn a_tail_call_is_a_call_above_what_is_left() {
        let depth = |f: &str, results| {
            let src = format!("@m @f JUMP m: STOP f: {f} @g JUMP g: PUSH0 PUSH0 PUSH0 POP POP POP JUMP");
            let g = CallGraph::new(&lifted(&src, &[("f", 0, results), ("g", 0, 0)]));
            assert_eq!(g.reachable, [true; 3]);
            g.static_evm_stack_depth
        };
        // f gives its frame to g, which holds its return address and three values.
        assert_eq!(depth("", 0), 4);
        assert_eq!(depth("PUSH0 PUSH0 SWAP2", 2), 2 + 4);
    }

    #[test]
    fn an_evm_stack_too_deep_next_to_recursion_checks_everything() {
        // g runs above n values; rec calls itself and is not deep.
        let graph = |n: usize| {
            let src = format!(
                "@m1 @rec JUMP m1: {} @m2 @g JUMP m2: STOP
                rec: 0x00 CALLDATALOAD @r2 JUMPI @r2 @rec JUMP r2: JUMP
                g: 0x01 POP JUMP",
                "PUSH0 ".repeat(n)
            );
            let g = CallGraph::new(&lifted(&src, &[("rec", 0, 0), ("g", 0, 0)]));
            (g.checks_evm_stack_limit, g.needs_evm_stack_base)
        };
        assert_eq!(graph(1022), (vec![false, true, false], vec![true, true, false]));
        assert_eq!(graph(1023), (vec![true; 3], vec![true; 3]));
    }

    #[test]
    fn unreachable_functions_do_not_count() {
        // Nothing calls dead, which calls g.
        let src = "@m @g JUMP m: STOP dead: @d @g JUMP d: JUMP g: JUMP";
        let g = CallGraph::new(&lifted(src, &[("dead", 0, 0), ("g", 0, 0)]));
        assert_eq!((g.reachable, g.checks_evm_stack_limit), (vec![true, false, true], vec![false; 3]));
    }

    /// The name, parameters and results of every function that is identified.
    fn identify_with(src: &str, deploy_values: &[DeployValue], options: &Options) -> Vec<(String, u16, u16)> {
        let (code, labels) = asm(src);
        let name = |entry| labels.iter().find(|(_, at)| **at == entry).unwrap().0.clone();
        let functions = identify_functions(&Code::decode(&code, deploy_values), options);
        let several_labels = functions.into_iter().filter(|(_, labels, _)| *labels >= 2);
        several_labels.map(|(f, ..)| (name(f.entry), f.params, f.rets)).collect()
    }

    fn function_list(functions: &[(&str, u16, u16)]) -> Vec<(String, u16, u16)> {
        functions.iter().map(|&(name, params, rets)| (name.to_string(), params, rets)).collect()
    }

    #[track_caller]
    fn identifies(src: &str, functions: &[(&str, u16, u16)]) {
        assert_eq!(identify_with(src, &[], &Options::default()), function_list(functions));
    }

    /// Calls `f` from two places.
    const TWICE: &str = "@a 0x01 0x02 @f JUMP a: @b 0x03 0x04 @f JUMP b: STOP";

    const TWO_CALLS_OF_G: &str = "@a @g JUMP a: @b @g JUMP b:";

    #[test]
    fn a_function_is_called_from_two_places() {
        identifies(&format!("{TWICE} f: ADD SWAP1 JUMP"), &[("f", 2, 1)]);
        identifies("@a 0x01 0x02 @f JUMP a: STOP f: ADD SWAP1 JUMP", &[]);
        // Both jumps have the same return address.
        identifies("@a 0x00 CALLDATALOAD @x JUMPI 0x01 @f JUMP x: 0x02 @f JUMP a: STOP f: POP JUMP", &[]);
        // Without a return address it is no call, so only g leads to f.
        let g = "g: 0x00 CALLDATALOAD @out JUMPI @f JUMP out: JUMP";
        identifies(&format!("{TWO_CALLS_OF_G} @f JUMP {g} f: STOP"), &[("g", 0, 0)]);
    }

    /// f never returns to its callers itself, so it is copied to them.
    #[test]
    fn a_tail_call_is_no_second_label() {
        identifies(&format!("{TWO_CALLS_OF_G} STOP g: @f JUMP f: JUMP"), &[("g", 0, 0)]);
        identifies("@a @g JUMP a: @b @h JUMP b: STOP g: @f JUMP h: @f JUMP f: JUMP", &[]);
        identifies("@a @g JUMP a: @b @f JUMP b: STOP g: @f JUMP f: JUMP", &[]);
    }

    #[test]
    fn a_loop_is_no_function() {
        let exit = "0x00 CALLDATALOAD @out JUMPI";
        identifies(&format!("@a 0x01 0x02 @f JUMP a: STOP f: {exit} @f JUMP out: POP POP JUMP"), &[]);
        // From f to `loop` to `body` and back.
        let f = format!("f: @loop JUMP body: @loop JUMP loop: {exit} @body JUMP out: ADD SWAP1 JUMP");
        identifies(&format!("{TWICE} {f}"), &[("f", 2, 1)]);
    }

    /// Nothing shows whether f got a return address.
    #[test]
    fn what_never_returns_is_no_function() {
        let g = "g: 0x00 CALLDATALOAD @fail JUMPI JUMP fail: @c 0x01 0x02 @f JUMP c: STOP";
        identifies(&format!("{TWO_CALLS_OF_G} @d 0x03 0x04 @f JUMP d: STOP {g} f: REVERT"), &[("g", 0, 0)]);
    }

    /// `x` jumps to the slot below its return address, so it is a part of the dispatcher. Only that leads to `next`.
    #[test]
    fn a_candidate_with_an_issue_is_no_function() {
        let src = format!("@next @unused @x JUMP x: SWAP1 JUMP next: POP {TWICE}");
        identifies(&format!("{src} f: ADD SWAP1 JUMP unused: STOP"), &[("f", 2, 1)]);
    }

    /// g calls f while f is only known to return. Then f turns out to return one result or none.
    #[test]
    fn a_candidate_may_be_refused_late() {
        let f = "f: 0x00 CALLDATALOAD @more JUMPI JUMP more: @r @g JUMP r: 0x01 SWAP1 JUMP";
        let g = "g: @c @f JUMP c: @d @f JUMP d: JUMP";
        identifies(&format!("@e @f JUMP e: {TWO_CALLS_OF_G} STOP {f} {g}"), &[("g", 0, 0)]);
    }

    /// f first reads below its return address. The 20 blocks from `long` on are followed for its caller only.
    #[test]
    fn a_refused_candidate_is_given_up_at_once() {
        let f = format!("f: 0x00 CALLDATALOAD @long JUMPI POP POP STOP long: {} STOP", "x: ".repeat(20));
        let src = format!("0x00 CALLDATALOAD @y JUMPI @y @f JUMP y: {TWO_CALLS_OF_G} STOP {f} g: JUMP");
        // Enough to follow them once, but not twice.
        let options = Options { max_tracked_evm_stack_slots: 60, ..Options::default() };
        assert_eq!(identify_with(&src, &[], &options), function_list(&[("g", 0, 0)]));
    }

    /// f returns one result or none.
    #[test]
    fn results_must_be_the_same_everywhere() {
        identifies(&format!("{TWICE} f: @x JUMPI POP JUMP x: SWAP1 JUMP"), &[]);
    }

    /// f keeps 7 below the return address when it jumps to g.
    #[test]
    fn results_may_be_below_those_of_a_tail_call() {
        let f = "f: POP POP 0x07 SWAP1 @g JUMP g: 0x08 SWAP1 JUMP";
        identifies(&format!("{TWICE} {f}"), &[("f", 2, 2)]);
    }

    /// Only behind the call of f in f itself is g called.
    #[test]
    fn recursion() {
        let f = "f: 0x00 CALLDATALOAD @more JUMPI ADD SWAP1 JUMP more: @r 0x05 0x06 @f JUMP";
        let r = "r: @s @g JUMP s: @t @g JUMP t: ADD ADD SWAP1 JUMP g: JUMP";
        identifies(&format!("{TWICE} {f} {r}"), &[("f", 2, 1), ("g", 0, 0)]);
    }

    /// Neither ever returns.
    #[test]
    fn recursion_without_an_end() {
        identifies(&format!("{TWO_CALLS_OF_G} STOP g: @c @h JUMP c: JUMP h: @d @g JUMP d: JUMP"), &[]);
    }

    /// In one call, one of the two arguments is a label. Only behind that call g is called.
    #[test]
    fn a_label_may_be_an_argument() {
        let e = format!("e: {TWO_CALLS_OF_G} STOP f: POP POP JUMP g: JUMP");
        let calls = "@c 0x01 0x02 @f JUMP c: @d 0x03 0x04 @f JUMP d: @e @c 0x05 @f JUMP";
        identifies(&format!("{calls} {e}"), &[("f", 2, 0), ("g", 0, 0)]);
        // In the first call, it is taken for the return address, so f is refused.
        let calls = "@c @d 0x05 @f JUMP c: @d 0x01 0x02 @f JUMP d: @e 0x03 0x04 @f JUMP";
        identifies(&format!("{calls} {e}"), &[("g", 0, 0)]);
    }

    /// f has two parameters and never returns. The first call lacks a return address, and has x and 9 below the
    /// arguments. In the other, the return address of g is right below them, which is no issue of g.
    #[test]
    fn a_return_address_may_be_missing() {
        let calls = format!("0x00 CALLDATALOAD @x JUMPI @x 0x09 0x01 0x02 @f JUMP x: {TWO_CALLS_OF_G} STOP");
        let g = "g: 0x00 CALLDATALOAD @fail JUMPI JUMP fail: 0x03 0x04 @f JUMP";
        identifies(&format!("{calls} {g} f: REVERT"), &[("g", 0, 0)]);
    }

    /// Random jumps between four blocks, and one random byte: no panic, and the list is the same each time. Without the
    /// words at the start, nearly all of this code would halt at once.
    #[test]
    fn any_code() {
        let mut state = 1_u64;
        let mut random = |n: usize| {
            state = state.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(1);
            (state >> 33) as usize % n
        };
        let tokens = ["@a", "@b", "@c", "@d", "JUMP", "JUMP", "JUMPI", "CALLDATALOAD", "DUP1", "SWAP1", "POP"];
        let mut found = 0;
        for _ in 0..2000 {
            let mut block = || (0..8).map(|_| tokens[random(tokens.len())]).collect::<Vec<_>>().join(" ");
            let start = "CALLER ".repeat(8);
            let src = [&start[..], "a:", "b:", "c:", "d:"].map(|label| format!("{label} {} ", block())).concat();
            let (mut code, _) = asm(&src);
            let at = random(code.len());
            code[at] = random(256) as u8;
            let find = || format!("{:?}", identify_functions(&Code::decode(&code, &[]), &Options::default()));
            assert_eq!(find(), find());
            found += (find() != "[]") as usize;
        }
        assert!(found > 10);
    }

    #[test]
    fn deploy_time_values_are_unknown() {
        let f = "0x000000000000000000000000000000000000000000000000000000000000002f";
        let src = &format!("@b {f} JUMP b: @c @f JUMP c: STOP f: JUMP");
        assert_eq!(asm(src).1["f"], 0x2f);
        identifies(src, &[("f", 0, 0)]);
        let value = DeployValue { id: 0, start: 4, len: 32 };
        assert_eq!(identify_with(src, &[value], &Options::default()), []);
    }

    /// f0 calls f1, and so on. Following a call by a recursive function would take many times this native stack.
    #[test]
    fn a_long_chain_of_calls() {
        let last = 10_000;
        let chain: String = (0..last).map(|i| format!("f{i}: @f{} JUMP ", i + 1)).collect();
        let src = format!("@a @f0 JUMP a: @b @f0 JUMP b: STOP {chain} f{last}: JUMP");
        let options = Options { max_lifted_instructions: usize::MAX, ..Options::default() };
        let thread = std::thread::Builder::new().stack_size(256 << 10);
        let found = thread.spawn(move || identify_with(&src, &[], &options)).unwrap().join().unwrap();
        assert_eq!(found, function_list(&[("f0", 0, 0)]));
    }

    /// Each part calls a function of its own twice, and the limits end the search somewhere.
    #[test]
    fn beyond_the_limits_nothing_more_is_found() {
        let part = |i| format!("@a{i} @f{i} JUMP f{i}: DUP1 POP JUMP a{i}: @b{i} @f{i} JUMP b{i}: ");
        let src: String = (0..100).map(part).collect();
        let found = |options: &Options| identify_with(&format!("{src} STOP"), &[], options).len();
        let default = Options::default();
        assert_eq!(found(&default), 100);
        // A part has 12 instructions. Two copies in the dispatcher take one slot each, and the function takes two. The
        // first block of the dispatcher takes one more, and three are left over.
        assert_eq!(found(&Options { max_lifted_instructions: 12 * 50, ..default.clone() }), 50);
        assert_eq!(found(&Options { max_tracked_evm_stack_slots: 4 + 4 * 50, ..default }), 50);
    }
}
