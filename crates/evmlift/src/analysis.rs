//! What code generation needs beyond the lifted functions: gas segments, and which functions must check the
//! EVM stack limit at run time.

use crate::lift::{Copy, Edge, Exit, Lifted};
use crate::opcode;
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
            Exit::Jump(Edge::TailCall { callee } | Edge::Diverge { callee, .. }) => [Some((callee, 0)), None],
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

fn call_of(c: &Copy) -> Option<Call> {
    let edge = match c.exit {
        Exit::Jump(e) => e,
        Exit::Branch { .. } | Exit::Halt => return None, // a JUMPI never calls
    };
    match edge {
        Edge::Call { callee, base, .. } => Some(Call { callee, base: base as isize }),
        Edge::TailCall { callee } => Some(Call { callee, base: 0 }),
        Edge::Diverge { callee, base } => Some(Call { callee, base }),
        Edge::Copy(_) | Edge::Return => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Options;
    use crate::lift::{lift, tests::lifted};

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
    fn a_tail_call_is_a_call_at_the_same_base() {
        // f gives its frame to g, which holds its return address and three values.
        let src = "@m @f JUMP m: STOP f: @g JUMP g: PUSH0 PUSH0 PUSH0 POP POP POP JUMP";
        let g = CallGraph::new(&lifted(src, &[("f", 0, 0), ("g", 0, 0)]));
        assert_eq!((g.reachable, g.static_evm_stack_depth), (vec![true; 3], 4));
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
}
