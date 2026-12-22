"""Can a contract's via-IR bytecode be lifted to per-function SSA? (spike analysis)

Abstract interpretation of the EVM stack per function (entry points from functionDebugData),
with depth relative to the function's entry. A block may be entered with several stack *shapes*
(depth + positions/values of jump labels and return-address symbols); each shape is analysed
separately, i.e. the block is cloned per shape, as a lifter would emit it.

Issues (any non-zero count means the contract cannot be lifted as-is):
  A_unresolved_jump          jump target is neither a constant label nor the function's own return address
  A_target_not_jumpdest      constant jump target is not a JUMPDEST
  C_below_baseline           a shape reads below the function's entry slots
  E_return_depth             return with depth != returnSlots
  E_call_underflow           call site has fewer than parameterSlots+1 values
  E_call_continuation_unresolved  continuation slot of a call is not a label
  D_ret_used_as_data         return address consumed by a non-POP, non-JUMP opcode
  X_context_blowup           a block exceeds MAX_CTX shapes (e.g. stack depth growing in a loop)
  unknown_opcode             opcode outside the table below
"""
import collections

MAX_CTX = 64
TERM = {0x00, 0xf3, 0xfd, 0xfe, 0xff}
EFFECT = {
    0x00:(0,0),0x01:(2,1),0x02:(2,1),0x03:(2,1),0x04:(2,1),0x05:(2,1),0x06:(2,1),0x07:(2,1),0x08:(3,1),0x09:(3,1),
    0x0a:(2,1),0x0b:(2,1),0x10:(2,1),0x11:(2,1),0x12:(2,1),0x13:(2,1),0x14:(2,1),0x15:(1,1),0x16:(2,1),0x17:(2,1),
    0x18:(2,1),0x19:(1,1),0x1a:(2,1),0x1b:(2,1),0x1c:(2,1),0x1d:(2,1),0x1e:(1,1),0x20:(2,1),
    0x30:(0,1),0x31:(1,1),0x32:(0,1),0x33:(0,1),0x34:(0,1),0x35:(1,1),0x36:(0,1),0x37:(3,0),0x38:(0,1),0x39:(3,0),
    0x3a:(0,1),0x3b:(1,1),0x3c:(4,0),0x3d:(0,1),0x3e:(3,0),0x3f:(1,1),
    0x40:(1,1),0x41:(0,1),0x42:(0,1),0x43:(0,1),0x44:(0,1),0x45:(0,1),0x46:(0,1),0x47:(0,1),0x48:(0,1),0x49:(1,1),0x4a:(0,1),0x4b:(0,1),
    0x50:(1,0),0x51:(1,1),0x52:(2,0),0x53:(2,0),0x54:(1,1),0x55:(2,0),0x56:(1,0),0x57:(2,0),0x58:(0,1),0x59:(0,1),0x5a:(0,1),
    0x5b:(0,0),0x5c:(1,1),0x5d:(2,0),0x5e:(3,0),0x5f:(0,1),
    0xa0:(2,0),0xa1:(3,0),0xa2:(4,0),0xa3:(5,0),0xa4:(6,0),
    0xf0:(3,1),0xf1:(7,1),0xf2:(7,1),0xf3:(2,0),0xf4:(6,1),0xf5:(4,1),0xfa:(6,1),0xfd:(2,0),0xfe:(0,0),0xff:(1,0),
}


def decode(hexcode, n_ins, unknown=()):
    """unknown: offsets of deploy-time values (immutables, library addresses); such an operand decodes to None."""
    # unlinked library placeholders (__$<34 hex>$__) occupy 20 bytes; zero them for decoding
    h = hexcode[2:] if hexcode.startswith("0x") else hexcode
    while "__" in h:
        i = h.index("__"); h = h[:i] + "0" * 40 + h[i + 40:]
    code = bytes.fromhex(h)
    ins = []; i = 0
    while len(ins) < n_ins and i < len(code):
        op = code[i]; n = op - 0x5f if 0x60 <= op <= 0x7f else 0
        ins.append((i, op, int.from_bytes(code[i+1:i+1+n], "big") if n and i + 1 not in unknown else None)); i += 1 + n
    return ins


def check(evm, debug=False, unknown=()):
    """evm: {'object','sourceMap','functionDebugData'} of one bytecode object. Returns a result dict."""
    sm = evm["sourceMap"].split(";") if evm.get("sourceMap") else []
    ins = decode(evm["object"], len(sm), unknown)
    jt = []; prev = "-"
    for e in sm:
        p = e.split(":"); j = p[3] if len(p) > 3 and p[3] != "" else prev; jt.append(j); prev = j
    idx = {pc: k for k, (pc, _, _) in enumerate(ins)}
    jumpdests = {pc for pc, op, _ in ins if op == 0x5b}
    funcs = {f["entryPoint"]: (n, f["parameterSlots"], f["returnSlots"])
             for n, f in (evm.get("functionDebugData") or {}).items() if f.get("entryPoint") is not None}
    leaders = {0} | jumpdests
    for k, (pc, op, _) in enumerate(ins):
        if (op in (0x56, 0x57) or op in TERM) and k + 1 < len(ins): leaders.add(ins[k+1][0])

    def is_label(v): return v[0] == "c" and v[1] in jumpdests
    def shape(st): return (len(st), tuple(v if (is_label(v) or v[0] == "ret") else None for v in st))
    def join(a, b): return a if a == b else ("v",)

    returns = {f: True for f in funcs}
    issues = collections.defaultdict(list); stats = collections.Counter(); ctx_count = {}; edges = {}; height = {}

    def analyze(fentry, rec):
        if fentry == 0: fname, R, entry = "<dispatch>", None, []
        else:
            fname, P, R = funcs[fentry]; entry = [("ret", fentry)] + [("p", i) for i in range(P)]
        states = collections.defaultdict(dict); work = []; reached_ret = False; blew = set()

        def merge(t, st):
            if t not in idx: return
            sh = shape(st); m = states[t]
            if sh in m:
                new = [join(a, b) for a, b in zip(m[sh], st)]
                if new != m[sh]: m[sh] = new; work.append((t, sh))
            elif len(m) >= MAX_CTX:
                if t not in blew and rec: issues["X_context_blowup"].append((fname, t))
                blew.add(t)
            else:
                m[sh] = list(st); work.append((t, sh))

        merge(fentry, entry)
        while work:
            b, sh = work.pop(); st = list(states[b][sh]); k = idx[b]
            while True:
                pc, op, imm = ins[k]
                if rec: height[fentry] = max(height.get(fentry, 0), len(st) + (0x30 <= op <= 0x8f))   # +1: most of these push

                def need(n):
                    if len(st) < n:
                        if rec: issues["C_below_baseline"].append((fname, pc, hex(op), len(st), n))
                        while len(st) < n: st.insert(0, ("v",))

                if 0x60 <= op <= 0x7f: st.append(("c", imm) if imm is not None else ("v",))
                elif op == 0x5f: st.append(("c", 0))
                elif 0x80 <= op <= 0x8f: n = op - 0x7f; need(n); st.append(st[-n])
                elif 0x90 <= op <= 0x9f: n = op - 0x8f; need(n + 1); st[-1], st[-1-n] = st[-1-n], st[-1]
                elif op in (0x56, 0x57):
                    need(1 if op == 0x56 else 2); tgt = st.pop()
                    if op == 0x57: st.pop()
                    kind = jt[k]
                    if rec and not (k > 0 and 0x5f <= ins[k-1][1] <= 0x7f):
                        stats["jump_target_not_pushed_immediately_before:" + ("ret" if tgt[0] == "ret" else "label" if is_label(tgt) else tgt[0])] += 1
                    if tgt[0] == "c":
                        t = tgt[1]
                        if t not in jumpdests:
                            if rec: issues["A_target_not_jumpdest"].append((fname, pc, t))
                        elif t in funcs and op == 0x56 and (t != fentry or kind == "i"):
                            cname, cP, cR = funcs[t]
                            if rec: edges[(fentry, t)] = max(edges.get((fentry, t), -9), len(st) - 1 - cP)
                            if not returns[t]:
                                if rec: stats["call_to_nonreturning"] += 1
                            elif len(st) < cP + 1:
                                if rec: issues["E_call_underflow"].append((fname, pc, cname))
                            else:
                                cont = st[-1 - cP]
                                if cont[0] == "ret" and cont[1] == fentry:
                                    if rec: stats["tailcall"] += 1
                                    reached_ret = True
                                elif is_label(cont):
                                    if rec: stats["call" if kind == "i" else "call_unlabelled"] += 1
                                    merge(cont[1], st[:-1 - cP] + [("v",)] * cR)
                                elif rec:
                                    issues["E_call_continuation_unresolved"].append((fname, pc, cname, cont))
                        else:
                            if rec: stats["jump"] += 1
                            merge(t, st)
                    elif tgt[0] == "ret" and tgt[1] == fentry:
                        reached_ret = True
                        if rec:
                            stats["return" if kind == "o" else "return_unlabelled"] += 1
                            if len(st) != R: issues["E_return_depth"].append((fname, pc, len(st), R))
                    elif rec:
                        issues["A_unresolved_jump"].append((fname, pc, kind, tgt))
                    if op == 0x57: merge(ins[k+1][0], st)
                    break
                else:
                    eff = EFFECT.get(op)
                    if eff is None:
                        if rec: issues["unknown_opcode"].append((fname, pc, hex(op)))
                        break
                    need(eff[0])
                    for _ in range(eff[0]):
                        v = st.pop()
                        if v[0] == "ret" and rec:
                            left = sum(1 for x in st if x[0] == "ret")
                            if op == 0x50: stats["ret_dropped_duplicate" if left else "ret_dropped_last_copy"] += 1
                            elif op in TERM: stats["ret_discarded_by_terminator"] += 1
                            else: issues["D_ret_used_as_data"].append((fname, pc, hex(op)))
                    if op in TERM:
                        if rec: stats["terminate"] += 1
                        break
                    for _ in range(eff[1]): st.append(("v",))
                k += 1
                if k >= len(ins): break
                if ins[k][0] in leaders: merge(ins[k][0], st); break
        if rec:
            for b, m in states.items(): ctx_count[(fentry, b)] = len(m)
        return reached_ret

    for _ in range(10):
        changed = False
        for f in sorted(funcs):
            r = analyze(f, False)
            if r != returns[f]: returns[f] = r; changed = True
        if not changed: break
    for f in [0] + sorted(funcs): analyze(f, True)

    reached = {b for (_, b) in ctx_count}
    copies = sum(ctx_count.values())
    return {
        "instructions": len(ins), "blocks": len(leaders), "functions": len(funcs),
        "nonreturning_functions": sum(1 for f in funcs if not returns[f]),
        "unreached_blocks": len(leaders - reached),
        "unreached_list": sorted(leaders - reached)[:200],
        "block_copies": copies, "max_shapes_per_block": max(ctx_count.values(), default=0),
        "stats": dict(stats),
        "issues": {k: len(v) for k, v in issues.items()},
        "issue_samples": {k: [list(map(str, x)) for x in v[:3]] for k, v in issues.items()},
        **({"_reached": reached, "_returns": returns, "_funcs": funcs, "_ins": ins, "_jt": jt,
            "_edges": edges, "_height": height} if debug else {}),
    }
