#!/usr/bin/env python3
"""Print the contract corpus measurements behind DESIGN.md.

usage: findings.py    (needs the outputs of reproduce.py)
"""
import collections, glob, json, os, re, subprocess
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool
import liftcheck, verify
from common import OUT, solc, workers
from recompile import JOB_GB, MEM_LIMIT, solc_flags

MAX_SHAPES = 256        # without function data one block can collect far more shapes than liftcheck's default limit
# small projects of several solc versions, with and without a metadata hash
COMMENT_PROJECTS = ("uniswap-v3-core-0.8", "uniswap-v4-core", "morpho-blue", "uniswap-permit2", "solmate", "aerodrome",
                    "euler-evc", "lfj-liquidity-book")


def raw(obj): return bytes.fromhex(re.sub(r"__.{36}__", "0" * 40, obj))


def trailer(code):
    """The CBOR metadata that ends `code`, located by its own length field; b"" if there is none."""
    n = int.from_bytes(code[-2:], "big") + 2
    t = code[-n:]
    return t if 2 < n < len(code) and t[0] & 0xf0 == 0xa0 and re.search(b"solc|ipfs|bzzr", t) else b""


def positions(code, part):
    i = code.find(part)
    while i >= 0:
        yield i
        i = code.find(part, i + 1)


def runtime_objects(d):
    for path, cs in d.get("contracts", {}).items():
        for name, c in cs.items():
            db = c.get("evm", {}).get("deployedBytecode", {})
            if db.get("object"): yield path, name, db


def trailers(d):
    """Metadata of every contract of this compilation; child contracts carry theirs along when embedded."""
    objs = [c["evm"][k]["object"] for cs in d.get("contracts", {}).values() for c in cs.values() for k in ("bytecode", "deployedBytecode")]
    return {t for o in objs if o and (t := trailer(raw(o)))}


def deploy_time_values(db, code, end, c):
    """Offsets of the deploy-time values inside executable code; counts them, and any that is not where we expect."""
    op = {pc: o for pc, o, _ in liftcheck.decode(db["object"], len(db.get("sourceMap", "").split(";")))}
    immutables = [r for refs in (db.get("immutableReferences") or {}).values() for r in refs]
    links = {r["start"] for libs in (db.get("linkReferences") or {}).values() for refs in libs.values() for r in refs}
    c["with immutables"] += bool(immutables)
    for r in immutables:
        ok = r["length"] == 32 and op.get(r["start"] - 1) == 0x7f and not any(code[r["start"]:r["start"] + 32])
        c["immutable sites, zero-filled PUSH32" if ok else "immutable sites, OTHER"] += 1
    for s in links:
        c["library address sites, PUSH20" if op.get(s - 1) == 0x73 else "library address sites, in data" if s >= end else "library address sites, OTHER"] += 1
    listed = {r["start"] for r in immutables}; found = listed | {s for s in links if s < end}
    c["zero PUSH32 in code not listed as immutable"] += sum(
        o == 0x7f and pc + 1 not in listed and not any(code[pc + 1:pc + 33]) for pc, o in op.items())
    return found


def stack(r):
    """(recursive, functions guarded, live functions, deepest stack or None) of one accepted contract."""
    calls = collections.defaultdict(dict)
    for (a, b), depth in r["_edges"].items(): calls[a][b] = depth

    def reach(a):
        seen = set(); work = [a]
        while work:
            new = calls[work.pop()].keys() - seen
            seen |= new; work += new
        return seen

    live = reach(0) | {0}; cyclic = {a for a in live if a in reach(a)}
    guarded = cyclic.union(*(reach(a) for a in cyclic))
    memo = {}

    def height(a):
        if a not in memo: memo[a] = max([r["_height"].get(a, 0)] + [d + height(b) for b, d in calls[a].items() if b not in guarded])
        return memo[a]
    return bool(cyclic), len(guarded), len(live), height(0) if 0 not in guarded else None


def measure(path):
    """Everything measured on one solc output: (counters, {contract: stack}, {contract: shapes without function data})."""
    project = os.path.relpath(path, OUT).split(os.sep)[0]
    d = json.load(open(path)); known = trailers(d); c = collections.Counter(); stacks = {}; blind = {}
    for src, name, db in runtime_objects(d):
        code = raw(db["object"]); c["runtime objects"] += 1
        ins = liftcheck.decode(db["object"], len(db["sourceMap"].split(";"))) if db.get("sourceMap") else []
        end = ins[-1][0] + 1 if ins else 0
        at = [i for t in known for i in positions(code, t)]
        c["metadata trailers"] += len(at); c["metadata trailers inside code"] += sum(i < end for i in at)
        for m in verify.TRAILER.finditer(code):
            c["masked by verify.py"] += 1
            c["masked by verify.py inside code"] += m.start() < end
            c["masked by verify.py, not a whole CBOR trailer"] += int.from_bytes(m[0][-2:], "big") != len(m[0]) - 2
        c["metadata hashes left by verify.py"] += len(re.findall(rb"dipfsX\x22|ebzzr[01]X\x20", verify.normalize(db["object"])))
        found = deploy_time_values(db, code, end, c)
        r = liftcheck.check(db, debug=True)
        if found:
            c["verdicts changed by treating deploy-time values as unknown"] += bool(r["issues"]) != bool(liftcheck.check(db, unknown=found)["issues"])
        key = (project, src, name)
        if not r["issues"]: stacks[key] = stack(r)
        limit, liftcheck.MAX_CTX = liftcheck.MAX_CTX, MAX_SHAPES
        b = liftcheck.check({**db, "functionDebugData": {}})
        liftcheck.MAX_CTX = limit
        blind[key] = b["blocks"], b["block_copies"], "X_context_blowup" in b["issues"]
    return c, stacks, blind


def comment(build_info):
    """Compile twice, the second time with a comment appended to every source: which bytes of the runtime code move?"""
    d = json.load(open(build_info)); inp = {k: d["input"][k] for k in ("language", "sources", "settings")}
    inp["settings"]["outputSelection"] = {"*": {"*": ["evm.bytecode.object", "evm.deployedBytecode.object"]}}

    def compile_():
        p = subprocess.run(["prlimit", f"--as={MEM_LIMIT}", "--stack=unlimited", "--", solc(d["solcVersion"]), "--standard-json",
                            *solc_flags(d["input"])], input=json.dumps(inp), capture_output=True, text=True, timeout=3600, check=True)
        return json.loads(p.stdout)
    a = compile_()
    for s in inp["sources"].values(): s["content"] += "\n// probe\n"
    b = compile_()
    known = trailers(a); c = collections.Counter()
    for src, name, db in runtime_objects(a):
        x, y = raw(db["object"]), raw(b["contracts"][src][name]["evm"]["deployedBytecode"]["object"])
        masked = {j for t in known for i in positions(x, t) for j in range(i, i + len(t))}
        if x == y: c["identical"] += 1
        elif len(x) == len(y) and all(p == q or j in masked for j, (p, q) in enumerate(zip(x, y))): c["only metadata trailers differ"] += 1
        else: c["OTHER BYTES DIFFER"] += 1
    return c


def liftability():
    """Totals of analyze.py's verdicts, creation code included."""
    objects = {(f, k): r for f in glob.glob(os.path.join(OUT, "*", "lift.json")) for k, r in json.load(open(f))["objects"].items()}
    ok = [r for r in objects.values() if "crash" not in r]
    runtime = [r for (_, k), r in objects.items() if k.endswith(":runtime") and "crash" not in r]
    blocks, copies = sum(r["blocks"] for r in runtime), sum(r["block_copies"] for r in runtime)
    print(f"Liftability: {len(objects)} objects, {len(objects) - sum(not r['issues'] for r in ok)} rejected; runtime blocks {blocks}, "
          f"copies {copies} (x{copies / blocks:.2f}); at most {max(r['max_shapes_per_block'] for r in ok)} shapes for one block; "
          f"{sum(r['unreached_blocks'] for r in ok)} blocks never reached")


def main():
    liftability()
    counters = collections.Counter(); stacks = {}; blind = {}
    files = glob.glob(os.path.join(OUT, "*", "solc", "*.json"))
    files.sort(key=os.path.getsize, reverse=True)       # the largest take minutes: start them first
    with Pool(workers(2)) as pool: results = dict(zip(files, pool.map(measure, files, chunksize=1)))
    for f in sorted(files):     # a contract compiled several times: the last file wins, as in analyze.py
        c, s, b = results[f]
        counters.update(c); stacks |= s; blind |= b
    print("Deploy-time values and metadata (every compilation of a contract counts)")
    for k, n in sorted(counters.items()): print(f"  {k:62s}{n}")
    depths = [s[3] for s in stacks.values() if s[3] is not None]
    guarded, live = sum(s[1] for s in stacks.values()), sum(s[2] for s in stacks.values())
    print(f"Stack depth: accepted runtime contracts {len(stacks)}, with recursion {sum(s[0] for s in stacks.values())}, functions "
          f"guarded {guarded} of {live} ({100 * guarded / live:.1f}%), deepest without recursion {max(depths)} slots")
    blocks = sum(b[0] for b in blind.values()); copies = sum(b[1] for b in blind.values()); over = sum(b[2] for b in blind.values())
    print(f"Without functionDebugData: copies x{copies / blocks:.2f}; {over} of {len(blind)} runtime objects "
          f"({100 * over / len(blind):.1f}%) exceed {MAX_SHAPES} shapes")
    builds = [bi for n in COMMENT_PROJECTS for bi in sorted(glob.glob(os.path.join(OUT, n, "build-info", "*.json")))]
    with ThreadPoolExecutor(workers(2 * JOB_GB)) as ex: moved = sum(ex.map(comment, builds), collections.Counter())
    print(f"Comment added to every source, {len(builds)} builds: {dict(moved)}")


if __name__ == "__main__":
    main()
