#!/usr/bin/env python3
"""Re-run solc on forge's recorded input (build-info) with only the output selection changed,
for project-owned sources. Same solc binary, same settings, same sources => same bytecode as forge.

usage: recompile.py [name ...]
Output: corpus/out/ir/<name>/solc/<build-info-id>.json (solc standard-JSON output).
"""
import glob, json, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from analyze import owned
from common import CORPUS, OUT, projects, solc as solc_path, workers

SELECT = [f"evm.{k}.{f}" for k in ("bytecode", "deployedBytecode") for f in ("object", "sourceMap", "functionDebugData")] + \
         ["evm.deployedBytecode.immutableReferences", "evm.deployedBytecode.linkReferences", "evm.methodIdentifiers"]
MEM_LIMIT = 32 * 1024**3
JOB_GB = 3                      # planned memory per solc


def solc_flags(inp):
    """Forge's own input keys (basePath, includePaths, allowPaths) as solc CLI flags, as forge does."""
    flags = []
    if inp.get("basePath"): flags += ["--base-path", inp["basePath"]]
    for ip in inp.get("includePaths", []) or []: flags += ["--include-path", ip]
    if inp.get("allowPaths"): flags += ["--allow-paths", ",".join(inp["allowPaths"])]
    return flags


def one(bi_path):
    d = json.load(open(bi_path)); ver = d["solcVersion"]
    solc = solc_path(ver)
    inp = {k: d["input"][k] for k in ("language", "sources", "settings")}
    base = d["input"].get("basePath")
    orig_sources = inp["sources"]
    flags = solc_flags(d["input"])
    files = [f for f in inp["sources"] if owned(f)]
    if not files: return bi_path, "no-owned-sources"
    inp["settings"]["outputSelection"] = {f: {"*": SELECT} for f in files}
    out = os.path.join(os.path.dirname(os.path.dirname(bi_path)), "solc", d["id"] + ".json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    # forge's build-info keeps some sources outside the root as absolute keys while imports may name them relative to
    # basePath (seen in balancer-v3), or the other way round (layerzero-v2): try as recorded, then with relative keys.
    attempts = [orig_sources]
    if base:
        attempts.append({(os.path.relpath(k, base) if os.path.isabs(k) else k): v for k, v in orig_sources.items()})
    for sources in attempts:
        inp["sources"] = sources
        try:
            p = subprocess.run(["prlimit", f"--as={MEM_LIMIT}", "--stack=unlimited", "--", solc, "--standard-json", *flags], input=json.dumps(inp),
                               capture_output=True, text=True, timeout=3600)
        except subprocess.TimeoutExpired:
            return bi_path, "timeout"
        if p.returncode != 0 or not p.stdout.strip():
            return bi_path, f"solc rc={p.returncode} {p.stderr[-200:]}"
        res = json.loads(p.stdout); res["_solcVersion"] = ver
        errs = [e["formattedMessage"][:200] for e in res.get("errors", []) if e["severity"] == "error"]
        if not (errs and "not found" in errs[0]): break
    json.dump(res, open(out, "w"))
    return bi_path, ("errors: " + errs[0]) if errs else "ok"


def main(names):
    jobs = [bi for p in projects(names) for bi in sorted(glob.glob(os.path.join(OUT, p["name"], "build-info", "*.json")))]
    with ThreadPoolExecutor(workers(JOB_GB)) as ex:
        for bi, st in ex.map(one, jobs):
            print(f"{os.path.relpath(bi, CORPUS):90s} {st}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
