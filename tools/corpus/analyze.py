#!/usr/bin/env python3
"""Run liftcheck over every project-owned contract of each project (solc outputs from recompile.py).

usage: analyze.py [name ...]
Reads corpus/out/ir/<name>/solc/*.json (recompile.py output), writes .../lift.json.
"""
import glob, json, os, sys
from multiprocessing import Pool
import liftcheck
from common import OUT, projects, workers

EXCLUDE_DIRS = ("lib/", "node_modules/", "dependencies/", "test/", "tests/", "script/", "scripts/", "forge-std/")
EXCLUDE_PARTS = ("/test/", "/tests/", "/mock/", "/mocks/", "/Mock", "/harness", "/Harness", ".t.sol", ".s.sol", "/script/")


def owned(path):
    """Project's own source: inside the project root, not a dependency directory, not tests/mocks/scripts."""
    p = path.replace("\\", "/")
    if p.startswith(("/", "../")) or "/node_modules/" in "/" + p or "/dependencies/" in "/" + p:
        return False
    return not p.startswith(EXCLUDE_DIRS) and not any(x in "/" + p for x in EXCLUDE_PARTS)


def analyze(name):
    out = os.path.join(OUT, name)
    if not os.path.isdir(os.path.join(out, "solc")): return None
    results = {}; versions = set()
    for so in sorted(glob.glob(os.path.join(out, "solc", "*.json"))):
        d = json.load(open(so))
        versions.add(d.get("_solcVersion", "?"))
        for path, cs in d.get("contracts", {}).items():
            if not owned(path): continue
            for cname, c in cs.items():
                for kind, key in (("runtime", "deployedBytecode"), ("creation", "bytecode")):
                    evm = c.get("evm", {}).get(key, {})
                    if not evm.get("object") or not evm.get("sourceMap"): continue
                    try:
                        r = liftcheck.check(evm)
                    except Exception as e:      # analysis bug: record, never hide
                        r = {"crash": repr(e)}
                    results[f"{path}:{cname}:{kind}"] = r
    json.dump({"solc": sorted(versions), "objects": results}, open(os.path.join(out, "lift.json"), "w"), indent=1)
    n = len(results); bad = {k: v for k, v in results.items() if v.get("issues") or v.get("crash")}
    rt = [v for k, v in results.items() if k.endswith(":runtime") and "blocks" in v]
    blocks = sum(v["blocks"] for v in rt); copies = sum(v["block_copies"] for v in rt)
    return (f"{name:32s} solc={','.join(sorted(versions)) or '-':22s} objects={n:4d} with_issues={len(bad):3d} "
            f"runtime_blocks={blocks:7d} copies=x{copies / max(1, blocks):.2f}")


def main(names):
    with Pool(workers(2)) as pool:
        for line in pool.imap(analyze, [p["name"] for p in projects(names)]):
            if line: print(line, flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
