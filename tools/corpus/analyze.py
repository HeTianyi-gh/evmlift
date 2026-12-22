#!/usr/bin/env python3
"""Run liftcheck over every project-owned contract of each project (solc outputs from recompile.py).

usage: analyze.py <variant> [name ...]
Reads corpus/out/<variant>/<name>/solc/*.json (recompile.py output), writes .../lift.json.
"""
import glob, json, os, sys
import liftcheck
from common import CORPUS, projects

EXCLUDE_DIRS = ("lib/", "node_modules/", "dependencies/", "test/", "tests/", "script/", "scripts/", "forge-std/")
EXCLUDE_PARTS = ("/test/", "/tests/", "/mock/", "/mocks/", "/Mock", "/harness", "/Harness", ".t.sol", ".s.sol", "/script/")


def owned(path):
    """Project's own source: inside the project root, not a dependency directory, not tests/mocks/scripts."""
    p = path.replace("\\", "/")
    if p.startswith(("/", "../")) or "/node_modules/" in "/" + p or "/dependencies/" in "/" + p:
        return False
    return not p.startswith(EXCLUDE_DIRS) and not any(x in "/" + p for x in EXCLUDE_PARTS)


def main(args):
    VARIANT, names = args[0], args[1:]
    for p in projects(names):
        name = p["name"]; out = os.path.join(CORPUS, "out", VARIANT, name)
        if not os.path.isdir(os.path.join(out, "solc")): continue
        results = {}; versions = set()
        for so in sorted(glob.glob(os.path.join(out, "solc", "*.json"))):
            d = json.load(open(so))
            versions.add(d.get("_solcVersion", "?"))
            bi = os.path.join(out, "build-info", os.path.basename(so))
            via_ir = bool(json.load(open(bi))["input"]["settings"].get("viaIR")) if os.path.exists(bi) else None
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
                        r["via_ir"] = via_ir
                        results[f"{path}:{cname}:{kind}"] = r
        json.dump({"solc": sorted(versions), "objects": results}, open(os.path.join(out, "lift.json"), "w"), indent=1)
        n = len(results); bad = {k: v for k, v in results.items() if v.get("issues") or v.get("crash")}
        rt = [v for k, v in results.items() if k.endswith(":runtime") and "blocks" in v]
        blocks = sum(v["blocks"] for v in rt); copies = sum(v["block_copies"] for v in rt)
        print(f"{name:32s} solc={','.join(sorted(versions)) or '-':22s} objects={n:4d} with_issues={len(bad):3d} "
              f"runtime_blocks={blocks:7d} copies=x{copies / max(1, blocks):.2f}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
