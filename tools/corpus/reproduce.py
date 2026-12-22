#!/usr/bin/env python3
"""Reproduce the corpus from its pins, then check the result against corpus/expected.json.

usage: python3 tools/corpus/reproduce.py [name ...]
"""
import platform, shutil, sys
import analyze, build, fetch, recompile, toolchain, verify
from common import PINS, VARIANTS


def main(names):
    host = f"{platform.system().lower()}-{platform.machine()}"
    if host != PINS["platform"]: raise SystemExit(f"needs {PINS['platform']}, this is {host}")
    missing = [t for t in ("git", "npx", "prlimit") if not shutil.which(t)]
    if missing: raise SystemExit(f"please install: {', '.join(missing)}")
    toolchain.main()
    fetch.main(names)
    for v in VARIANTS:
        for step in (build, recompile, analyze): step.main([v, *names])
    verify.main(names)


if __name__ == "__main__":
    main(sys.argv[1:])
