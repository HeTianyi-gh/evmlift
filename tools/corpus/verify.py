#!/usr/bin/env python3
"""Fingerprint the runtime code of every project-owned contract and compare with corpus/expected.json.

usage: verify.py [--update] [name ...]
Library placeholders and solc's metadata trailers are zeroed first: the metadata hash covers absolute paths, so it
differs between machines although the program does not.
"""
import glob, hashlib, json, os, re, sys
from common import CORPUS, VARIANTS, projects

EXPECTED = os.path.join(CORPUS, "expected.json")
# CBOR map whose first key is "ipfs" or "bzzr1", or "solc"/"experimental" alone, up to its two length bytes
TRAILER = re.compile(rb"[\xa1-\xa4](?:dipfsX\x22.{34}|ebzzr1X\x20.{32})(?:lexperimental\xf5)?(?:dsolcC.{3}|dsolcx.[\x20-\x7e]+?)?\x00.", re.S)


def normalize(obj):
    code = bytes.fromhex(re.sub(r"__.{36}__", "0" * 40, obj))
    return TRAILER.sub(lambda m: bytes(len(m[0])), code)


def fingerprint(variant, name):
    seen = set()
    for f in glob.glob(os.path.join(CORPUS, "out", variant, name, "solc", "*.json")):
        for path, cs in json.load(open(f)).get("contracts", {}).items():
            for cname, c in cs.items():
                obj = c.get("evm", {}).get("deployedBytecode", {}).get("object")
                if obj: seen.add(f"{path}:{cname}:{hashlib.sha256(normalize(obj)).hexdigest()}")
    if not seen: return None
    return {"contracts": len({s.rsplit(":", 1)[0] for s in seen}), "sha256": hashlib.sha256("\n".join(sorted(seen)).encode()).hexdigest()}


def main(args):
    update = "--update" in args
    names = [p["name"] for p in projects([a for a in args if a != "--update"])]
    expected = json.load(open(EXPECTED)) if os.path.exists(EXPECTED) else {}
    bad = []
    for name in names:
        got = {v: fingerprint(v, name) for v in VARIANTS}
        if update: expected[name] = got
        elif got != expected.get(name):
            bad.append(name); print(f"{name}: MISMATCH\n  expected {expected.get(name)}\n  got      {got}")
    if update:
        with open(EXPECTED, "w") as f: f.write(json.dumps(dict(sorted(expected.items())), indent=1) + "\n")
    print(f"{len(names) - len(bad)} of {len(names)} projects {'recorded' if update else 'match'}")
    if bad: raise SystemExit(1)


if __name__ == "__main__":
    main(sys.argv[1:])
