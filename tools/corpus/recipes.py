#!/usr/bin/env python3
"""Make and check recipes (corpus/recipes): how to compile contracts as they are deployed on Ethereum mainnet.

usage: recipes.py <project> <address> ...    add deployed contracts of a project
       recipes.py --check [file ...]         make recipes again from their sources and compare; by default all

The bytecode comes from an RPC node ($RPC_URL to choose one), the compiler input from Sourcify. An address is accepted
only if compiling that input gives its bytecode, by the rule of `bind`, and the result can be lifted.
"""
import glob, hashlib, json, os, re, subprocess, sys, threading, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor
from common import CORPUS, PINS, projects, solc, workers
from liftcheck import check
from recompile import JOB_GB, MEM_LIMIT, SELECT
from toolchain import install_solc

RECIPES = os.path.join(CORPUS, "recipes")
RPC = os.environ.get("RPC_URL", "https://eth.drpc.org")
SOURCIFY = "https://sourcify.dev/server/v2/contract/1/"
NETWORK = threading.Semaphore(4)     # these public services answer more with HTTP 429
SOURCE_HASH = re.compile(rb"(?:dipfsX\x22\x12\x20|ebzzr1X\x20)(.{32})", re.S)
SOLC_VERSION = re.compile(rb"dsolcC(...)", re.S)


class Reject(Exception): pass


def http(url, body=None):
    req = urllib.request.Request(url, data=body and json.dumps(body).encode(),
                                 headers={"User-Agent": "corpus-fetch/1.0", "Content-Type": "application/json"})
    for i in range(7):
        try:
            with NETWORK: return json.load(urllib.request.urlopen(req, timeout=60))
        except urllib.error.HTTPError as e:
            if e.code == 404: raise Reject("not verified on Sourcify")
            err = e
        except (OSError, ValueError) as e: err = e
        time.sleep(2 ** i)
    raise Reject(f"network: {err}")


def deployed_code(address):
    r = http(RPC, {"jsonrpc": "2.0", "id": 1, "method": "eth_getCode", "params": [address, "latest"]})
    code = bytes.fromhex(r.get("result", "0x")[2:])
    if not code: raise Reject(f"no code: {r}")
    return code


def compile_input(address, code):
    """Name, solc version, digest of the compiler input, and what solc says about the contract."""
    d = http(f"{SOURCIFY}{address}?fields=compilation,stdJsonInput"); c = d["compilation"]
    if c["language"] != "Solidity" or not c["compilerSettings"].get("viaIR"): raise Reject("not Solidity via-IR")
    # Sourcify can name another compiler than the one that made this deployment; the metadata at the end is right
    named = SOLC_VERSION.findall(code)
    version = ".".join(map(str, named[-1])) if named else c["compilerVersion"].split("+")[0]
    if version not in PINS["solc"]: raise Reject(f"solc {version} is not in toolchain.json")
    install_solc((version, PINS["solc"][version]))
    digest = hashlib.sha256(json.dumps(d["stdJsonInput"], sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    path, name = c["fullyQualifiedName"].rsplit(":", 1)
    inp = {k: d["stdJsonInput"][k] for k in ("language", "sources", "settings")}
    inp["settings"].pop("compilationTarget", None)
    inp["settings"]["outputSelection"] = {path: {name: SELECT}}
    p = subprocess.run(["prlimit", f"--as={MEM_LIMIT}", "--stack=unlimited", "--", solc(version), "--standard-json"],
                       input=json.dumps(inp), capture_output=True, text=True)
    if p.returncode: raise Reject(f"solc: rc={p.returncode} {p.stderr[-200:]}")
    out = json.loads(p.stdout)
    errors = [e["formattedMessage"] for e in out.get("errors", []) if e["severity"] == "error"]
    if errors: raise Reject(f"solc: {errors[0][:200]}")
    return f"{path}:{name}", version, digest, out["contracts"][path][name]["evm"]["deployedBytecode"]


def disagreement(ours, values, theirs):
    """Why `bind` would refuse `theirs` for a program compiled to `ours`, or None."""
    if len(ours) != len(theirs): return f"length {len(ours)}, deployed {len(theirs)}"
    if any(len({theirs[s:s + n] for s, n in sites}) > 1 for sites in values): return "a deploy-time value differs between its sites"
    a = bytearray(ours); b = bytearray(theirs)
    for s, n in [site for sites in values for site in sites] + [(m.start(1), 32) for m in SOURCE_HASH.finditer(ours)]:
        a[s:s + n] = b[s:s + n] = bytes(n)
    return None if a == b else f"code differs at {next(i for i in range(len(a)) if a[i] != b[i])}"


def make(project, address):
    code = deployed_code(address)
    name, version, digest, evm = compile_input(address, code)
    refs = list((evm.get("immutableReferences") or {}).values())
    refs += [r for libraries in (evm.get("linkReferences") or {}).values() for r in libraries.values()]
    values = sorted([[r["start"], r["length"]] for r in sites] for sites in refs)
    ours = bytes.fromhex(re.sub(r"__.{36}__", "0" * 40, evm["object"]))
    if why := disagreement(ours, values, code): raise Reject(why)
    if issues := check(evm, unknown={s for sites in values for s, _ in sites})["issues"]: raise Reject(f"not liftable: {issues}")
    functions = sorted([f["entryPoint"], f["parameterSlots"], f["returnSlots"]]
                       for f in evm["functionDebugData"].values() if f.get("entryPoint") is not None)
    return {"project": project, "contract": name, "solc": version, "input": digest, "addresses": [address],
            "functions": functions, "values": values, "code": "0x" + code.hex()}


def same_program(a, b):
    return a["functions"] == b["functions"] and a["values"] == b["values"] and \
        not disagreement(bytes.fromhex(a["code"][2:]), a["values"], bytes.fromhex(b["code"][2:]))


def load(files=()):
    return {f: json.load(open(f)) for f in files or sorted(glob.glob(os.path.join(RECIPES, "*.json")))}


def save(file, recipe):
    with open(file, "w") as f: f.write("{\n" + ",\n".join(f" {json.dumps(k)}: {json.dumps(v)}" for k, v in recipe.items()) + "\n}\n")


def attempt(f, *args):
    try: return f(*args), None
    except Reject as e: return None, str(e)


def add(wanted):
    """`wanted`: (project, address) pairs. The first address of a new program names its recipe."""
    os.makedirs(RECIPES, exist_ok=True)
    recipes = load(); known = {a for r in recipes.values() for a in r["addresses"]}
    wanted = [(p, a.lower()) for p, a in wanted if a.lower() not in known]
    projects({p for p, _ in wanted})
    rejected = 0
    with ThreadPoolExecutor(workers(JOB_GB)) as ex:
        for (_, address), (new, why) in zip(wanted, ex.map(lambda w: attempt(make, *w), wanted)):
            if why: rejected += 1; print(address, why, flush=True); continue
            file = next((f for f, r in recipes.items() if same_program(r, new)), None)
            if file: recipes[file]["addresses"].append(address)
            else: file = os.path.join(RECIPES, address + ".json"); recipes[file] = new
            save(file, recipes[file]); print(address, "->", os.path.basename(file), new["contract"], flush=True)
    print(f"{len(wanted) - rejected} of {len(wanted)} addresses added, {len(recipes)} recipes")
    return rejected


def verify(recipe):
    first = recipe["addresses"][0]; again = make(recipe["project"], first)
    for k in recipe:
        if k != "addresses" and recipe[k] != again[k]: raise Reject(f"{k} differs")
    for a in recipe["addresses"][1:]:
        if why := disagreement(bytes.fromhex(recipe["code"][2:]), recipe["values"], deployed_code(a)): raise Reject(f"{a}: {why}")


def recheck(files):
    recipes = load(files); bad = 0
    with ThreadPoolExecutor(workers(JOB_GB)) as ex:
        for f, (_, why) in zip(recipes, ex.map(lambda r: attempt(verify, r), recipes.values())):
            if why: bad += 1; print(os.path.basename(f), why, flush=True)
    print(f"{len(recipes) - bad} of {len(recipes)} recipes match")
    return bad


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[:1] == ["--check"]: failed = recheck(args[1:])
    elif len(args) > 1: failed = add([(args[0], a) for a in args[1:]])
    else: raise SystemExit(__doc__)
    raise SystemExit(bool(failed))
