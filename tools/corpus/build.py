#!/usr/bin/env python3
"""Build every fetched corpus project via-IR with forge, keeping build-info (full solc input + output).

usage: build.py <variant> [name ...]
  variant = ir       force the via-IR pipeline
            project  the project's own pipeline choice (via_ir from its config)
  both variants force the optimizer on (deployed code is optimized) and keep the project's runs.
Per project: corpus/out/<variant>/<name>/{build-info,artifacts,cache,build.json}, log corpus/logs/build/<variant>/<name>.log.
Forge resolves the project's solc version, remappings and dependencies; we force --via-ir --optimize
(the project's optimizer_runs is kept) and skip test/script files. The build-info's recorded solc input is
then replayed by recompile.py to obtain outputs forge does not pass through (functionDebugData).
"""
import json, os, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from common import CORPUS, ENV, FORGE, projects

SKIP = ["test", "script", "*/test/*", "*/tests/*", "*/mock/*", "*/mocks/*", "*Mock*", "*/script/*", "*/scripts/*", "*/harness/*", "*Harness*"]
TIMEOUT_S = 3600
MEM_LIMIT = 32 * 1024**3          # address-space cap per process (forge and every solc it spawns)
PARALLEL = 3


def build(p, VARIANT):
    name = p["name"]
    proj = os.path.join(CORPUS, "src", name, p.get("root", ""))
    out = os.path.join(CORPUS, "out", VARIANT, name)
    shutil.rmtree(out, ignore_errors=True); os.makedirs(out)
    cmd = ["prlimit", f"--as={MEM_LIMIT}", "--stack=unlimited", "--",
           FORGE, "build", "--offline", "--root", proj, "--optimize",
           "--skip", *SKIP,
           "--build-info", "--build-info-path", os.path.join(out, "build-info"),
           "--out", os.path.join(out, "artifacts"), "--cache-path", os.path.join(out, "cache"),
           "--json"]
    if VARIANT == "ir": cmd.insert(cmd.index("--optimize"), "--via-ir")
    if p.get("layout") == "hardhat": cmd.insert(cmd.index("--optimize"), "--hardhat")
    if p.get("root"):   # monorepo: JS deps are usually hoisted to the repository's top-level node_modules
        top = os.path.join(CORPUS, "src", name)
        libs = [d for d in (os.path.join(proj, "lib"), os.path.join(proj, "node_modules"), os.path.join(top, "node_modules"), os.path.join(top, "lib")) if os.path.isdir(d)]
        for d in libs: cmd[cmd.index("--optimize"):cmd.index("--optimize")] = ["--lib-paths", d]
    top_src = os.path.join(CORPUS, "src", name)
    cmd += [a.replace("{src}", top_src) for a in p.get("forge_args", [])]
    env = {**ENV, **p.get("env", {})}
    res = {"cmd": " ".join(cmd[4:]), "env": p.get("env", {})}
    if not os.path.isdir(proj):
        res["status"] = "missing-source"
    else:
        t = time.time()
        logp = os.path.join(CORPUS, "logs", "build", VARIANT, name + ".log")
        with open(logp, "w") as log:
            try:
                rc = subprocess.run(cmd, cwd=proj, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=TIMEOUT_S).returncode
                res["status"] = f"rc={rc}" if rc else "ok"
            except subprocess.TimeoutExpired:
                res["status"] = "timeout"
        # `forge build --json` exits 0 even on compile errors: read the compiler errors from its JSON output
        text = open(logp, errors="replace").read(); errs = []
        i = text.find("{")
        while i >= 0:
            try:
                obj, _ = json.JSONDecoder().raw_decode(text[i:])
                if isinstance(obj, dict) and "errors" in obj:
                    errs = [e for e in obj["errors"] if e.get("severity") == "error"]; break
            except ValueError:
                pass
            i = text.find("{", i + 1)
        if errs:
            res["status"] = "compile-error"; res["first_error"] = errs[0].get("formattedMessage", errs[0].get("message", ""))[:400]
        bi_dir = os.path.join(out, "build-info")
        if res["status"] == "ok" and not (os.path.isdir(bi_dir) and os.listdir(bi_dir)):
            res["status"] = "no-build-info"
        res["seconds"] = round(time.time() - t, 1)
    json.dump(res, open(os.path.join(out, "build.json"), "w"), indent=2)
    return name, res


def main(args):
    variant, names = args[0], args[1:]
    os.makedirs(os.path.join(CORPUS, "logs", "build", variant), exist_ok=True)
    with ThreadPoolExecutor(PARALLEL) as ex:
        for name, res in ex.map(lambda p: build(p, variant), projects(names)):
            print(f"{variant:8s}{name:32s} {res['status']:14s} {res.get('seconds', '')}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
