#!/usr/bin/env python3
"""Check out every corpus project at the commit in corpus/lock.json, with submodules and JS dependencies.

usage: fetch.py [--update] [name ...]
--update moves to the newest commit of the project's `ref` instead and rewrites corpus/lock.json.
JS install scripts are never run.
"""
import json, os, shutil, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from common import CORPUS, ENV, FORGE, PINS, projects

SRC = os.path.join(CORPUS, "src")
LOGS = os.path.join(CORPUS, "logs", "fetch")
LOCK = os.path.join(CORPUS, "lock.json")
NPX = ["npx", "--yes"]
NPM, YARN, PNPM = (NPX + [f"{t}@{PINS[t]}"] for t in ("npm", "yarn", "pnpm"))
NPM_FLAGS = ["--ignore-scripts", "--no-audit", "--no-fund", "--allow-git=all"]
# without a usable lockfile, resolve versions as of a fixed date so the result does not drift
NPM_DATED = NPM + ["install", *NPM_FLAGS, "--legacy-peer-deps", f"--before={PINS['npm_before']}"]


def run(cmd, cwd, log, timeout):
    log.write(f"$ {' '.join(cmd)}  (cwd={cwd})\n"); log.flush()
    p = subprocess.run(cmd, cwd=cwd, stdout=log, stderr=subprocess.STDOUT, timeout=timeout, env=ENV)
    return p.returncode


def js_install(top, log):
    has = lambda f: os.path.exists(os.path.join(top, f))
    if has("pnpm-lock.yaml"): cmd = PNPM + ["install", "--ignore-scripts", "--frozen-lockfile"]
    elif has("yarn.lock") and has(".yarnrc.yml"): cmd = YARN + ["install", "--mode=skip-build"]
    elif has("yarn.lock"): cmd = YARN + ["install", "--ignore-scripts", "--frozen-lockfile", "--ignore-engines"]
    elif has("package-lock.json"): cmd = NPM + ["ci", *NPM_FLAGS]
    else: cmd = NPM_DATED
    rc = run(cmd, top, log, 1800)
    if rc != 0 and has("pnpm-lock.yaml"): rc = run(NPM_DATED, top, log, 1800)     # pnpm rejects some older lockfiles
    return rc


def checkout(p, commit, dst, log):
    url = f"https://github.com/{p['repo']}.git"
    steps = [["git", "init", "-q", dst],
             ["git", "-C", dst, "fetch", "--depth", "1", url, commit or p.get("ref") or "HEAD"],
             ["git", "-C", dst, "checkout", "-q", "--detach", "FETCH_HEAD"],
             # submodules with relative URLs resolve against origin
             ["git", "-C", dst, "remote", "add", "origin", url],
             ["git", "-C", dst, "submodule", "update", "--init", "--recursive", "--depth", "1", "-j", "8"]]
    for cmd in steps:
        rc = run(cmd, SRC, log, 1800)
        if rc != 0: raise RuntimeError(f"{' '.join(cmd[:5])}: rc={rc}")


def git(dst, *args):
    return subprocess.run(["git", "-C", dst, *args], capture_output=True, text=True, env=ENV).stdout.strip()


def fetch(p, commit):
    """Returns (name, lock entry, warnings). `commit` None means newest."""
    name = p["name"]; dst = os.path.join(SRC, name); warn = []
    done = os.path.join(dst, ".git", "corpus-fetched")
    with open(os.path.join(LOGS, name + ".log"), "w") as log:
        if not (os.path.exists(done) and commit and git(dst, "rev-parse", "HEAD") == commit):
            shutil.rmtree(dst, ignore_errors=True)
            checkout(p, commit, dst, log)
            proj = os.path.join(dst, p.get("root", ""))
            locks = ("pnpm-lock.yaml", "yarn.lock", "package-lock.json", "bun.lock")
            js_dir = proj if any(os.path.exists(os.path.join(proj, l)) for l in locks) else dst
            if p.get("js", p.get("layout") == "hardhat") and os.path.exists(os.path.join(js_dir, "package.json")):
                if (rc := js_install(js_dir, log)) != 0: warn.append(f"js install rc={rc}")
            if p.get("soldeer") and (rc := run([FORGE, "soldeer", "install"], proj, log, 1800)) != 0:
                warn.append(f"soldeer rc={rc}")
            open(done, "w").close()
    return name, {"repo": p["repo"], "ref": p.get("ref"), "commit": git(dst, "rev-parse", "HEAD"),
                  "commit_date": git(dst, "log", "-1", "--format=%cs")}, warn


def main(args):
    update = "--update" in args
    ps = projects([a for a in args if a != "--update"])
    os.makedirs(SRC, exist_ok=True); os.makedirs(LOGS, exist_ok=True)
    lock = json.load(open(LOCK)); failed = []

    def one(p):
        try: return fetch(p, None if update else lock[p["name"]]["commit"])
        except (RuntimeError, subprocess.TimeoutExpired) as e: return p["name"], None, [str(e)]

    with ThreadPoolExecutor(8) as ex:
        for name, entry, warn in ex.map(one, ps):
            if entry is None: failed.append(name)
            elif update: lock[name] = entry
            print(f"{name:32s} {entry['commit'][:10] if entry else 'FAILED'} {'; '.join(warn)}", flush=True)
    if update:
        with open(LOCK, "w") as f: f.write(json.dumps(dict(sorted(lock.items())), indent=2) + "\n")
    if failed: raise SystemExit(f"fetch failed: {', '.join(failed)} (see corpus/logs/fetch)")


if __name__ == "__main__":
    main(sys.argv[1:])
