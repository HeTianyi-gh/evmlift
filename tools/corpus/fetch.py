#!/usr/bin/env python3
"""Check out every corpus project at its commit in corpus/projects.toml, with submodules and JS dependencies.

usage: fetch.py [--update] [name ...]
--update moves to the newest commit of the project's `ref` instead and writes it to corpus/projects.toml.
JS install scripts are never run.
"""
import json, os, re, shutil, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from common import CORPUS, ENV, FORGE, PINS, TOOLS, projects

SRC = os.path.join(CORPUS, "contracts")
LOGS = os.path.join(CORPUS, "logs", "fetch")
MANIFEST = os.path.join(CORPUS, "projects.toml")
NPX = ["npx", "--yes"]
NPM, YARN, PNPM = (NPX + [f"{t}@{PINS[t]}"] for t in ("npm", "yarn", "pnpm"))
NPM_FLAGS = ["--ignore-scripts", "--no-audit", "--no-fund"]
# yarn 1 corrupts its shared cache when several of them run at once
YARN_FLAGS = ["--mutex", f"file:{os.path.join(TOOLS, 'yarn-mutex')}"]
# without a usable lockfile, resolve versions as of a fixed date so the result does not drift
NPM_DATED = NPM + ["install", *NPM_FLAGS, "--legacy-peer-deps", f"--before={PINS['npm_before']}"]


def run(cmd, cwd, log, timeout):
    log.write(f"$ {' '.join(cmd)}  (cwd={cwd})\n"); log.flush()
    p = subprocess.run(cmd, cwd=cwd, stdout=log, stderr=subprocess.STDOUT, timeout=timeout, env=ENV)
    return p.returncode


def problem(p, what, log):
    if not p.get("broken"): raise RuntimeError(what)
    log.write(f"ignored, known to be broken upstream: {what}\n")


def js_install(p, top, log):
    has = lambda f: os.path.exists(os.path.join(top, f))
    if p.get("js") == "npm": cmd = NPM_DATED
    elif has("pnpm-lock.yaml"): cmd = PNPM + ["install", "--ignore-scripts", "--frozen-lockfile"]
    elif has("yarn.lock") and has(".yarnrc.yml"):
        # yarn 2+ is a different program from the npm package `yarn`, which only finds it when corepack happens to be installed
        version = json.load(open(os.path.join(top, "package.json")))["packageManager"].split("@")[1].split("+")[0]
        cmd = NPX + [f"@yarnpkg/cli-dist@{version}", "install", "--mode=skip-build", "--immutable"]
    elif has("yarn.lock"): cmd = YARN + ["install", "--ignore-scripts", "--frozen-lockfile", "--ignore-engines", *YARN_FLAGS]
    elif has("package-lock.json"): cmd = NPM + ["ci", *NPM_FLAGS]
    else: cmd = NPM_DATED
    return run(cmd, top, log, 1800)


def checkout(p, commit, dst, log):
    url = f"https://github.com/{p['repo']}.git"
    steps = [["git", "init", "-q", dst],
             ["git", "-C", dst, "fetch", "--depth", "1", url, commit or p.get("ref") or "HEAD"],
             ["git", "-C", dst, "checkout", "-q", "--detach", "FETCH_HEAD"],
             # submodules with relative URLs resolve against origin
             ["git", "-C", dst, "remote", "add", "origin", url],
             ["git", "-C", dst, "submodule", "update", "--init", "--recursive", "--depth", "1", "-j", "8"]]
    for cmd in steps:
        # GitHub drops a connection now and then when many submodules are fetched at once
        if all(run(cmd, SRC, log, 1800) for _ in range(3)): problem(p, f"{' '.join(cmd[3:5])} failed", log)


def git(dst, *args):
    return subprocess.run(["git", "-C", dst, *args], capture_output=True, text=True, env=ENV).stdout.strip()


def fetch(p, commit):
    """Returns (name, commit). `commit` None means newest."""
    name = p["name"]; dst = os.path.join(SRC, name)
    done = os.path.join(dst, ".git", "corpus-fetched")
    with open(os.path.join(LOGS, name + ".log"), "w") as log:
        if not (os.path.exists(done) and commit and git(dst, "rev-parse", "HEAD") == commit):
            shutil.rmtree(dst, ignore_errors=True)
            checkout(p, commit, dst, log)
            proj = os.path.join(dst, p.get("root", ""))
            locks = ("pnpm-lock.yaml", "yarn.lock", "package-lock.json", "bun.lock")
            js_dir = proj if any(os.path.exists(os.path.join(proj, l)) for l in locks) else dst
            if p.get("js", p.get("layout") == "hardhat") and os.path.exists(os.path.join(js_dir, "package.json")):
                if (rc := js_install(p, js_dir, log)) != 0: problem(p, f"js install rc={rc}", log)
            if p.get("soldeer") and (rc := run([FORGE, "soldeer", "install"], proj, log, 1800)) != 0:
                problem(p, f"soldeer rc={rc}", log)
            log.flush()
            # npm only warns when it cannot write a file, and exits 0
            if re.search("ENOSPC|No space left", open(log.name, errors="replace").read()): raise RuntimeError("disk full")
            open(done, "w").close()
    return name, git(dst, "rev-parse", "HEAD")


def main(args):
    update = "--update" in args
    ps = projects([a for a in args if a != "--update"])
    os.makedirs(SRC, exist_ok=True); os.makedirs(LOGS, exist_ok=True)
    manifest = open(MANIFEST).read(); failed = []

    def one(p):
        try: return *fetch(p, None if update else p["commit"]), None
        except (RuntimeError, OSError, subprocess.TimeoutExpired) as e: return p["name"], None, str(e)

    with ThreadPoolExecutor(8) as ex:
        for name, commit, why in ex.map(one, ps):
            if why: failed.append(name)
            else: manifest = re.sub(rf'(name = "{re.escape(name)}"\nrepo = .*\ncommit = )".*"', rf'\1"{commit}"', manifest)
            print(f"{name:32s} {'FAILED ' + why if why else commit[:10]}", flush=True)
    if update:
        with open(MANIFEST, "w") as f: f.write(manifest)
    if failed: raise SystemExit(f"fetch failed: {', '.join(failed)} (see corpus/logs/fetch)")


if __name__ == "__main__":
    main(sys.argv[1:])
