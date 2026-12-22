"""Paths and environment shared by the corpus scripts."""
import json, os, re, tomllib

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
CORPUS = os.path.join(ROOT, "corpus")
TOOLS = os.path.join(CORPUS, "tools")
FORGE = os.path.join(TOOLS, "forge")
OUT = os.path.join(CORPUS, "out", "ir")
PINS = json.load(open(os.path.join(CORPUS, "toolchain.json")))

# The user's own git, npm and forge settings must not influence the result. Several projects name submodules or
# npm dependencies by ssh URL, which would need a GitHub key; rewrite those to https.
_REWRITES = ("git@github.com:", "ssh://git@github.com/", "git://github.com/")
ENV = {k: v for k, v in os.environ.items() if not k.startswith(("FOUNDRY_", "DAPP_", "GIT_", "npm_config_", "NPM_CONFIG_", "YARN_", "PNPM_", "COREPACK_"))}
ENV |= {"PATH": TOOLS + os.pathsep + os.environ["PATH"], "XDG_DATA_HOME": TOOLS,
        # by environment, so that they also reach the npm that yarn starts to pack a git dependency
        "npm_config_userconfig": "/dev/null", "npm_config_ignore_scripts": "true", "npm_config_allow_git": "all",
        "GIT_TERMINAL_PROMPT": "0", "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_COUNT": str(len(_REWRITES))}
for _i, _u in enumerate(_REWRITES):
    ENV |= {f"GIT_CONFIG_KEY_{_i}": "url.https://github.com/.insteadOf", f"GIT_CONFIG_VALUE_{_i}": _u}


def solc(version):
    return os.path.join(TOOLS, "svm", version, f"solc-{version}")     # layout forge expects under XDG_DATA_HOME


def workers(gb):
    """How many jobs of `gb` GB fit into the memory available now, at most one per core.

    Leaves room for one solc at its 32 GB limit: kyberswap-elastic via-IR gets there, everything else stays below 4 GB.
    """
    available = int(re.search(r"MemAvailable:\s+(\d+)", open("/proc/meminfo").read())[1]) / 1024**2
    return max(1, min(os.cpu_count(), int((available - 32) / gb)))


def projects(only=()):
    ps = tomllib.load(open(os.path.join(CORPUS, "projects.toml"), "rb"))["project"]
    unknown = set(only) - {p["name"] for p in ps}
    if unknown: raise SystemExit(f"unknown project: {', '.join(sorted(unknown))}")
    return [p for p in ps if not only or p["name"] in only]
