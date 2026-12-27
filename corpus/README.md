# Contract corpus

62 open-source Solidity projects (DEX/AMM, lending, stablecoins, staking/restaking, perps, aggregators,
bridges, L2, wallets, NFT markets, libraries). Manifest: `projects.toml`.
Deployed versions of their contracts: `recipes/`.

## Reproduce

```sh
python3 tools/corpus/reproduce.py              # everything
python3 tools/corpus/reproduce.py solmate      # or only some projects
```

Needs Linux x86-64, Python 3.11+, git, and Node.js with npm. A single small project takes under a minute. The full
corpus needs about 40 GB of disk and 2.1 million inodes, so a tmpfs is usually too small: 26 GB and 1.7 million in
`corpus/contracts`, 3 GB in `corpus/out` and `corpus/tools`, 8 GB and 0.35 million in the package managers' caches in
`$HOME`. An interrupted fetch continues where it stopped. The number of parallel jobs follows from the cores and the
free memory; one solc process may take up to 32 GB.

Everything else is pinned, and nothing outside `corpus/` is used or changed, apart from those caches:

| file | pins |
|---|---|
| `projects.toml` | which projects, the exact commit of each (git submodules follow from it), and how each is built |
| `toolchain.json` | forge and every solc version by sha256; npm, yarn 1 and pnpm versions (yarn 2+ is pinned by the projects) |
| `expected.json` | fingerprint of the resulting runtime code, per project |

The last step compares the result with `expected.json` and exits non-zero on any difference. Fingerprints ignore solc's
metadata hash, which depends on absolute paths.

The steps can be run separately, each taking optional project names: `toolchain.py`, `fetch.py`, `build.py`,
`recompile.py`, `analyze.py` and `verify.py`. `findings.py` prints the measurements behind `DESIGN.md`.

To move to newer commits: `fetch.py --update`, build again, then `verify.py --update`.

## Recipes

What is deployed rarely matches a project's latest source. A recipe describes one deployed version of a contract on
Ethereum mainnet, with everything needed to compile it to native code:

| field | |
|---|---|
| `project`, `contract` | where it belongs: a project of `projects.toml` (empty if it is none of them), and `path:Name` in its source |
| `solc`, `input` | compiler version, and sha256 of the compiler input published on Sourcify |
| `addresses` | some addresses that run it; the file is named after the first |
| `functions` | `[entry, parameter slots, return slots]` of every function solc reports |
| `values` | deploy-time values: for each, the `[start, length]` of all its sites |
| `code` | the bytecode at the first address |

```sh
python3 tools/corpus/recipes.py uniswap-v4-core 0x000000000004444c5dc75cb358380d2e3de08a90    # add
python3 tools/corpus/recipes.py --check                                                       # make again and compare
```

An address is accepted only if compiling the published source gives its bytecode. That it belongs to the project is for
you to check: the file that defines the contract should be in the project's Git history, or the project should list the
address in its repository. File names and `addresses` are for readers; tools match by bytecode.

## How builds are done, and why

- **forge resolves each project** (solc version per file, remappings, dependencies). We force via-IR
  and the optimizer, and keep the project's `optimizer_runs`.
- **Test, mock, script and harness files are skipped** with globs (`*/test/*`, `*Mock*`, ...). A single
  test helper that fails to compile otherwise fails the whole project (seen in balancer-v3, seaport).
- **forge drops `functionDebugData` from its output**, so `recompile.py` replays the solc input recorded in
  forge's build-info with the same solc binary and settings, changing only the output selection. Two
  build-info quirks are handled there: forge-only keys (`version`, `basePath`, `includePaths`, `allowPaths`)
  become solc CLI flags, and sources outside the project root may be recorded under absolute keys while
  imports name them relative to `basePath` (both forms are tried).
- **"Project-owned"** = inside the project root, not under `lib/`, `node_modules/`, `dependencies/`, and not
  a test/mock/script/harness file (`analyze.owned`).
- **The same source can give different code** when solc compiles it together with other files. So the set of compiled
  files is part of the result, and `build.py` always starts from an empty output directory.
- **`forge build --json` exits 0 on compile errors**; `build.py` reads the compiler errors from its JSON output.

## Environment notes

- solc is installed by `toolchain.py` because forge 1.2.3 does not know 0.8.34 and later, and has a wrong checksum
  for 0.8.35.
- Projects without a usable JS lockfile are resolved with `npm --before=<date>`, so versions do not drift.
- Per-process address-space cap 32 GiB and unlimited stack for forge/solc: solc 0.8.9 via-IR on
  kyberswap-elastic exhausts memory (`std::bad_alloc`); stargate-v2/optimism crashed with SIGSEGV under the
  default 8 MiB stack.

## Known failures

| project | cause |
|---|---|
| sablier-lockup | `@chainlink/contracts` import not declared in its package manifests |
| puffer | a submodule has no URL in `.gitmodules`, and the lockfile format is too old for pnpm 12 (`broken` in `projects.toml`) |
| algebra-integral, chainlink-evm, fluid, gmx-synthetics, lido-core, optimism-bedrock, polymarket-ctf-exchange | via-IR stack-too-deep |
| kyberswap-elastic | solc 0.8.9 via-IR out of memory |

# Transaction corpus

`transactions/` holds Ethereum mainnet transactions, each with the state it reads and its result according to the chain.
Every directory there is a batch, and a committed batch never changes. A batch consists of `.json` files, one
transaction each, and `.xz` files, which are tar archives of them. To run one and compare it with the chain:

```sh
cargo run --release -p evmlift-bench -- replay corpus/transactions/2026-12
```

| batch | transactions | blocks |
|---|---|---|
| `2026-12` | 2,000 | 23,993,340 to 26,674,826 (2025-12-12 to 2026-12-20) |
