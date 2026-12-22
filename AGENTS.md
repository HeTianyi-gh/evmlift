# evmlift

Compiles Solidity contracts to native code: solc's runtime bytecode → SSA → Cranelift JIT.
Read `DESIGN.md` before changing anything; it is the source of truth for scope and decisions.

## Principles

- **Correct or refuse.** Native code gives the same observable result as the EVM, gas included, or aborts with
  `InternalError`. Never a wrong result. A contract we cannot lift is rejected, not approximated.
- **Bytecode is the spec.** Our job is bytecode → CLIF. Solidity → bytecode is solc's concern, CLIF → machine code
  is Cranelift's.
- **Assume little about solc.** Rely only on its documented outputs, and check them. Never depend on what its
  optimizer happens to do.
- **Evidence over belief.** Performance claims need a benchmark; claims about contracts need the contract corpus. Show
  the raw numbers. If something is unmeasured, say so.
- **Fast means the compiled program**, not the compiler.

## Practices

- **Comments explain why.** Do not write comments that restate the code. Write one only when the reason for a
  snippet is not evident from reading it.
- **No versioning beyond Git, CI and the release pipeline.** No version numbers, revision logs, status lines or
  "changed in" notes in documents or code. Edit `DESIGN.md` in place so it describes the current design; Git has
  the history.
- **Keep `DESIGN.md` true.** A change that alters a design decision updates it in the same commit.
- **`DESIGN.md` is design only.** Short: decisions, guarantees and their reasons. Measurements go in
  `corpus/FINDINGS.md`; working notes go nowhere.
- **Self-contained:** everything in the repo must make sense to, and work for, someone who has only the repo. Cite
  public sources, and use repo-relative paths.
- **Smallest change that works.** No speculative features, options or abstractions. Leave unrelated code alone.
- **Prove it with a check.** Lifter changes run against the whole contract corpus. Codegen changes run against revm,
  comparing results and gas exactly.
- **Contract corpus:** see `corpus/README.md` to fetch and build it. `corpus/src` and `corpus/out` are never committed.
- **Linear history:** always squash a branch into a single commit on top of `main`. No merge commits.
- **Commit messages:** `<type>(<optional scope>): <short summary>`, e.g. `fix(lift): reject calls with missing
  arguments`. Types: `feat`, `fix`, `perf`, `refactor`, `test`, `docs`, `build`, `ci`, `chore`.
- **Git:** commit only when asked, on the current branch. No agent attribution in commit
  messages: no Codex or Claude session lines, no `Co-Authored-By` for an agent.
