# evmlift design

evmlift compiles Solidity contracts to native code, in process:

```
Solidity ──solc──▶ runtime bytecode + metadata ──lift──▶ SSA ──Cranelift──▶ native code
```

The result behaves exactly like the EVM, including gas. The EVM's environment (storage, accounts, calls) is
provided by the embedder through a `Host`.

**Out of scope:** contract creation code (constructors run on the embedder's interpreter; lifted code may still
execute `CREATE`, which the host handles), ahead-of-time compilation, and EIP-8037 state gas. Forks up to Osaka are
supported.

## Goals

**Must**
- Exact gas wherever a contract, its callers or its callees can observe it. Contracts branch on `gasleft()`, so
  inexact gas changes behaviour.
- Pure SSA: no EVM stack in memory.
- No dynamic jumps.

**Nice to have**
- Contract-to-contract calls that do not save and reload everything.
- solc's legacy pipeline and older solc versions.

Among correct designs, prefer the fastest compiled program, then the fewest assumptions about solc's internals.

## Why lift bytecode

- **Gas is defined on bytecode.** solc optimizes after Yul: it inlines, folds and merges code, so a Yul block has
  no single gas cost. Compiling from Yul would mean mirroring those decisions, and a mistake would be silently wrong
  gas.
- **solc describes its bytecode.** `functionDebugData` gives each internal function's entry point, parameter count
  and return count. That recovers what plain bytecode loses: functions, calls and returns.
- **Every assumption is checked.** The verifier rejects a contract that does not fit. solc's internals affect which
  contracts we cover, never whether the result is correct.

Corpus measurements behind these choices are in `corpus/FINDINGS.md`.

## API

```rust
let artifact: Artifact<H> = compile::<H>(&solc_input, "UniswapV3Pool", &options)?; // once per contract
let program: Program<H> = artifact.bind(&deployed_bytecode)?;                      // once per deployment
program.call(&mut host, &frame);
```

`compile` runs solc, verifies, lifts and generates code. It fails with *not liftable* if the verifier rejects the
contract; the embedder then uses its interpreter. `options` holds the fork and the resource limits.

**Deploy-time values** are immutables, library addresses, and the self-address of legacy libraries. solc leaves
placeholders for them in the bytecode, filled in at or before deployment. It reports their positions, except for the
last, which has a fixed prefix. They are inputs to the native code, so one artifact serves every deployment of a
contract.

**`bind`** reads the deploy-time values from the deployed bytecode. It rejects the deployment unless:
1. the length equals the compiled code's;
2. every byte outside deploy-time values and metadata trailers is equal;
3. a value that appears in several places is the same in all of them.

Metadata trailers are exempt because they hash the source text, so a comment changes them. They lie outside
executable code, and code that reads itself sees the deployment's real bytes.

`artifact.template_hash()` hashes the code with deploy-time values and trailers zeroed. It identifies the program; a
cache of native code must also key on fork, target and evmlift version.

Compiling a deployment's values in as constants (`artifact.specialize`) is future work. By default, deployments share
code to spare the instruction cache.

## Lifting

The verifier interprets each function's stack abstractly, tracking depth and which slots hold jump labels or the
return address. It accepts a contract only if:
- every jump goes to a known label or is a return;
- every call and return matches solc's parameter and return counts;
- the return address is only jumped to or dropped;
- each block has a bounded number of stack shapes.

A block entered with different shapes is copied per shape, so every slot has one meaning and every branch target is
static. Deploy-time values are treated as unknown data, so acceptance holds for every deployment.

## Lowering

**Values.** A u256 is four `i64` limbs. `DUP`, `SWAP` and `POP` generate no code. Simple arithmetic, comparisons, bit
operations and shifts are inline; division, `EXP`, keccak and the like are runtime helpers.

**Functions.** Each Solidity function becomes a Cranelift function with the `Tail` calling convention. Calls and
returns are native. `RETURN`, `REVERT` and halts leave from any depth through a stub that restores the registers saved
on entry.

**Gas.** Code is cut into segments, each ending after an instruction that observes gas (`GAS`, `CALL*`, `CREATE*`,
`SSTORE`) or at the end of a block. A segment's fixed cost is charged on entry; operand-dependent costs are charged at
the instruction. This is exact: observed values are the same, and out-of-gas happens in the same executions. It may
halt earlier within the segment, but a halted frame is rolled back and its gas consumed either way.

**Stack limit.** The EVM halts beyond 1024 stack slots, and so must we, although the stack no longer exists. Depth at
every point is known relative to the function's entry.
- Without recursion, the maximum is computed at compile time. Within the limit, no check is emitted.
- Functions in or reachable from a recursive cycle receive their base depth as an argument, and each segment checks
  that its maximum depth fits.

**Memory.** EVM memory is a reserved address range whose base never moves. Accesses check bounds, and a helper grows it
and charges for expansion.

**Deploy-time values.** Each deployment has a table of them, already in native limb order. The `PUSH` of such
a value is a read-only load from it.

**Host.** Host functions are symbols bound when compiling: specialised for `H`, or through a vtable-backed `H` for
dynamic linking. The host runs called contracts by whatever means it likes. A call is an ordinary nested native call,
so the caller's state stays where the register allocator put it.

## Correctness

**Claim: the CLIF we emit is equivalent to the runtime bytecode.** Solidity to bytecode is solc's concern, and CLIF to
machine code is Cranelift's.

For every accepted contract, every deployment `bind` accepts, and any input, state, gas limit and callee behaviour,
native code matches the EVM on:
- outcome and return data;
- storage, transient storage, logs, balances and created contracts;
- gas left and refunds;
- every external call, including the gas passed;
- every `GAS` value;

or it aborts with `InternalError`. That signals one of our own limits or a bug, never an EVM result. It aborts the
whole execution, and the embedder must discard its state changes.

In a frame that halts exceptionally, the halt reason and the trace of host accesses may differ.

**How it is checked**
- **Per opcode:** SMT proofs that each inline lowering equals the 256-bit operation, for all inputs.
- **Per contract:** a validator, independent of the lifter, compares bytecode with CLIF: values, control flow, effect
  order, gas and stack guards. It runs in CI over the corpus, and on demand with `evmlift validate`. It is not part of
  `compile`.
- **End to end:** execution is compared with revm, results and gas exactly, and fuzzed with mutated bytecode and
  hostile inputs. Every executed instruction must be one the verifier reached.

Runtime helpers and the `Host` are tested, not proven. A contract that has not been validated relies on the lifter and
codegen being correct.

## Memory safety

Bytecode and inputs are untrusted. Native code must not touch memory it does not own, jump anywhere unexpected, or
crash, hang or exhaust the host.

- **Data:** every access is bounds-checked with full 256-bit offsets. Guard regions are a second line of defence.
- **Control:** no indirect calls or jump tables. Calls go only to lifted functions and known helpers, checked on the
  optimized CLIF.
- **Traps:** no trapping instructions are emitted. Code the verifier did not reach aborts with `InternalError`.
- **EVM memory:** growth is paid for before it is committed, and capped by a configurable limit.
- **Native stack:** the worst case per contract follows from the call graph, the stack limit and Cranelift's frame
  sizes, spills included. It is checked before entering a frame.
- **Termination:** every loop costs gas.
- **Isolation:** code pages are never writable and executable at once, and generated code has no global state.

## Open questions

Decided by benchmark:
- gas counter in a pinned register or as an SSA value;
- whether narrowing limbs known to be zero pays off;
- whether `specialize` is worth building.
