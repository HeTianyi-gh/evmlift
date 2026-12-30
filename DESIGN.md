# evmlift design

evmlift compiles deployed EVM contracts to native code, in process:

```
deployed bytecode ──analysis──▶ functions ──lift──▶ SSA ──Cranelift──▶ native code
```

If the source is at hand, solc can report the functions instead.

The result behaves exactly like the EVM, including gas. The EVM's environment (storage, accounts, calls) is
provided by the embedder through a `Host`.

**Out of scope:** contract creation code (constructors run on the embedder's interpreter; lifted code may still
execute `CREATE`, which the host handles), ahead-of-time compilation, and EIP-8037 state gas. Forks up to Osaka are
supported. The analysis is made for bytecode from solc, of either pipeline; other bytecode may be refused.

## Goals

**Must**
- Exact gas wherever a contract, its callers or its callees can observe it. Contracts branch on `gasleft()`, so
  inexact gas changes behaviour.
- Pure SSA: no EVM stack in memory.
- No dynamic jumps.

**Nice to have**
- Contract-to-contract calls that do not save and reload everything.
- Older solc versions.

Among correct designs, prefer the fastest compiled program, then the fewest assumptions about solc's internals.

## Why bytecode

- **Gas is defined on bytecode.** solc optimizes after Yul: it inlines, folds and merges code, so a Yul block has no
  single gas cost. Compiling from Yul would mean mirroring those decisions, and a mistake would be silently wrong gas.
- **Every contract has it.** Source is not always published, and has to be matched with what is deployed.
- **Its functions can be recovered.** Bytecode does not say which jumps are calls and returns. The entry point,
  parameter count and return count of each internal function do. An analysis finds them, or solc reports them in
  `functionDebugData`.
- **Every assumption is checked.** The verifier rejects a contract that does not fit its functions. How they were found
  affects which contracts we cover and how fast they run, never whether the result is correct.

`tools/corpus/findings.py` prints the contract corpus measurements behind these choices.

## API

```rust
let artifact: Artifact<H> = Artifact::from_deployed(&deployed_bytecode, &options)?; // once per contract
let program: Program<H> = artifact.bind(&deployed_bytecode)?;                       // once per deployment

let memory = EvmMemory::new(&mut region);                                           // any `&mut [u8]`
program.call(&mut host, &memory, &frame);
```

`Artifact::from_deployed` finds the functions, verifies, lifts and generates code. It fails with *not liftable* if the
verifier rejects the contract; the embedder then uses its interpreter. `options` holds the fork, the resource limits,
the optimization level, whether Cranelift verifies the CLIF, and the path of solc.

For a contract that is refused this way, solc's report may help: `compile` runs solc on the source and requires `viaIR`
in the compiler settings, and `Artifact::from_bytecode` starts from bytecode and metadata that solc produced earlier.

**Deploy-time values** are immutables and library addresses. They are inputs to the native code, so one artifact serves
every deployment of a contract. solc reports their positions. Without its report, every `PUSH32` operand before the
first metadata source hash counts as one, because solc puts immutables there. Few constants need a `PUSH32`, so little
is lost. If the contract cannot be lifted that way, for example because an immutable holds a jump target, all operands
are constants, and the artifact serves only deployments with the same ones.

**`bind`** reads the deploy-time values from the deployed bytecode. It rejects the deployment unless:
1. the length equals the compiled code's;
2. every byte outside deploy-time values and metadata source hashes is equal;
3. a value that appears in several places is the same in all of them.

The source hash in a metadata trailer is exempt because a comment changes it. The rest of the trailer, such as the
compiler version, must match. Only hashes after all code that can run are exempt, and code that reads itself sees the
deployment's real bytes.

`template_key(code)` hashes deployed bytecode with PUSH32 operands and source hashes zeroed. It finds artifacts that may
fit another deployment; `bind` decides. A cache of native code must also key on `Options`, target and evmlift version.

Compiling a deployment's values in as constants (`artifact.specialize`) is future work. By default, deployments share
code to spare the instruction cache.

## Finding functions

Without solc's report, an analysis follows the code from its start. Where a jump goes while a jump label is on the EVM
stack, a function may start, and the topmost label is taken for its return address. Following the code from there shows
how many values it takes and returns, or that it is no function. The analysis has the same limits as the verifier.

The verifier then gets the functions whose calls return to at least two places, unless they call nothing that returns.
The others become part of their callers. This keeps code that runs together close together, and saves calls of small
functions. If that takes too many copies, the verifier also gets the functions that call nothing, and if that is not
enough, all functions.

## Lifting

The verifier interprets each function's part of the EVM stack abstractly, tracking its depth and which slots hold jump
labels or the return address. It accepts a contract only if:
- every jump goes to a known label or is a return;
- every call and return matches the parameter and return counts of the function; one that ends by jumping to another
  function returns that one's results, and may add its own below them;
- the return address is only jumped to or dropped, never passed on, returned or read as data;
- every function starts at an instruction, and either can return or never does, as its callers assume;
- every deploy-time value is the operand of a `PUSH`, or in the data after the last code that can run;
- each block has a bounded number of EVM stack shapes, and the whole contract a bounded total size of them and a bounded
  number of instructions after copying (configurable).

A block entered with different shapes is copied per shape, so every slot has one meaning and every branch target is
static. A branch whose condition is a known constant is followed one way only, and a value that a branch finds to be
zero is a known zero there. The `AND` of two known values is known too. Deploy-time values are treated as unknown data,
so acceptance holds for every deployment.

## Lowering

**Values.** A u256 is four `i64` limbs. Limbs known to be zero on every path are not passed between blocks and
functions. `DUP`, `SWAP` and `POP` generate no code. Simple arithmetic, comparisons, bit operations and shifts are
inline. Dividing a product by one of its factors, as solc does to detect overflow, and dividing by a constant are inline
while the operands are small enough. Other divisions, `EXP`, keccak and the like are runtime helpers. Each thread
remembers its latest keccak results, because contracts hash the same words over and over.

**Functions.** Each Solidity function becomes a Cranelift function with the `Tail` calling convention. Calls and
returns are native. When `RETURN`, `REVERT` or a halt ends the contract inside an internal function, that function
returns a status, and its callers check it and return in turn. The entry point is generated by Cranelift too, so there
is no hand-written assembly.

**Gas.** Code is cut into gas segments, each ending after an instruction that observes gas (`GAS`, `CALL*`,
`CREATE*`, `SSTORE`) or at the end of a block. Two blocks count as one if the first always jumps to the second, and
nothing else leads there. A segment's fixed cost is charged in one go, before anything in it has an effect outside the
frame, observes gas, grows EVM memory or returns. If it only computes and ends with a branch, its cost may be left to
the segments on both sides, but never to one that something else leads to as well, so every loop pays. Operand-dependent
costs are charged at the instruction, except that EVM memory may grow, and be paid for, at an earlier access in the
segment. This is exact: observed values are the same, and a frame halts exceptionally in the same executions. It may
halt earlier or later than the EVM, but nothing shows in between, and a halted frame is rolled back and its gas consumed
either way.

**Gas counter.** An ordinary SSA value, passed to and returned from internal functions. No register is reserved for it.

**EVM stack limit.** The EVM halts beyond 1024 stack slots, and so must we, although the EVM stack no longer exists.
Depth at every point is known relative to the function's entry.
- The maximum over functions outside recursion is computed at compile time. Within the limit, no check is emitted for
  them; beyond it, every function is checked.
- Functions in or reachable from a recursive cycle are checked. A checked function receives its EVM stack base as an
  argument, and each gas segment checks that its maximum depth fits. Functions that call a checked one receive their
  EVM stack base too, to pass it on.

**EVM memory.** The embedder owns it: each execution gets one contiguous region, and evmlift allocates none. Nested
calls share the region. A callee's EVM memory starts where its caller's ends, so its base never moves. Accesses check
bounds, unless an earlier check or access on every path already covers them. For `MSTORE` and `MSTORE8`, generated code
grows it and charges for expansion. A helper does so for other instructions, and when more has to be cleared. evmlift
keeps the bytes just beyond the used part zero: it clears ahead in the region, and a call clears what it used when it
ends.

**Deploy-time values.** Each deployment has a table of them, already in native limb order. The `PUSH` of such
a value is a read-only load from it.

**Register allocation.** Hostile code can make Cranelift's register allocator take minutes and exhaust the memory. Its
cost grows with the number of live ranges, so a contract with too many of them in the optimized CLIF is refused
(configurable).

**Host.** Host functions are symbols bound when compiling: specialised for `H`, or through a vtable-backed `H` for
dynamic linking. A call is an ordinary nested native call, so the caller's state stays where the register allocator put
it.

**Mixed execution.** evmlift runs single contract calls, not transactions. The embedder decides for each call whether
native code or an interpreter runs it, and neither side knows what the other is. In both directions the embedder makes
the checkpoint, moves the value and undoes a failed call. `OutOfMemory` and `InternalError` are not results that a
calling contract may see: they end the whole execution, through interpreted callers too.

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

or it aborts with `OutOfMemory`, when the embedder's region is too small, or with `InternalError`, which signals one of
our own limits or a bug. Neither is an EVM result. They abort the whole execution, and the embedder must discard its
state changes.

In a frame that halts exceptionally, the halt reason and the trace of host accesses may differ. Native code never needs
state that the EVM does not read: where the gas may not suffice for a cold access, it tells the host, which can then
decline.

**How it is checked.** Two corpora back the checks:
- the **contract corpus**: open source Solidity projects, their contracts, and the versions of each contract;
- the **transaction corpus**: mainnet transactions that run those contracts, with their prestate and result.

The checks:
- **Per opcode:** SMT proofs that each inline lowering equals the 256-bit operation, for all inputs.
- **Per contract:** a validator, independent of the lifter, compares bytecode with CLIF: values, control flow, effect
  order, gas and EVM stack checks. It runs in CI over the contract corpus, and on demand with `evmlift validate`. It is
  not part of `compile`.
- **Generated code:** the optimized CLIF of every contract in the corpus has no trapping instructions, indirect calls or
  jump tables. Like the validator, this runs in CI and with `evmlift validate`, not in `compile`.
- **Well-formed CLIF:** Cranelift's verifier checks the CLIF that evmlift emits, and again after its own passes. It runs
  in the tests and with `evmlift validate`. In `compile` it is an option, off by default, because it can only find bugs
  of evmlift or Cranelift, and is slow.
- **End to end:** real transactions must reproduce the chain's result (see *Transaction benchmark*). Execution is also
compared with revm, results and gas exactly, and fuzzed with mutated bytecode and hostile inputs. Every executed
instruction must be one the verifier reached.

Runtime helpers and the `Host` are tested, not proven. A contract that has not been validated relies on the lifter and
codegen being correct.

## Transaction benchmark

The transaction corpus holds real Ethereum mainnet transactions, replayed from their prestate. They check the whole
system end to end and measure what compiled code gains. Most run in **hybrid mode**: compiled contracts run natively,
everything else on revm.

The tool is a separate crate, `evmlift-bench`, so the library does not depend on revm. It has three commands.

**`capture <tx hash>`** captures a transaction from an archive node with tracing. What is captured:
- the signed transaction, block environment and any block hashes it reads;
- the prestate at the transaction's position in its block: every account, storage slot and code it touches;
- the expected result **from the chain**: status, gas used, logs and state changes.

Capture then replays the transaction on revm and rejects it unless it reproduces the chain exactly. The chain, not a
previous run of ours, is the reference.

**`replay`** runs every transaction in hybrid mode and compares it with the chain's result: status, gas, logs, and every
balance, nonce, code and storage change. No account is exempt and no validity check is turned off. Reading state that
was not captured is an error, never zero. On a mismatch, it reruns the transaction on revm and reports the first
contract call that differs.

**`bench`** measures a batch on one thread, always in the same order, so that results can be compared from release to
release.
- Compile time of evmlift, per contract and in total.
- Run time of the transactions, revm only against hybrid, per transaction and in total. State is in memory, and every
  run starts from the same prestate. The two modes alternate within one process. Every run is reported, so that
  the spread shows the noise.
- Only the measured work is timed. Every run is compared with the chain, outside the timer.
- Results include the share of calls and creations that ran natively.

**Contracts, versions and recipes.** Many of the transactions run contracts of the contract corpus. A contract there can
have several versions, because what is deployed rarely matches a project's latest source. A deployed version can have a
**recipe**, a file in `corpus/recipes/`: the bytecode, what solc reported about it (functions and positions of
deploy-time values), and the hash of its exact compiler input. It also lists addresses that run it and is named after
one of them, for human readers only. A tool makes the recipe from the on-chain bytecode and the source, taken from
Sourcify, and can check it again for as long as the source is available. Recipes are committed, so running the benchmark
needs neither the source nor solc.

Transactions and recipes do not refer to each other. Both commands compile every code in a prestate from its bytecode.
Recipes are optional: if they are given and `bind` accepts a code for one, that one is used. What evmlift refuses runs
on revm. A better analysis can therefore change how much of an old batch runs natively, which the reported share shows.

**Batches.** The transaction corpus grows in batches, one directory each: `corpus/transactions/<batch>/`. It holds
single transactions and `.xz` archives of transactions, and is always read and run as a whole. File names carry no
meaning: nothing overrides anything, and two files with the same name are two transactions. A batch never changes once
committed; new transactions form a new batch. Performance is only compared within a batch, so `bench` runs one and
records which. `replay` runs all of them.

**Which transactions.** The first batch has 2,000, spread across contracts. They come from randomly chosen blocks.
Selection repeatedly takes the contract with the fewest transactions so far and picks one at random, with a fixed seed,
preferring a combination of contracts not seen yet. All versions and deployments count as one contract. A small
hand-picked group covers what sampling misses, such as out-of-gas and contracts that branch on `gasleft()`. Because
contracts count equally, the overall result is not a mainnet average.

## Memory safety

Bytecode and inputs are untrusted. Native code must not touch memory it does not own, jump anywhere unexpected, or
crash, hang or exhaust the host.

- **Data:** every access is covered by a bounds check with full 256-bit offsets.
- **Control:** no indirect calls or jump tables. Calls go only to lifted functions and known helpers.
- **Traps:** no trapping instructions are emitted. Code the verifier did not reach aborts with `InternalError`.
- **EVM memory:** growth is paid for first, and never leaves the embedder's region: when that is full, the execution
  aborts with `OutOfMemory`.
- **Native stack:** the limit is the stack of the thread, which the embedder chooses. On the main thread of a Linux
  process the limit is an estimate, so a firm guarantee needs a spawned thread. The call graph and Cranelift's frame
  sizes, spills included, give the most that calls can use without recursion, and that much must be free when a
  contract starts, plus what the embedder reserves for the helpers and its host. In every recursive cycle, a function
  checks it again on entry. Without enough, the execution aborts with `InternalError`.
- **Host panics** pass through native code as through Rust code. The compiled contract stays usable.
- **Termination:** every loop costs gas.
- **Isolation:** code pages are never writable and executable at once, and generated code has no global state. The one
  exception to the rule for code pages is the optional pool of huge pages, which contracts share: while a contract is
  added to a page, that page is writable and executable, so a stray write in the process could change code that is
  running. A thread remembers keccak results by a hash of the input with a random key, so that in practice no contract
  can find two inputs that are taken for the same: one execution can change how long another takes, but not its result.

## Open questions

Decided by benchmark:
- whether `specialize` is worth building.
