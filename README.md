# evmlift

[![CI](https://github.com/evmlift/evmlift/actions/workflows/ci.yml/badge.svg)](https://github.com/evmlift/evmlift/actions/workflows/ci.yml)

**evmlift compiles Solidity contracts to native code, in process, with exactly the EVM's results and gas.**

```
Solidity ──solc──▶ runtime bytecode + metadata ──lift──▶ SSA ──Cranelift──▶ native code
```

solc reports where the functions in its bytecode are, and what they take and return. With that, evmlift turns bytecode
back into functions with ordinary calls, and values in registers instead of an EVM stack in memory.

- **Exact gas.** `gasleft()`, the gas passed to calls and running out of gas are the same as on the EVM.
- **Correct or refused.** What solc reports is checked, not trusted. A contract that does not fit is rejected when it is
  compiled, and your interpreter runs it.
- **Works beside an interpreter.** You decide for each call what runs it, and keep the state behind one trait, `Host`.
- **Compile once.** All deployments of a contract share its code, whatever their immutables are.

> **Status: experimental.** The API changes without notice, and there has been no audit. Do not rely on it for consensus
> or funds.

## Why Solidity, and not just bytecode?

A JIT that is given only bytecode runs into two walls:

- **Dynamic jumps.** The EVM has no instructions for internal calls and returns. A function returns by jumping to
  whatever address is on the stack, and the bytecode does not say which jumps are returns.
- **Stack traffic.** Within a basic block, stack slots easily become registers. Across a jump with an unknown target,
  they do not: both sides must agree on where each value is, and the place they agree on is an emulated stack in memory.
  So values are stored before such a jump and loaded again after it.

Getting past them takes a very strong static analyzer, to recover what the compiler knew all along. solc just tells us:
its `functionDebugData` output has the entry point of each internal function, and how many values it takes and returns.
With that, those jumps become real calls and returns, and the stack becomes pure SSA.

Deployed bytecode does not carry this output, so solc has to run again, and that takes the source. evmlift still
compiles the bytecode, not the source, which is why gas stays exact.

Source is relatively easy to get now. Many contracts publish theirs, and LLMs have become good enough to help recover
the rest. Nobody has to trust the result: a deployment is accepted only if its code matches what solc produced from
that source.

## Performance

2,000 Ethereum mainnet transactions, executed in full, with their state in memory. evmlift runs inside of three EVMs, in
place of a JIT:

| EVM | interpreter only | with its own JIT | with evmlift |
|---|---|---|---|
| [revm][revm] | 542 ms | | **319 ms** |
| [evm2][evm2] | 434 ms | 264 ms | **285 ms** |
| [Guillotine][guillotine] | 328 ms | 277 ms | **226 ms** |

With evmlift, revm is 1.69x as fast. Guillotine with evmlift is the fastest of all, 2.39x as fast as revm alone.
**[The full report][report]** has charts, the versions of everything and the machine, and [evmlift-perf][perf] measures it
again.

Contracts with a [recipe][recipe] ran natively, which was 47% of all calls, and the interpreter ran the rest. The other
JITs compile nearly every contract. All match the chain on every transaction: status, gas, logs and state. Contracts
count equally in this selection, so it is not a mainnet average.

Median of 120 runs on one core of an AMD EPYC 9B45 (Zen 5, Google Cloud c4d-standard-8). Compiling the 256 contracts comes
before that and takes about 14 s on one core. This repository can measure revm with and without evmlift by itself, which
does not need solc:

```sh
cargo build --release -p evmlift-bench
taskset -c 3 target/release/evmlift-bench bench --recipes corpus/recipes corpus/transactions/2026-12
```

## Try it

You need Rust 1.100 or later, and [solc](https://github.com/ethereum/solidity/releases) in your `PATH` (or pass
`--solc PATH`). In a clone of this repository, save this as `Counter.sol`:

```solidity
// SPDX-License-Identifier: MIT
pragma solidity ^0.8.28;

contract Counter {
    uint256 public total;

    function add(uint256 n) external {
        for (uint256 i = 1; i <= n; i++) total += i;
    }
}
```

```console
$ cargo run --release -p evmlift-cli -- run Counter.sol Counter 'add(uint256) 100' 'total()'
add(uint256) 100
  Success, 52357 gas, 0 refund
total()
  Success, 2266 gas, 0 refund
  output 0x00000000000000000000000000000000000000000000000000000000000013ba
storage 0x0: 0x13ba
```

## Use it as a library

```toml
[dependencies]
evmlift = "0.1"
```

```rust
// Once per contract. `solc_input` is solc's standard JSON input, with `viaIR` on.
let artifact: Artifact<MyHost> = compile(&solc_input, "Counter", &Options::default())?;

// Once per deployment: checks the deployed code, and reads its immutables.
let program: Program<MyHost> = artifact.bind(&deployed_code)?;

// For every call. All nested calls share the memory.
let mut region = vec![0; 16 << 20];
let memory = EvmMemory::new(&mut region);
let frame = Frame { gas: 1_000_000, address, caller, value: U256::ZERO, input: &input, is_static: false, env: &env };
let result = program.call(&mut host, &memory, &frame);
// result.outcome, result.gas_left, result.refund, result.output
```

`MyHost` implements [`Host`][host]: storage, accounts, logs, and calls to other contracts. Two
examples:
- [a small one in memory][host-memory], for a single contract;
- [one on revm][host-revm], where native and interpreted contracts call each other.

`Artifact::from_bytecode` compiles without running solc, from bytecode and metadata that it produced earlier.

## What it supports

| | |
|---|---|
| Contracts | runtime code compiled by solc with `viaIR`; constructors run on your interpreter |
| Forks | Cancun, Prague and Osaka |
| Platforms | Linux on x86-64 and arm64, both tested in CI |

## How it is tested

- Every transaction above must give the chain's result.
- Compiled programs, random ones included, are compared with revm: results and gas must be equal.
- CI runs all of this on x86-64 and arm64.

A proof that the generated code does the same as the bytecode is planned, but does not exist yet.
[DESIGN.md][design] says how evmlift works and why, and what is guaranteed.

## Repository

| | |
|---|---|
| [`crates/evmlift`][lib] | the library |
| [`crates/evmlift-cli`][cli] | the demo above |
| [`crates/evmlift-bench`][bench] | replays and measures mainnet transactions |
| [`corpus`][corpus] | the contracts and transactions that everything is tested with |

## License

[MIT][license]

[revm]: https://github.com/bluealloy/revm
[evm2]: https://github.com/alloy-rs/evm2
[guillotine]: https://github.com/evmts/guillotine
[report]: https://evmlift.github.io/evmlift-perf/2026-12-28.html
[perf]: https://github.com/evmlift/evmlift-perf
[recipe]: https://github.com/evmlift/evmlift/blob/main/corpus/README.md#recipes
[host]: https://github.com/evmlift/evmlift/blob/main/crates/evmlift/src/host.rs
[host-memory]: https://github.com/evmlift/evmlift/blob/main/crates/evmlift-cli/src/host.rs
[host-revm]: https://github.com/evmlift/evmlift/blob/main/crates/evmlift-bench/src/hybrid.rs
[design]: https://github.com/evmlift/evmlift/blob/main/DESIGN.md
[lib]: https://github.com/evmlift/evmlift/tree/main/crates/evmlift
[cli]: https://github.com/evmlift/evmlift/tree/main/crates/evmlift-cli
[bench]: https://github.com/evmlift/evmlift/tree/main/crates/evmlift-bench
[corpus]: https://github.com/evmlift/evmlift/blob/main/corpus/README.md
[license]: https://github.com/evmlift/evmlift/blob/main/LICENSE
