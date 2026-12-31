# evmlift

[![CI](https://github.com/evmlift/evmlift/actions/workflows/ci.yml/badge.svg)](https://github.com/evmlift/evmlift/actions/workflows/ci.yml)

**evmlift is a Rust library that compiles deployed EVM bytecode to native code, in process, with exactly the EVM's
results and gas.**

```
deployed bytecode ──analysis──▶ functions ──lift──▶ SSA ──Cranelift──▶ native code
```

It needs what `eth_getCode` returns, and nothing else. It is made for bytecode from solc; other bytecode may be refused.

EVM bytecode has no functions. An internal call is a jump, and a return is a jump to whatever address is on the stack.
evmlift finds the functions again. Calls and returns become native ones, and values live in registers instead of an EVM
stack in memory.

- **Exact gas.** `gasleft()`, the gas passed to calls and running out of gas are the same as on the EVM.
- **Correct or refused.** What the analysis finds is checked, not trusted. A contract that does not fit is rejected when
  it is compiled, and your interpreter runs it.
- **Works beside an interpreter.** You decide for each call what runs it, and keep the state behind one trait, `Host`.
- **Compile once.** Deployments of a contract share its native code, in nearly all cases even if their immutables
  differ.

> **Status: experimental.** The API changes without notice, and there has been no audit. Do not rely on it for consensus
> or funds.

## Performance

2,000 Ethereum mainnet transactions, executed in full, with their state in memory. evmlift runs inside three EVMs, in
place of a JIT:

| EVM | interpreter only | with its own JIT | with evmlift |
|---|---|---|---|
| [revm][revm] | 532 ms | | **144 ms** (3.70x) |
| [evm2][evm2] | 405 ms | 236 ms | **151 ms** (2.68x) |
| [Guillotine][guillotine] | 323 ms | 273 ms | **154 ms** (2.10x) |

In brackets is the speed against the same EVM's interpreter. With evmlift, the EVMs also use its `ecrecover`. **[The
full report][report]** has charts, the versions of everything and the machine, and [evmlift-perf][perf] measures it
again.

evmlift compiled the contracts from their deployed bytecode alone. 99.2% of all calls ran in its native code, and the
interpreter ran the rest. All results match the chain on every transaction: status, gas, logs and state. Contracts count
equally in this selection, so it is not a mainnet average.

Median of 120 runs on one core of an AMD EPYC 9B45 (Zen 5, Google Cloud c4d-standard-8). evmlift compiled the 1,987
contracts before that, in about 89 s on one core. The table is for commit [f2a2ea2][measured], after release 0.3.

This repository can measure revm with and without evmlift by itself. Its times are longer, because they include
creating an EVM and loading the state for each transaction:

```sh
cargo build --release -p evmlift-bench
taskset -c 3 target/release/evmlift-bench bench corpus/transactions/2026-12
```

## Try it

You need Rust 1.100 or later. In a clone of this repository, run a deployed contract, here WETH. [`cast`][cast] fetches
its bytecode; any other tool that calls `eth_getCode` will do. The demo starts with empty storage.

```console
$ cast code 0xC02aaA39b223FE8D0A0e5C4F27eAD9083C756Cc2 > weth.hex
$ cargo run --release -p evmlift-cli -- run weth.hex 'approve(address,uint256) 5 100' 'allowance(address,address) 0xca11 5'
approve(address,uint256) 5 100
  Success, 24420 gas, 0 refund
  output 0x0000000000000000000000000000000000000000000000000000000000000001
  log [0x8c5be1e5ebec7d5bd14f71427d1e84f3dd0314c0f7b2291e5b200ac8c7c3b925, 0xca11, 0x5] 0x0000000000000000000000000000000000000000000000000000000000000064
allowance(address,address) 0xca11 5
  Success, 2717 gas, 0 refund
  output 0x0000000000000000000000000000000000000000000000000000000000000064
storage 0xc030820dd19a6cb868b63e92a458b14a0a088e6ec91158d079221721e91d59f3: 0x64
```

The demo also takes Solidity, with [solc](https://github.com/ethereum/solidity/releases) in your `PATH` (or pass
`--solc PATH`). Save this as `Counter.sol`:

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
evmlift = "0.3"
ruint = "1"
```

```rust
use evmlift::host::Frame;
use evmlift::{Artifact, EvmMemory, Options, Program};
use ruint::aliases::U256;

// Once per contract. `deployed_code` is what `eth_getCode` returns.
let artifact: Artifact<MyHost> = Artifact::from_deployed(&deployed_code, &Options::default())?;

// Once per deployment: checks its code, and reads its immutables. `template_key` finds artifacts to try.
let program: Program<MyHost> = artifact.bind(&deployed_code)?;

// For every call. All nested calls share the memory.
let mut region = vec![0; 16 << 20];
let memory = EvmMemory::new(&mut region);
let frame = Frame { gas: 1_000_000, address, caller, value: U256::ZERO, input: &input, is_static: false, env: &env };
let result = program.call(&mut host, &memory, &frame);
// result.outcome, result.gas_left, result.refund, result.output
```

`MyHost` implements [`Host`][host]: storage, accounts, logs, and calls to other contracts. Two examples:
- [a small one in memory][host-memory], for a single contract;
- [one on revm][host-revm], where native and interpreted contracts call each other.

Precompiles are your engine's part. For `ecrecover`, there is a fast one in [`evmlift::ecrecover`][ecrecover] that you
can plug in, for example with `revm::precompile::install_crypto`. It is not audited, so use it for simulation, not for
consensus. The method is from [Guillotine][guillotine], with thanks to its authors.

If evmlift refuses a contract that was compiled with `viaIR`, and you have its source, solc can report the functions:
see `compile` and `Artifact::from_bytecode`.

## What it supports

| | |
|---|---|
| Contracts | bytecode from solc, with or without `viaIR`; constructors run on your interpreter |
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
[measured]: https://github.com/evmlift/evmlift/tree/f2a2ea2dbe534d05bf3157d6727f4677bf6147b6
[report]: https://evmlift.github.io/evmlift-perf/2026-12-31.html
[perf]: https://github.com/evmlift/evmlift-perf
[cast]: https://getfoundry.sh
[host]: https://github.com/evmlift/evmlift/blob/main/crates/evmlift/src/host.rs
[host-memory]: https://github.com/evmlift/evmlift/blob/main/crates/evmlift-cli/src/host.rs
[host-revm]: https://github.com/evmlift/evmlift/blob/main/crates/evmlift-bench/src/hybrid.rs
[ecrecover]: https://github.com/evmlift/evmlift/blob/main/crates/evmlift/src/ecrecover.rs
[design]: https://github.com/evmlift/evmlift/blob/main/DESIGN.md
[lib]: https://github.com/evmlift/evmlift/tree/main/crates/evmlift
[cli]: https://github.com/evmlift/evmlift/tree/main/crates/evmlift-cli
[bench]: https://github.com/evmlift/evmlift/tree/main/crates/evmlift-bench
[corpus]: https://github.com/evmlift/evmlift/blob/main/corpus/README.md
[license]: https://github.com/evmlift/evmlift/blob/main/LICENSE
