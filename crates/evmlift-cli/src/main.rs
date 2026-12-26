mod host;

use evmlift::host::{Address, Outcome};
use evmlift::{Artifact, Options, compile, validate};
use host::MemoryHost;
use ruint::aliases::U256;
use std::process::ExitCode;
use tiny_keccak::{Hasher, Keccak};

const USAGE: &str = "\
Compiles a Solidity contract to native code.

usage: evmlift [OPTION...] run SOURCE CONTRACT CALL...
       evmlift [OPTION...] validate SOURCE CONTRACT

SOURCE is a Solidity file, or solc's standard JSON input if it ends in .json. CONTRACT is a name, or path:name.

run       Calls the contract, one transaction per CALL, in a state that starts empty and has no other contracts. CALL
          is a signature followed by its arguments, one word each, or calldata in hex. The constructor does not run:
          storage and immutables start as zero. The gas is what the contract used: without the costs of a transaction
          itself, and before the refund.

              evmlift run Counter.sol Counter 'add(uint256) 5' 'total()'

validate  Checks that no generated instruction can trap, or jumps or calls through data. Does not yet check that
          the generated code does the same as the bytecode.

options:
  --solc PATH        the compiler (default: solc)
  --gas AMOUNT       for each call (default: 30000000)
  --caller ADDRESS   who calls the contract (default: 0xca11)
  --address ADDRESS  of the contract (default: 0xc0de)";

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    match execute(&arguments) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("{message}");
            ExitCode::FAILURE
        }
    }
}

fn execute(arguments: &[String]) -> Result<(), String> {
    let mut options = Options::default();
    let (mut gas, mut caller, mut contract_address) = (30_000_000, address("0xca11")?, address("0xc0de")?);
    let arguments: Vec<&str> = arguments.iter().map(String::as_str).collect();
    let mut arguments = &arguments[..];
    while let [option, value, rest @ ..] = arguments
        && option.starts_with("--")
    {
        match *option {
            "--solc" => options.solc = value.into(),
            "--gas" => gas = value.parse().map_err(|e| format!("{value}: {e}"))?,
            "--caller" => caller = address(value)?,
            "--address" => contract_address = address(value)?,
            _ => return Err(format!("unknown option {option}\n\n{USAGE}")),
        }
        arguments = rest;
    }
    match *arguments {
        ["run", source, contract, ref calls @ ..] if !calls.is_empty() => {
            let calls = calls.iter().map(|call| Ok((*call, calldata(call)?))).collect::<Result<_, String>>()?;
            let artifact: Artifact<MemoryHost> =
                compile(&solc_input(source)?, contract, &options).map_err(|e| e.to_string())?;
            let program = artifact.bind(artifact.template()).map_err(|e| e.to_string())?;
            run(MemoryHost::new(contract_address, caller, artifact.template(), program), calls, gas)
        }
        ["validate", source, contract] => {
            let input = solc_input(source)?;
            let forbidden = validate::<MemoryHost>(&input, contract, &options).map_err(|e| e.to_string())?;
            if !forbidden.is_empty() {
                return Err(format!("forbidden instructions:\n{}", forbidden.join("\n")));
            }
            println!("no forbidden instructions");
            Ok(())
        }
        _ => Err(USAGE.into()),
    }
}

fn solc_input(path: &str) -> Result<String, String> {
    let source = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    if path.ends_with(".json") {
        return Ok(source);
    }
    let input = serde_json::json!({
        "language": "Solidity",
        "sources": { path: { "content": source } },
        "settings": { "viaIR": true, "optimizer": { "enabled": true } },
    });
    Ok(input.to_string())
}

fn run(mut host: MemoryHost, calls: Vec<(&str, Vec<u8>)>, gas: u64) -> Result<(), String> {
    for (call, input) in calls {
        let (result, logs) = host.transact(&input, gas);
        if matches!(result.outcome, Outcome::OutOfMemory | Outcome::InternalError) {
            return Err(format!("{call}: aborted with {:?}", result.outcome));
        }
        println!("{call}");
        // Only counts after a success.
        let refund = if result.outcome == Outcome::Success { result.refund } else { 0 };
        println!("  {:?}, {} gas, {refund} refund", result.outcome, gas - result.gas_left);
        if !result.output.is_empty() {
            println!("  output 0x{}", hex(&result.output));
        }
        for log in logs {
            let topics: Vec<_> = log.topics.iter().map(|topic| format!("{topic:#x}")).collect();
            println!("  log [{}] 0x{}", topics.join(", "), hex(&log.data));
        }
    }
    host.storage().iter().for_each(|(key, value)| println!("storage {key:#x}: {value:#x}"));
    Ok(())
}

fn calldata(call: &str) -> Result<Vec<u8>, String> {
    if let Some(hex) = call.strip_prefix("0x") {
        // `from_str_radix` alone would accept a sign.
        let byte = |i| u8::from_str_radix(hex.get(i..i + 2).filter(|s| !s.starts_with('+'))?, 16).ok();
        return (0..hex.len()).step_by(2).map(byte).collect::<Option<_>>().ok_or(format!("not hex: {call}"));
    }
    let mut words = call.split_whitespace();
    let mut data = keccak256(words.next().ok_or("an empty call")?.as_bytes())[..4].to_vec();
    for argument in words {
        data.extend(word(argument)?.to_be_bytes::<32>());
    }
    Ok(data)
}

fn word(text: &str) -> Result<U256, String> {
    text.parse().map_err(|e| format!("{text}: {e}"))
}

fn address(text: &str) -> Result<Address, String> {
    let bytes = word(text)?.to_be_bytes::<32>();
    if bytes[..12] != [0; 12] {
        return Err(format!("not an address: {text}"));
    }
    Ok(bytes[12..].try_into().unwrap())
}

fn keccak256(bytes: &[u8]) -> [u8; 32] {
    let (mut keccak, mut hash) = (Keccak::v256(), [0; 32]);
    keccak.update(bytes);
    keccak.finalize(&mut hash);
    hash
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}
