mod host;

use evmlift::host::{Address, Outcome};
use evmlift::{Artifact, Error, Options, compile, validate, validate_deployed};
use host::{MemoryHost, keccak256};
use ruint::aliases::U256;
use std::process::ExitCode;

const USAGE: &str = "\
Compiles a contract to native code, from its deployed bytecode or from Solidity.

usage: evmlift [OPTION...] run CODE CALL...
       evmlift [OPTION...] run SOURCE CONTRACT CALL...
       evmlift [OPTION...] validate CODE
       evmlift [OPTION...] validate SOURCE CONTRACT

CODE is a file that ends in .hex, with deployed bytecode as eth_getCode returns it. SOURCE is a Solidity file, or solc's
standard JSON input if it ends in .json. CONTRACT is a name, or path:name.

run       Calls the contract, one transaction per CALL, in a state that starts empty and has no other contracts. CALL
          is a signature followed by its arguments, one word each, or calldata in hex. The constructor does not run:
          storage starts as zero, and so do the immutables of a SOURCE. The gas is what the contract used: without the
          costs of a transaction itself, and before the refund.

              evmlift run token.hex 'totalSupply()'
              evmlift run Counter.sol Counter 'add(uint256) 5' 'total()'

validate  Checks that no generated instruction can trap, or jumps or calls through data. Does not yet check that
          the generated code does the same as the bytecode.

options:
  --solc PATH        the compiler for a SOURCE (default: solc)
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
    let is_code = |path: &str| path.ends_with(".hex");
    let (artifact, code, calls): (Artifact<MemoryHost>, _, _) = match *arguments {
        ["run", path, ref calls @ ..] if is_code(path) && !calls.is_empty() => {
            let (calls, code) = (all_calldata(calls)?, deployed_code(path)?);
            (Artifact::from_deployed(&code, &options).map_err(|e| e.to_string())?, code, calls)
        }
        ["run", source, contract, ref calls @ ..] if !is_code(source) && !calls.is_empty() => {
            let calls = all_calldata(calls)?;
            let artifact = compile(&solc_input(source)?, contract, &options).map_err(|e| e.to_string())?;
            let code = artifact.template().to_vec();
            (artifact, code, calls)
        }
        ["validate", path] if is_code(path) => {
            return report(validate_deployed::<MemoryHost>(&deployed_code(path)?, &options));
        }
        ["validate", source, contract] if !is_code(source) => {
            return report(validate::<MemoryHost>(&solc_input(source)?, contract, &options));
        }
        _ => return Err(USAGE.into()),
    };
    let program = artifact.bind(&code).map_err(|e| e.to_string())?;
    run(MemoryHost::new(contract_address, caller, &code, program), calls, gas)
}

fn report(forbidden: Result<Vec<String>, Error>) -> Result<(), String> {
    let forbidden = forbidden.map_err(|e| e.to_string())?;
    if !forbidden.is_empty() {
        return Err(format!("forbidden instructions:\n{}", forbidden.join("\n")));
    }
    println!("no forbidden instructions");
    Ok(())
}

fn deployed_code(path: &str) -> Result<Vec<u8>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let text = text.trim();
    let digits = text.strip_prefix("0x").or(text.strip_prefix("0X")).unwrap_or(text);
    match bytes(digits).ok_or(format!("{path}: not bytecode in hex"))? {
        code if code.is_empty() => Err(format!("{path}: no code, as for an address without a contract")),
        code if code.len() == 23 && code.starts_with(&[0xef, 0x01, 0x00]) => {
            Err(format!("{path}: only delegates to 0x{} (EIP-7702): use the code of that address", hex(&code[3..])))
        }
        code => Ok(code),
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

/// `None` if the text is not hex.
fn bytes(hex: &str) -> Option<Vec<u8>> {
    // `from_str_radix` alone would accept a sign.
    let byte = |i| u8::from_str_radix(hex.get(i..i + 2).filter(|s| !s.starts_with('+'))?, 16).ok();
    (0..hex.len()).step_by(2).map(byte).collect()
}

fn all_calldata<'a>(calls: &[&'a str]) -> Result<Vec<(&'a str, Vec<u8>)>, String> {
    calls.iter().map(|call| Ok((*call, calldata(call)?))).collect()
}

fn calldata(call: &str) -> Result<Vec<u8>, String> {
    if let Some(hex) = call.strip_prefix("0x") {
        return bytes(hex).ok_or(format!("not hex: {call}"));
    }
    let mut words = call.split_whitespace();
    let signature = words.next().filter(|word| word.contains('('));
    let signature = signature.ok_or(format!("neither a signature, such as 'total()', nor calldata in hex: {call}"))?;
    let mut data = keccak256(signature.as_bytes())[..4].to_vec();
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

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}
