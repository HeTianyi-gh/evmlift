//! Runs the program on the contracts that evmlift's own tests use. Needs solc, and fails without it.

use std::path::Path;
use std::process::Command;

const SOLC: &str = "0.8.35";

/// Exit code, output and errors.
fn evmlift(arguments: &[&str]) -> (i32, String, String) {
    let repository = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let in_home = std::env::home_dir().unwrap().join(".local/share");
    let paths = [repository.join("corpus/tools"), in_home].map(|dir| dir.join(format!("svm/{SOLC}/solc-{SOLC}")));
    let solc = paths.iter().find(|path| path.exists());
    let solc = solc.unwrap_or_else(|| panic!("no solc {SOLC}: run tools/corpus/toolchain.py or `svm install {SOLC}`"));
    let mut program = Command::new(env!("CARGO_BIN_EXE_evmlift"));
    let output = program.arg("--solc").arg(solc).args(arguments).current_dir(repository).output().unwrap();
    let text = |bytes| String::from_utf8(bytes).unwrap();
    (output.status.code().unwrap(), text(output.stdout), text(output.stderr))
}

const CONTRACTS: &str = "crates/evmlift/tests/sol/contracts.sol";

#[test]
fn calls_share_their_state() {
    let mint = "mint(address,uint256) 0xca11 1000";
    let transfer = "transferFrom(address,address,uint256) 0xca11 5";
    let (succeeds, reverts) = (format!("{transfer} 400"), format!("{transfer} 601"));
    let balance_of_5 = "0x70a082310000000000000000000000000000000000000000000000000000000000000005";
    let found = evmlift(&["run", CONTRACTS, "Token", mint, &succeeds, &reverts, balance_of_5]);
    let expected = format!(
        "{mint}
  Success, 24274 gas, 0 refund
  log [0xddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef, 0x0, \
       0xca11] 0x{:064x}
{succeeds}
  Success, 29569 gas, 0 refund
  output 0x{:064x}
  log [0xddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef, \
       0xca11, 0x5] 0x{:064x}
{reverts}
  Revert, 2562 gas, 0 refund
  output 0xe8620800{:064x}{:064x}
{balance_of_5}
  Success, 2438 gas, 0 refund
  output 0x{:064x}
storage 0x2b232c97452f0950c94e2539fdc7e69d21166113cf7a9bcb99b220a3fe5d720a: 0x190
storage 0xd3c26fb8f6b922af8aaedd18256e5786d5f081758a69c2e562570d2e7523e633: 0x258
",
        1000, 1, 400, 600, 601, 400
    );
    assert_eq!(found, (0, expected, String::new()));
}

#[test]
fn a_contract_calls_itself() {
    let (code, output, _) = evmlift(&["run", CONTRACTS, "Recursion", "nested(uint256) 5"]);
    assert_eq!((code, output.contains(&format!("output 0x{:064x}", 15))), (0, true), "{output}");
}

/// Calls the contract `Test` with these functions.
fn run_test_contract(name: &str, functions: &str, arguments: &[&str]) -> (i32, String, String) {
    let source = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    std::fs::write(&source, format!("contract Test {{ {functions} }}")).unwrap();
    let (options, calls) = arguments.split_at(arguments.iter().position(|a| a.ends_with(')')).unwrap());
    evmlift(&[options, &["run", source.to_str().unwrap(), "Test"], calls].concat())
}

#[test]
fn gas_and_addresses_can_be_chosen() {
    let function = "function f() external view returns (address, address, uint256) {
        return (address(this), msg.sender, gasleft() / 10000);
    }";
    let arguments = ["--address", "0x123456", "--gas", "55000", "--caller", "0x789", "f()"];
    let (code, output, _) = run_test_contract("Chosen.sol", function, &arguments);
    let expected = format!("output 0x{:064x}{:064x}{:064x}", 0x123456, 0x789, 5);
    assert_eq!((code, output.contains(&expected)), (0, true), "{output}");
}

#[test]
fn a_failed_call_is_undone() {
    let functions = "uint256 x;
        function clearAndRevert() external { x = 0; require(gasleft() == 0); }
        function outer() external { x = 5; try this.inner() {} catch {} }
        function inner() external { x = 6; revert(); }";
    let (code, output, _) = run_test_contract("Undone.sol", functions, &["outer()", "clearAndRevert()"]);
    let reverted = output.lines().find(|line| line.starts_with("  Revert,")).unwrap();
    assert_eq!((code, reverted.ends_with(" gas, 0 refund")), (0, true), "{output}");
    assert!(output.ends_with("storage 0x0: 0x5\n"), "{output}");
}

#[test]
fn accounts_without_code() {
    // Address 0 is an ordinary account. Address 1 is a precompiled contract, so it is warm from the start.
    let functions = "function zero() external returns (bool ok) { (ok, ) = address(0).call(''); }
        function balances() external view returns (bool) {
            uint256 start = gasleft();
            uint256 sum = address(1).balance;
            uint256 middle = gasleft();
            sum += address(2000).balance;
            return sum == 0 && start - middle < 200 && middle - gasleft() > 2600;
        }";
    let (code, output, _) = run_test_contract("Empty.sol", functions, &["zero()", "balances()"]);
    assert_eq!((code, output.matches(&format!("output 0x{:064x}", 1)).count()), (0, 2), "{output}");
}

#[test]
fn an_aborted_call_is_an_error() {
    let open = "open(address,uint256,uint256) 1 1 1";
    let (code, output, errors) = evmlift(&["run", CONTRACTS, "Factory", open]);
    assert_eq!((code, &output[..]), (1, ""));
    assert!(errors.contains("creates another") && errors.contains("InternalError"), "{errors}");
}

#[test]
fn validation() {
    let expected = (0, "no forbidden instructions\n".into(), String::new());
    assert_eq!(evmlift(&["validate", CONTRACTS, "Vault"]), expected);
    assert_eq!(evmlift(&["validate", "crates/evmlift/tests/sol/Factory.hex"]), expected);
}

/// The path of a new file.
fn file(name: &str, content: &str) -> String {
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    std::fs::write(&path, content).unwrap();
    path.to_str().unwrap().into()
}

#[test]
fn deployed_bytecode_keeps_its_immutables() {
    // Returns an immutable. With and without 0x, as tools print it.
    let code = format!("7f{:064x}5f5260205ff3", 42);
    for (name, code) in [("Prefix.hex", format!("0x{code}\n")), ("Plain.hex", code)] {
        let found = evmlift(&["run", &file(name, &code), "0x"]);
        assert_eq!(found, (0, format!("0x\n  Success, 16 gas, 0 refund\n  output 0x{:064x}\n", 42), String::new()));
    }
}

#[test]
fn only_a_whole_delegation_delegates() {
    let found = evmlift(&["--gas", "9", "run", &file("Short.hex", "0xef0100"), "a()"]);
    assert_eq!(found, (0, "a()\n  Halt, 9 gas, 0 refund\n".into(), String::new()));
}

#[test]
fn mistakes_are_explained() {
    let (stop, empty, odd) = (file("Stop.hex", "0x00"), file("Empty.hex", "0x\n"), file("Odd.hex", "0x600"));
    let (refused, delegation) = (file("Refused.hex", "0X3356"), format!("0xef0100{}", "12".repeat(20)));
    let delegation = file("Delegation.hex", &delegation);
    for (arguments, message) in [
        (&["run", CONTRACTS, "Token"][..], "usage:"),
        (&["run", CONTRACTS, "Token", "0x123"], "not hex: 0x123"),
        (&["run", CONTRACTS, "Token", "balanceOf(address) five"], "five: "),
        (
            &["--caller", "0x10000000000000000000000000000000000000000", "run", CONTRACTS, "Token", "a()"],
            "not an address",
        ),
        (&["--gas", "lots", "run", CONTRACTS, "Token", "a()"], "lots: "),
        (&["--unknown", "1", "run", CONTRACTS, "Token", "a()"], "unknown option --unknown"),
        (&["run", CONTRACTS, "Token", "0x+1+2"], "not hex: 0x+1+2"),
        (&["validate", CONTRACTS, "Nothing"], "0 contracts have this name"),
        (&["validate", "Nothing.sol", "Nothing"], "Nothing.sol: "),
        (&["run", &stop], "usage:"),
        (&["validate", &stop, "Token"], "usage:"),
        (&["run", &stop, "Token", "a()"], "neither a signature, such as 'total()', nor calldata in hex: Token"),
        (&["run", &empty, "a()"], "Empty.hex: no code"),
        (&["validate", &odd], "Odd.hex: not bytecode in hex"),
        (&["run", &refused, "a()"], "not liftable; UnresolvedJump"),
        (&["run", &delegation, "a()"], "only delegates to 0x1212121212121212121212121212121212121212"),
        (&["run", "Nothing.hex", "a()"], "Nothing.hex: "),
    ] {
        let (code, output, errors) = evmlift(arguments);
        assert_eq!((code, &output[..]), (1, ""), "{arguments:?}");
        assert!(errors.contains(message), "{arguments:?}: {errors}");
    }
}
