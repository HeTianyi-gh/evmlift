// SPDX-License-Identifier: MIT
pragma solidity ^0.8.17;
library Lib { function f(uint256 a) external pure returns (uint256) { return a * 3; } }
// comment 51
contract First { uint256 public x = 1; }
contract Second { address public lib; constructor() payable { lib = address(Lib); } }
contract Factory {
    function first() external returns (address) { return address(new First()); }
    function second() external returns (address) { return address(new Second()); }
}
