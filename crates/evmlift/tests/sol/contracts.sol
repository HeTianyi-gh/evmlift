// SPDX-License-Identifier: MIT
pragma solidity ^0.8.17;

library Shares {
    function issue(uint256 amount, uint256 rate) external pure returns (uint256) {
        return amount * rate / 1e18;
    }
}

contract Token {
    mapping(address => uint256) public balanceOf;

    event Transfer(address indexed from, address indexed to, uint256 amount);
    error Insufficient(uint256 balance, uint256 amount);

    function mint(address to, uint256 amount) external {
        balanceOf[to] += amount;
        emit Transfer(address(0), to, amount);
    }

    function transferFrom(address from, address to, uint256 amount) external returns (bool) {
        if (amount == 7) return false;
        assert(amount != 8);
        uint256 balance = balanceOf[from];
        if (balance < amount) revert Insufficient(balance, amount);
        unchecked {
            balanceOf[from] = balance - amount;
        }
        balanceOf[to] += amount;
        emit Transfer(from, to, amount);
        return true;
    }
}

contract Vault {
    Token public immutable token;
    uint256 public immutable rate;
    uint256 private immutable alsoRate;
    mapping(address => uint256) public shares;
    bool private locked;

    event Deposit(address indexed from, uint256 amount, uint256 shares);
    error Failed(bytes reason);

    constructor(Token token_, uint256 rate_) payable {
        token = token_;
        rate = rate_;
        alsoRate = rate_;
    }

    function deposit(uint256 amount) external returns (uint256 minted) {
        require(!locked, "locked");
        locked = true;
        try token.transferFrom(msg.sender, address(this), amount) returns (bool ok) {
            require(ok, "the token refused");
        } catch (bytes memory reason) {
            revert Failed(reason);
        }
        minted = Shares.issue(amount, rate);
        shares[msg.sender] += minted;
        emit Deposit(msg.sender, amount, minted);
        locked = false;
    }

    function rates() external view returns (uint256, uint256) {
        return (rate, alsoRate);
    }

    // Only destroys the contract in the transaction that created it.
    function close(address payable to) external {
        selfdestruct(to);
    }
}

// Holds the creation code of `Vault`, and in it the address of `Shares`, as data.
contract Factory {
    Vault public last;

    function open(Token token, uint256 rate, uint256 salt) public payable returns (Vault vault) {
        vault = salt == 0
            ? new Vault{value: msg.value}(token, rate)
            : new Vault{value: msg.value, salt: bytes32(salt)}(token, rate);
        last = vault;
    }

    function openAndUse(Token token, uint256 rate, uint256 salt, uint256 amount)
        external
        payable
        returns (uint256 minted)
    {
        Vault vault = open(token, rate, salt);
        token.mint(address(this), 1000);
        try vault.deposit(amount) returns (uint256 shares) {
            minted = shares;
        } catch Error(string memory reason) {
            minted = bytes(reason).length;
        } catch {
            vault.close(payable(msg.sender));
        }
    }
}

library Math {
    error Overflow(uint256 a, uint256 b);

    function mulDiv(uint256 a, uint256 b, uint256 d) internal pure returns (uint256) {
        unchecked {
            uint256 lo = a * b;
            uint256 hi;
            assembly {
                let mm := mulmod(a, b, not(0))
                hi := sub(sub(mm, lo), lt(mm, lo))
            }
            if (hi == 0) return lo / d;
            if (d <= hi) revert Overflow(a, b);
            uint256 rem = mulmod(a, b, d);
            assembly {
                hi := sub(hi, gt(rem, lo))
                lo := sub(lo, rem)
            }
            uint256 twos = d & (~d + 1);
            assembly {
                d := div(d, twos)
                lo := div(lo, twos)
                twos := add(div(sub(0, twos), twos), 1)
            }
            lo |= hi * twos;
            uint256 inv = (3 * d) ^ 2;
            for (uint256 i = 0; i < 6; i++) inv *= 2 - d * inv;
            return lo * inv;
        }
    }
}

contract Pure {
    struct Item {
        uint128 key;
        int64 delta;
        bool flag;
        bytes3 tag;
    }

    enum Kind { A, B, C }

    error Bad(Item item, string why);

    function mulDiv(uint256 a, uint256 b, uint256 d) external pure returns (uint256) {
        return Math.mulDiv(a, b, d);
    }

    function checkedArithmetic(int256 a, int256 b, uint8 op) external pure returns (int256) {
        if (op % 6 == 0) return a + b;
        if (op % 6 == 1) return a - b;
        if (op % 6 == 2) return a * b;
        if (op % 6 == 3) return a / b;
        if (op % 6 == 4) return a % b;
        return int256(int40(a)) + int8(b);
    }

    function power(uint256 a, uint256 b) external pure returns (uint256 checkedPower, uint256 wrapped) {
        unchecked {
            wrapped = a ** b;
        }
        checkedPower = (a % 9) ** (b % 90);
    }

    function bits(uint256 x, uint256 n) external pure returns (uint256, int256, uint256, bytes1, int256) {
        return (x << n, int256(x) >> n, x >> (n % 256), bytes32(x)[n % 32], int256(int16(uint16(x))));
    }

    function sort(uint256 seed, uint256 n) external pure returns (uint256[] memory a) {
        a = new uint256[](n % 24);
        for (uint256 i = 0; i < a.length; i++) a[i] = uint256(keccak256(abi.encode(seed, i)));
        for (uint256 i = 1; i < a.length; i++) {
            uint256 v = a[i];
            uint256 j = i;
            for (; j > 0 && a[j - 1] > v; j--) a[j] = a[j - 1];
            a[j] = v;
        }
    }

    function structs(uint128 key, int64 delta, bool flag, uint256 n) external pure returns (Item[] memory items) {
        items = new Item[](n % 5);
        for (uint256 i = 0; i < items.length; i++) {
            bytes3 tag = bytes3(keccak256(abi.encodePacked(key, i)));
            items[i] = Item(key ^ uint128(i), delta + int64(int256(i)), !flag, tag);
        }
        if (n % 7 == 6) revert Bad(Item(key, delta, flag, "abc"), "a reason that is longer than thirty-two bytes");
    }

    function kinds(Kind k, uint256 x) external pure returns (string memory) {
        if (k == Kind.A) return "short";
        if (k == Kind.B) {
            return string(abi.encodePacked("x", bytes32(x), "a longer literal that needs more than one word"));
        }
        assert(x % 2 == 0);
        require(x % 4 == 0, "not a multiple of four");
        return "";
    }

    function decode(bytes calldata data) external pure returns (uint256 a, bytes memory b) {
        (a, b) = abi.decode(data, (uint256, bytes));
    }

    function applyTwice(uint256 x, uint256 n) external pure returns (uint256) {
        function(uint256) internal pure returns (uint256) f = n % 2 == 0 ? half : double;
        return f(f(x));
    }

    function half(uint256 x) internal pure returns (uint256) {
        return x / 2;
    }

    function double(uint256 x) internal pure returns (uint256) {
        return x * 2;
    }
}

// The arithmetic is unchecked so that nothing stops the recursion early.
contract Recursion {
    error Done(uint256 x);

    function sum(uint256 n) public pure returns (uint256) {
        unchecked {
            return n == 0 ? 0 : n + sum(n - 1);
        }
    }

    // Two functions that never return. The EVM stack can stay flat, while the native stack grows.
    function endless(uint256 n) external pure {
        a(n, 1);
    }

    function a(uint256 n, uint256 x) internal pure {
        unchecked {
            if (n == 0) revert Done(x);
            b(n - 1, x * 3 + 1, x);
        }
    }

    function b(uint256 n, uint256 x, uint256 y) internal pure returns (uint256, uint256) {
        unchecked {
            if (n == 0) revert Done(x ^ y);
            a(n - 1, x ^ n);
        }
    }

    // `f` never returns, but calls `g`, which can.
    function flat(uint256 n) external pure {
        if (n == 77) revert Done(g(3, n));
        f(n, 1);
    }

    function f(uint256 n, uint256 x) internal pure {
        unchecked {
            uint256 y = g(n, x * 3 + 1);
            revert Done(y);
        }
    }

    function g(uint256 n, uint256 x) internal pure returns (uint256) {
        unchecked {
            if (n == 0) return x;
            if (x % 5 == 4) x += 7;
            f(n - 1, x ^ n);
        }
    }

    // Each level fills its own EVM memory and checks it after the nested call.
    function nested(uint256 n) external returns (uint256 total) {
        uint256[] memory mine = new uint256[](3);
        (mine[0], mine[1], mine[2]) = (n, ~n, n * n);
        if (n > 0) total = n + this.nested(n - 1);
        assert(mine[0] == n && mine[1] == ~n && mine[2] == n * n);
    }
}
