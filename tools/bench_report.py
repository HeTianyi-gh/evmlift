#!/usr/bin/env python3
"""Compare two outputs of `evmlift-bench bench`: bench_report.py BEFORE AFTER. Prints a Markdown table."""
import re, sys


def read(path):
    text = open(path).read()
    numbers = {"compile": float(re.search(r"^run=warmup +engine=hybrid .* compile=([\d.]+)ms", text, re.M)[1])}
    for engine, *times in re.findall(r"^engine=(\w+) +min=([\d.]+)ms +max=([\d.]+)ms .* p50=([\d.]+)ms", text, re.M):
        numbers |= {f"run, {engine}, {name}": float(time) for name, time in zip(("min", "max", "p50"), times)}
    return numbers, re.search(r"^.* ran natively .*", text, re.M)[0]


(before, before_native), (after, after_native) = map(read, sys.argv[1:])
print("| | before | after | difference |\n|---|--:|--:|--:|")
for name, old in before.items():
    new = after[name]
    print(f"| {name} | {old:.1f} ms | {new:.1f} ms | {100 * (new / old - 1):+.1f}% |")
print(f"\nBefore: {before_native}  \nAfter: {after_native}\n")
print("The revm rows do not depend on evmlift. Their differences show how much the machine's speed varied.")
