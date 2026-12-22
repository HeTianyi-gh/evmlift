# Corpus findings

Measurements behind `DESIGN.md`. Coverage per project is in `REPORT.md`. "via-IR" is the corpus compiled via-IR by us;
"own build" is each project's default configuration. Counts marked * come from one-off scripts not yet in
`tools/corpus/`.

**Liftability**

| | objects (creation + runtime) | rejected | unresolved jumps |
|---|---:|---:|---:|
| via-IR, all builds | 6,136 | 0 | 0 |
| legacy, all builds | 4,352 | 665 (15.3%) | 11,992 |

- Block copies per stack shape: 530,655 → 631,358 (×1.19), at most 36 shapes for one block.
- Without `functionDebugData`: ×5.33, and 7.3% of runtime objects exceed 256 shapes.
- 967 blocks are never reached. Inspected samples are return labels of calls that never return.
- Legacy rejections include internal function pointers, which become data-dependent jumps.

**Holes and metadata** * (a contract built several times counts each time)

| | via-IR | own build |
|---|---:|---:|
| runtime objects | 3,675 | 3,246 |
| with immutables | 1,272 | 1,127 |
| immutable sites, all zero-filled `PUSH32` operands | 15,422 | 18,005 |
| library address sites, all `PUSH20` operands | 359 | 975 |
| verdicts changed by treating holes as unknown | 0 | 0 |
| metadata trailers found inside code | 0 | 0 |

Recompiling 12 builds (212 contracts) with a comment added to every source changed only bytes in metadata trailers
(142 contracts) or nothing (70 contracts, built without a metadata hash).

**Stack depth** * (accepted runtime contracts)

| | via-IR | own build |
|---|---:|---:|
| contracts | 2,305 | 2,391 |
| with recursion | 113 | 95 |
| functions needing the guard | 5.5% | 6.1% |
| deepest without recursion | 109 slots | 132 slots |

**SMT feasibility** * (Bitwuzla 0.11.1, hand-written models of the lowerings)

| add | sub | lt | slt | iszero | shl | mul |
|---:|---:|---:|---:|---:|---:|---|
| 39 ms | 910 ms | 79 ms | 86 ms | 0.5 ms | 133 ms | timeout at 120 s; carry accumulation alone 2.3 s |
