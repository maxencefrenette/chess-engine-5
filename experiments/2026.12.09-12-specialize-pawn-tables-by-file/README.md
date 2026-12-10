# Specialize pawn-pattern tables by file

Give central and flank pawn structures separate learned vectors while still reading only one table row per file. Mirror file groups across the center.

| Recipe | Positions | Budget (min) | Total held-out loss | Playing parameters |
|---|---:|---:|---:|---:|
| Incumbent | 847,400 | 58.9 | 2.40654 | 147,251 |
| 2-tables | 856,800 | 59.6 | 2.40543 | 158,915 |
| 4-tables | 856,800 | 59.6 | 2.40600 | 182,243 |

The match benchmark at batch 256 measured 1.394 ms for the incumbent and 1.396 ms for 2-tables. Visit ranges were 600–1000 and 599–998, respectively.

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| 2-tables | 325 | 197/214/239 | -27.1 (-54.4, +0.5) | Failed |

Kept the incumbent.
