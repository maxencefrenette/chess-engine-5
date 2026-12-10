# A sparse residual table for legal moves

Test whether the existing square-to-square policy benefits from a learned bias per legal move, either static or conditioned on a pooled board vector.

| Recipe | Positions | Budget (min) | Total held-out loss | Playing parameters |
|---|---:|---:|---:|---:|
| Incumbent | 847,400 | 58.9 | 2.40654 | 147,251 |
| rank-0 | 852,800 | 60.2 | 2.40615 | 151,347 |
| rank-8 | 852,800 | 62.6 | 2.40555 | 180,539 |

The match benchmark at batch 256 measured 1.386 ms for the incumbent and 1.423 ms for rank-8. Visit ranges were 600–1000 and 584–974, respectively.

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| rank-8 | 570 | 368/369/403 | -11.2 (-32.0, +9.9) | Failed |

Kept the incumbent.
