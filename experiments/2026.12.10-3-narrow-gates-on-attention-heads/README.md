# Narrow attention gates for each square

Test the [NanoGPT sparse attention gate](https://github.com/KellerJordan/modded-nanogpt/pull/117) by letting a few channels at each square scale each attention head, starting at unit scale.

| Recipe | Positions | Budget (min) | Total held-out loss | Playing parameters |
|---|---:|---:|---:|---:|
| Incumbent | 847,400 | 58.9 | 2.40654 | 147,251 |
| 4-inputs | 838,800 | 59.8 | 2.40405 | 147,283 |
| 12-inputs | 838,800 | 60.1 | 2.40547 | 147,347 |

The match benchmark at batch 256 measured 1.389 ms for the incumbent and 1.488 ms for 4-inputs. Visit ranges were 600–1000 and 560–933, respectively.

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| 4-inputs | 184 | 104/109/155 | -56.7 (-93.2, -20.2) | Failed |

Kept the incumbent.
