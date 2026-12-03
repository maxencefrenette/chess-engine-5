# Interleave 400- and 800-visit positions

Isolate the effect of presentation order by training on the exact same examples as each 400-to-800-visit curriculum.

Every selected row was presented 18 times. The interleaved arms mixed individual examples within each epoch and used the same minibatch sizes, optimizer steps, learning rates and 800-visit holdout as their phased controls.

With the 50/50 mix, the 800-visit examples received 25.5% of the summed learning rate when placed last and 50.0% when interleaved. At 70% cheap data, those shares were 9.3% and 30.0%.

| 400-visit share | 400-visit positions | 800-visit positions | Updates | Phased total loss | Interleaved total loss | Difference |
|---:|---:|---:|---:|---:|---:|---:|
| 50% | 597,500 | 597,500 | 168,048 | 2.36993 | 2.35929 | -0.01064 |
| 70% | 905,000 | 387,900 | 181,836 | 2.37125 | 2.35788 | -0.01337 |
| 85% | 1,171,000 | 206,600 | 193,752 | 2.37385 | 2.36130 | -0.01255 |

Each interleaved checkpoint played its own phased control on the same 400 opening pairs.

| 400-visit share | Interleaved W/D/L | nElo (95% CI) |
|---:|---:|---:|
| 50% | 328/208/264 | +33.0 (+8.9, +57.1) |
| 70% | 325/208/267 | +29.9 (+5.7, +54.0) |
| 85% | 331/193/276 | +27.5 (+3.4, +51.6) |

![Interleaved against phased at each data mix](order.svg)

Interleaving gained +30.1 nElo on average across the three mixes (95% CI +17.1 to +43.1). The interval uses a jackknife over 40 blocks of ten shared opening pairs.

Interleaved candidates within two run-to-run standard deviations of the lowest held-out loss played 250 common opening pairs against the incumbent.

| 400-visit share | W/D/L | nElo (95% CI) |
|---:|---:|---:|
| 50% | 232/113/155 | +68.0 (+37.5, +98.5) |
| 70% | 210/120/170 | +32.1 (+1.6, +62.6) |
| 85% | 206/113/181 | +19.8 (-10.7, +50.3) |

| Test | Pairs | Candidate visits | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---:|---|
| Gainer vs. incumbent · 50% | 500 | 800 | 423/238/339 | +36.4 (+14.8, +57.9) | Passed |

The winning mix covered 1,195,000 positions from 18,540 games, compared with 1,004,900 positions from 8,550 games for the 800-only model. Generation plus training cost 61.4 and 60.0 minutes, respectively.

Promoted the 50/50 interleaved recipe. To repeat it, generate 11,100 games at 400 visits and 9,500 games at 800 visits with the promoted checkpoint, then select 597,500 training positions from each.
