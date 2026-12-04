# Rebalance epochs and positions on book self-play

Test whether more varied book starts change the best use of the training budget between unique positions and replay.

| Epochs | Paid positions | Budget (min) | Policy loss | WDL loss | Total loss |
|---:|---:|---:|---:|---:|---:|
| 10 | 1,412,800 | 59.9 | 1.85444 | 0.56010 | 2.41454 |
| 14 | 1,288,400 | 60.0 | 1.86077 | 0.55895 | 2.41972 |
| 18 | 1,172,000 | 59.4 | 1.85370 | 0.55935 | 2.41306 |
| 24 | 1,056,200 | 61.6 | 1.85421 | 0.55835 | 2.41256 |

![Held-out loss by epoch count](loss.svg)

| Candidate | Pairs | W/D/L | nElo (95% CI) |
|---|---:|---:|---:|
| 10 | 300 | 187/179/234 | -35.2 (-63.0, -7.3) |
| 14 | 300 | 224/189/187 | +27.0 (-0.8, +54.9) |
| 24 | 300 | 243/160/197 | +31.7 (+3.8, +59.5) |

![Playing strength by epochs](nelo.svg)

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| 24 epochs | 592 | 463/336/385 | +25.5 (+4.7, +46.0) | Passed |

Promoted 24 epochs.
