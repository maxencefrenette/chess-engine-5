# Capacity in the Smolgen attention bias

Test whether adding capacity to the network that generates square-to-square attention biases improves playing strength at time-matched visits.

| Candidate | Self-play positions | Budget (s) | Policy loss | WDL loss | Total loss |
|---|---:|---:|---:|---:|---:|
| Baseline | 1,023,100 | 3586 | 1.78071 | 0.55559 | 2.33630 |
| hidden 128 | 1,023,100 | 3608 | 1.78012 | 0.55577 | 2.33589 |
| rank 16 | 1,023,100 | 3610 | 1.78603 | 0.55726 | 2.34329 |
| hidden 128, rank 16 | 1,023,100 | 3599 | 1.77719 | 0.55533 | 2.33252 |

The baseline uses 64 hidden units. Rank counts the learned attention-bias templates each head can mix, eight in the baseline.

Fixed gauntlet on 360 shared opening pairs.

| Candidate | Visits | W/D/L | nElo (95% CI) |
|---|---:|---:|---:|
| hidden 128 | 800 | 272/154/294 | -12.9 (-38.3, +12.5) |
| rank 16 | 800 | 260/148/312 | -30.1 (-55.5, -4.7) |
| hidden 128, rank 16 | 799 | 290/143/287 | +1.7 (-23.7, +27.1) |

| Test | Pairs | Candidate visits | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---:|---|
| Gainer · hidden 128, rank 16 | 1,156 | 800 | 913/470/929 | -0.3 (-15.0, +15.1) | Failed |

Kept the baseline.
