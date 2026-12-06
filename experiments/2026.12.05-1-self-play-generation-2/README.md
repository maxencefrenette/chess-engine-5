# Self-play refresh, generation 2

Test whether training on a fresh generation of self-play from the promoted checkpoint gains playing strength.

Trained on 1,036,000 positions at a budget of 59.5 minutes.

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| Data refresh | 449 | 346/270/282 | +27.3 (+3.5, +50.8) | Passed |

Promoted the successor.

At one visit per move, the successor scored 1841/2429/1730 W/D/L over 3,000 fixed pairs, +8.6 (-0.2, +17.4) nElo (95% CI).
