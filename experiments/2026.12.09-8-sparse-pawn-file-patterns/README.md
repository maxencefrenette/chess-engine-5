# Look up the pawn structure on each file

Encode each file as six base-three digits (empty, friendly pawn, enemy pawn) and look up eight vectors per position from a shared 729-entry table.

| Recipe | Positions | Budget (min) | Total held-out loss | Playing parameters |
|---|---:|---:|---:|---:|
| Incumbent | 868,000 | 59.9 | 2.40311 | 134,563 |
| width-16 | 847,400 | 58.9 | 2.40654 | 147,251 |
| width-48 | 847,400 | 58.7 | 2.41499 | 172,627 |

The match benchmark at batch 256 measured 1.386 ms for the incumbent and 1.448 ms for width-16. Visit ranges were 600–1000 and 574–957, respectively.

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| width-16 | 1,156 | 846/716/750 | +15.6 (+0.0, +30.4) | Passed |

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| Successor vs candidate | 752 | 516/502/486 | +6.3 (-12.5, +24.6) | Passed |

The successor trained on 838,800 positions from the candidate’s self-play and used 60.1 budget minutes. The promoted checkpoint is the original width-16 candidate.

On 8,186 held-out positions, replacing every learned pawn vector with its training-frequency-weighted mean raised policy loss from 1.8339 to 1.8685 and WDL loss from 0.5737 to 0.5882. Keeping the 50 most frequent patterns intact covered 99.0% of training lookups and recovered nearly all of that held-out performance (policy 1.8350, WDL 0.5741).
