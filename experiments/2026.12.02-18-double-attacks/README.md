# Count squares attacked twice

Test whether marking squares attacked by at least two pieces helps the model evaluate contested squares.

The two aggregate attack planes mark squares hit by two or more pieces of a color. The twelve piece-type planes still identify which types attack each square.

| Candidate | Positions | Budget (min) | Policy loss | WDL loss | Total loss |
|---|---:|---:|---:|---:|---:|
| Single attack | 1,195,000 | 61.4 | 1.79968 | 0.55961 | 2.35929 |
| Double attack | 1,195,000 | 61.4 | 1.80257 | 0.56064 | 2.36320 |

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| Gainer | 319 | 214/165/259 | -27.8 (-55.4, -0.0) | Failed |

Kept the original attack planes.
