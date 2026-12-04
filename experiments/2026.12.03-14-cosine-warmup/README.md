# Change the cosine warmup

Test whether the mixed-depth dataset benefits from reaching the peak learning rate sooner or later.

| Candidate | Positions | Budget (min) | Policy loss | WDL loss | Total loss |
|---|---:|---:|---:|---:|---:|
| Incumbent | 1,195,000 | 61.4 | 1.79968 | 0.55961 | 2.35929 |
| warmup-1pct | 1,195,000 | 61.4 | 1.80431 | 0.56030 | 2.36461 |
| warmup-10pct | 1,195,000 | 61.3 | 1.80144 | 0.55982 | 2.36125 |

![Held-out loss by warmup (% of optimizer steps)](loss.svg)

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| warmup-10pct | 197 | 117/110/167 | -52.0 (-87.2, -16.8) | Failed |

Kept the incumbent recipe.
