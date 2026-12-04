# Give the reply prediction less weight

Test whether reducing the auxiliary weight on predicting the opponent’s reply leaves more capacity for the playing heads.

| Candidate | Positions | Budget (min) | Policy loss | WDL loss | Total loss |
|---|---:|---:|---:|---:|---:|
| Incumbent | 1,195,000 | 61.4 | 1.79968 | 0.55961 | 2.35929 |
| weight-0.05 | 1,195,000 | 61.5 | 1.79947 | 0.55985 | 2.35932 |
| weight-0.09 | 1,195,000 | 61.5 | 1.80183 | 0.55973 | 2.36156 |

![Held-out loss by auxiliary reply loss weight](loss.svg)

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| weight-0.05 | 638 | 455/331/490 | -8.6 (-28.2, +11.3) | Failed |

Kept the incumbent recipe.
