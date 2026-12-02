# Account for the strongest searched reply

Test whether considering the opponent’s strongest searched reply improves root move selection. Score each move as `(1 − w) × average value + w × worst reply value`, from the root player’s perspective. At both plies, a move needs at least 25% of the visit leader’s count. A move with no visited reply uses its average value.

Fixed gauntlet on 420 shared opening pairs.

| Reply weight (w) | Visits | W/D/L | nElo (95% CI) |
|---|---:|---:|---:|
| 0.35 | 800 | 350/202/288 | +34.8 (+11.3, +58.4) |
| 0.7 | 800 | 361/206/273 | +43.4 (+19.9, +67.0) |

![Playing strength by weight on the best reply](nelo.svg)

| Test | Pairs | Candidate visits | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---:|---|
| Gainer · 0.7 | 882 | 800 | 696/456/612 | +18.5 (+1.2, +35.3) | Passed |

Promoted 0.7 in playing search.
