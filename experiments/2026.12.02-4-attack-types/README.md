# Attack maps by piece type

Test whether identifying which piece types attack each square improves on the two binary attack maps.

Added one plane per side and attacking piece type, for 768 extra input weights. In 32,768 sampled training boards, 26.5% of attacked square–side combinations had more than one attacking piece type.

| Candidate | Self-play positions | Budget (s) | Policy loss | WDL loss | Total loss |
|---|---:|---:|---:|---:|---:|
| Baseline | 1,016,000 | 3615 | 1.81483 | 0.59907 | 2.41390 |
| By piece type | 991,500 | 3516 | 1.80686 | 0.59612 | 2.40297 |

On 16,384 sampled held-out boards, policy loss fell by 0.0473 on the 1,204 defended captures and by 0.0015 on the 1,543 undefended captures, grouped by the most-visited move.

| Test | Pairs | Candidate visits | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---:|---|
| Gainer | 500 | 798 | 606/148/246 | +149.6 (+128.1, +171.2) | Passed |

The successor trained on 1,004,600 fresh positions in 59.9 minutes of budget.

| Test | Pairs | Candidate visits | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---:|---|
| Successor vs. candidate · non-regression | 242 | 800 | 225/84/175 | +40.2 (+8.4, +71.9) | Passed |

Promoted the piece-type attack maps.
