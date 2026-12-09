# Train the auxiliary heads on intermediate features

Test whether assigning the reply and square targets to intermediate representations frees the final features to specialize for play.

| Recipe | Positions | Budget (min) | Total held-out loss |
|---|---:|---:|---:|
| block-1 | 837,600 | 60.1 | 2.42839 |
| block-2 | 837,600 | 60.3 | 2.42564 |

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| block-2 | 403 | 250/266/290 | -19.5 (-43.9, +5.2) | Failed |

Kept the incumbent.
