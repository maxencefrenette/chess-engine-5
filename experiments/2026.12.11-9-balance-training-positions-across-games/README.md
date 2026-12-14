# Reduce the influence of long games on position selection

Test whether giving positions from shorter games a higher sampling weight improves play. Each position’s sampling weight was proportional to `game_length^(-exponent)`, with draws made without replacement.

| Recipe | Positions | Budget (min) | Total held-out loss |
|---|---:|---:|---:|
| Exponent 0.5 | 833,200 | 59.5 | 2.39128 |
| Exponent 1.0 | 833,200 | 58.5 | 2.39629 |

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| Exponent 0.5 | 744 | 539/488/461 | +21.4 (+2.6, +39.7) | Passed |

At the same 833,200-position count, square-root weighting reduced the share from the longest quarter of games from 43.9% to 35.9%. Mean selected ply fell from 115.4 to 106.2. The share with a selected next position, which supplies the reply target, rose from 29.7% to 31.2%. Overall held-out loss rose from 2.38807 to 2.39128 despite the match gain.

The initial speed check was sensitive to checkpoint order. Across 31 counterbalanced measurements, the candidate-to-baseline time ratio was 1.0001. Both models played at the same visit budget.

Promoted exponent 0.5.
