# Select neighboring positions for reply supervision

Test whether selecting short spans of positions supplies more played-move WDL and reply-policy targets per paid position.

| Recipe | Positions | Budget (min) | Total held-out loss |
|---|---:|---:|---:|
| span-2 | 875,600 | 60.0 | 2.43503 |
| span-4 | 874,000 | 60.1 | 2.42368 |

Reply targets covered 66.2% at span 2 and 82.7% at span 4 of selected positions.

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| span-4 | 2,281 | 1524/1537/1501 | +4.6 (-6.3, +16.5) | Failed |

Kept the incumbent.
