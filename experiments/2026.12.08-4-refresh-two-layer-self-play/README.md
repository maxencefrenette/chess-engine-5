# Refresh self-play with the two-layer checkpoint

Test the validated successor against the promoted teacher under the data-refresh bounds on new openings.

The architecture trial had generated the data and trained this checkpoint on 784,000 fresh positions for 20 epochs (60.9 budget minutes). The fresh match had a 476-pair cap.

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| Data refresh | 476 | 337/325/290 | +21.4 (-0.8, +43.5) | Inconclusive |

Kept the two-layer teacher.
