# Share training updates across pawn-file patterns

Fit additive embeddings for disjoint groups of ranks alongside the full pawn-file table, folding the group weights into the playing checkpoint.

| Recipe | Positions | Budget (min) | Total held-out loss |
|---|---:|---:|---:|
| Incumbent | 858,400 | 59.7 | 2.38876 |
| 2-rank groups | 852,000 | 59.7 | 2.38858 |
| 3-rank groups | 852,000 | 59.9 | 2.38866 |

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| 2-rank groups | 3,326 | 2238/2234/2180 | +6.1 (-3.5, +16.8) | Failed |

Kept the incumbent.

The table groups every seventeenth held-out position by the training frequency of its rarest pawn-file pattern.

| Training occurrences | Positions | Incumbent total loss | Candidate total loss |
|---|---:|---:|---:|
| Under 1,000 | 181 | 2.48092 | 2.46489 |
| 1,000 or more | 8,437 | 2.38420 | 2.37958 |
