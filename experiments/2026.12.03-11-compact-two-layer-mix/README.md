# Train a compact two-layer model on interleaved self-play

Test whether a 48-wide model with two layers and two heads is stronger than the one-layer incumbent at matched inference time.

| Candidate | Positions | Budget (min) | Policy loss | WDL loss | Total loss |
|---|---:|---:|---:|---:|---:|
| Incumbent | 1,195,000 | 61.4 | 1.79968 | 0.55961 | 2.35929 |
| 2 layers, width 48, FFN 192 | 976,000 | 60.2 | 1.79746 | 0.55745 | 2.35491 |

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| Time-matched gainer | 232 | 137/142/185 | -43.4 (-76.1, -10.6) | Failed |

Visit ranges were [600, 1000] for the incumbent and [462, 769] for the candidate.

Kept the incumbent.
