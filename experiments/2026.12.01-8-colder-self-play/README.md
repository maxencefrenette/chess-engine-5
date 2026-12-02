# Colder moves after ply 25

Test whether reducing the late self-play temperature from 0.5 to 0.3 produces a stronger successor.

Generated 1,747,049 positions in 12,500 games. Trained the successor on 1,051,500 positions for 18 epochs in a 60.0-minute budget.

| Test | Pairs | Candidate visits | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---:|---|
| Gainer | 1,793 | 800 | 1439/714/1433 | +3.1 (-9.1, +16.2) | Failed |

Kept late temperature 0.5 and the playing checkpoint.
