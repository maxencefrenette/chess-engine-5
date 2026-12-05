# Remove Smolgen from the gated transformer

Test whether the board-wide channel gate lets us remove Smolgen’s attention-bias generator.

| Recipe | Positions | Budget (min) | Total held-out loss |
|---|---:|---:|---:|
| no-smolgen | 1,062,800 | 57.4 | 2.44766 |

Inference at batch 256 took 1.245 ms for the incumbent and 1.184 ms for the candidate. Time-matched visit ranges were 600–1000 and 631–1051, respectively.

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| no-smolgen | 184 | 101/100/167 | -73.3 (-110.2, -36.3) | Failed |

Kept the incumbent.
