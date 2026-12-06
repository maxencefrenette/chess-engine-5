# Scale first-play urgency by outcome uncertainty

Test whether subtracting a fraction of the parent WDL standard deviation gives unvisited moves a better initial value.

| Candidate | Pairs | W/D/L | nElo (95% CI) |
|---|---:|---:|---:|
| 0.2 standard deviations | 300 | 206/189/205 | +0.7 (-27.1, +28.6) |
| 0.35 standard deviations | 300 | 141/195/264 | -94.3 (-122.1, -66.4) |

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| 0.2 standard deviations | 1,358 | 893/922/901 | +1.1 (-12.7, +15.6) | Failed |

Kept the incumbent search.
