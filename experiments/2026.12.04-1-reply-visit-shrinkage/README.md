# Weight the strongest reply by its visit count

Test whether the strongest searched reply deserves less weight when its value is based on few visits. Multiply its usual blend by `N / (N + k)`, where N counts visits to that reply.

| Candidate | Pairs | W/D/L | nElo (95% CI) |
|---|---:|---:|---:|
| 4 | 400 | 268/262/270 | -1.7 (-25.8, +22.4) |
| 12 | 400 | 255/270/275 | -15.0 (-39.1, +9.1) |
| 32 | 400 | 258/273/269 | -7.4 (-31.5, +16.7) |

![Playing strength by reply half-weight visits](nelo.svg)

All candidates scored below the incumbent in the gauntlet.
