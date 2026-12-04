# Gate square features using the whole board

Test whether a position-wide channel gate adds useful capacity with little inference overhead.

A 64-wide MLP takes the mean square embedding and learns a per-channel multiplier initialized to one. At batch 256 the incumbent took 1.183 ms and the gated model took 1.246 ms (1.05×).

Trained on 1,172,000 positions in 59.4 budget minutes. Held-out total loss was 2.41306.

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| Time-matched gainer | 634 | 500/349/419 | +24.3 (+4.0, +44.2) | Passed |
| Successor non-regression vs candidate | 483 | 369/268/329 | +15.3 (-7.7, +37.9) | Passed |

Promoted the gated model.
