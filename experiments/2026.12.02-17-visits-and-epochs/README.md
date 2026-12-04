# Give the two search depths different epoch counts

Test whether the deeper policy and value targets should be replayed more often when training on interleaved data.

| 400 / 800 epochs | Positions | Budget (min) | Policy loss | WDL loss | Total loss |
|---|---:|---:|---:|---:|---:|
| 18 / 18 | 1,195,000 | 61.4 | 1.79968 | 0.55961 | 2.35929 |
| 12 / 24 | 1,195,000 | 61.5 | 1.80263 | 0.56036 | 2.36299 |
| 24 / 12 | 1,195,000 | 61.3 | 1.80541 | 0.56042 | 2.36582 |
| 15 / 21 | 1,195,000 | 61.3 | 1.80274 | 0.56011 | 2.36285 |

![Held-out loss by epochs on 400-visit positions](loss.svg)

All candidates regressed on the common 800-visit holdout by more than one run-to-run standard deviation.
