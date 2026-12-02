# Route specialized weights directly on the GPU

Test whether selecting feed-forward weight pointers directly improves the playing strength available at matched inference time.

On five interleaved batch-256 benchmarks, direct routing reduced full-model latency by 5.9% relative to gathered matrices. All 220,796 predictions on 8,192 sampled boards matched exactly.

| Candidate | Self-play positions | Budget (s) | Policy loss | WDL loss | Total loss |
|---|---:|---:|---:|---:|---:|
| Current baseline | 1,016,000 | 3615 | 1.81483 | 0.59907 | 2.41390 |
| Candidate | 1,016,000 | 3605 | 1.82544 | 0.59999 | 2.42543 |

| Test | Pairs | Candidate visits | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---:|---|
| Gainer | 243 | 792 | 172/91/223 | -40.1 (-71.7, -8.3) | Failed |

Kept the incumbent architecture.
