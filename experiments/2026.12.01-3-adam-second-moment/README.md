# AdamW second-moment decay

Test whether a shorter memory for squared gradients improves the refreshed baseline.

| Candidate | Self-play positions | Budget (s) | Policy loss | WDL loss | Total loss |
|---|---:|---:|---:|---:|---:|
| Baseline | 1,023,100 | 3586 | 1.78071 | 0.55559 | 2.33630 |
| 0.98 | 1,023,100 | 3610 | 1.79259 | 0.55815 | 2.35074 |
| 0.995 | 1,023,100 | 3611 | 1.78526 | 0.55587 | 2.34113 |

![Held-out loss by AdamW second-moment decay](loss.svg)

Both candidates increased held-out loss by more than the measured run-to-run standard deviation of 0.002496. Kept β₂ at 0.999.
