# Peak learning rate on the refreshed data

Retune the peak learning rate for the wider feed-forward layer on the refreshed dataset.

| Peak learning rate | Self-play positions | Budget (s) | Policy loss | WDL loss | Total loss |
|---|---:|---:|---:|---:|---:|
| 0.0028 (baseline) | 1,023,100 | 3609 | 1.77875 | 0.55527 | 2.33402 |
| 0.0019 | 1,023,100 | 3596 | 1.78340 | 0.55545 | 2.33886 |
| 0.0036 | 1,023,100 | 3600 | 1.79120 | 0.55699 | 2.34819 |

![Held-out loss by peak learning rate](loss.svg)

Both candidates increased held-out loss by more than the measured run-to-run standard deviation of 0.002496. Kept 0.0028.
