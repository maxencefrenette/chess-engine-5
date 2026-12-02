# Hyperball Adam

Test whether Hyperball Adam can replace AdamW and eliminate weight decay. The learning-rate sweep was centered on 0.003158, the median relative update across the four trunk projections and the square embedding at the end of AdamW warmup. Hyperball Adam fixes nonzero projection matrices at their initial Frobenius norm and uses ordinary Adam for the other parameters. [Hyperball optimizer definition](https://arxiv.org/abs/2606.16899)

| Candidate | Self-play positions | Budget (s) | Policy loss | WDL loss | Total loss |
|---|---:|---:|---:|---:|---:|
| AdamW | 1,023,100 | 3609 | 1.77875 | 0.55527 | 2.33402 |
| 0.001579 | 971,900 | 3688 | 1.78234 | 0.55623 | 2.33857 |
| 0.003158 | 971,900 | 3676 | 1.78173 | 0.55713 | 2.33886 |
| 0.006316 | 971,900 | 3681 | 1.79400 | 0.55844 | 2.35244 |

![Held-out total loss by peak learning rate](loss.svg)

| Test | Pairs | Candidate visits | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---:|---|
| Non-regression | 166 | 800 | 107/46/179 | -81.8 (-120.9, -42.7) | Failed |

Kept AdamW.
