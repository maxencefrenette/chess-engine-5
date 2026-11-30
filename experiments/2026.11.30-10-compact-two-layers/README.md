# Two-layer attention with fewer heads

Test a second transformer layer while reducing the number of attention score matrices from four to two per layer. Each block uses Smolgen. Width and feed-forward size are shown as width × FFN.

| Candidate | Self-play positions | Budget (s) | Policy loss | WDL loss | Total loss |
|---|---:|---:|---:|---:|---:|
| Baseline | 994,000 | 3603 | 1.63366 | 0.64706 | 2.28072 |
| 48x192 | 915,300 | 3771 | 1.62788 | 0.64689 | 2.27477 |
| 64x128 | 891,900 | 3682 | 1.63364 | 0.64863 | 2.28227 |
| 64x192 | 880,700 | 3616 | 1.64754 | 0.64707 | 2.29460 |

The 64×192 arm also lowers the peak learning rate from 0.0028 to 0.0022.

Training finished for all three candidates. The gauntlet was stopped to investigate the self-play refresh. No promotion decision was made.
