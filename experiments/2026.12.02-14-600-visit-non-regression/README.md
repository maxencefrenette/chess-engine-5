# Uniform 600-visit self-play

Test whether training exclusively on 600-visit searches can replace the 50/50 mix of 400- and 800-visit searches.

Both models trained on 1,195,000 positions from 18,540 games for 18 epochs, with the same teacher, game seeds and learning-rate schedule. The mix used 61m 26s of budget and uniform 600 used 61m 55s.

| Test | Pairs | 600-only W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| Non-regression [−15, 0] vs. 400/800 | 113 | 52/56/118 | -123.1 (-171.4, -74.7) | Failed |
| Fixed vs. 400/800 | 125 | 83/48/119 | -58.1 (-101.3, -14.8) | Completed |
| Fixed vs. 800 only | 250 | 164/125/211 | -39.4 (-69.9, -8.8) | Completed |

The fixed matches used fresh opening seeds. Kept the interleaved 400/800 baseline.

| Held-out visits | Positions | 400/800 total loss | 600-only total loss |
|---:|---:|---:|---:|
| 400 | 153,590 | 2.28888 | 2.30526 |
| 600 | 293,230 | 2.33730 | 2.35302 |
| 800 | 136,925 | 2.35929 | 2.37800 |

The mix had lower policy and WDL losses at all three depths, including on the 600-only model’s own held-out games. The largest total-loss gap was at plies 25–79 (0.0254–0.0292), where over 99.9% of positions were new to both models.

The mixed games also covered more openings. After four moves per side, they had reached 6,689 distinct move sequences versus 6,354 for uniform 600. The most common sequence accounted for 15.7% and 18.5% of games, respectively. Changing search depth changed both the positions reached and the targets learned from them.
