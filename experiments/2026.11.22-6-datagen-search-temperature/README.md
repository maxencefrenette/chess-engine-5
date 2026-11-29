# Search prior temperature in self-play

Test whether softer search priors made successive generations weaker at the 60-minute training budget.

All initial arms used the same teacher, seed, 10,000 games, 1,000 root visits, move-sampling schedule, and 18 epochs. The 2.00 arm reuses the failed refresh. Every match used parent-based first-play, prior temperature 2.00 and 800 visits per side, with inference speed checked. Unqualified temperatures in the match tables use parent-based first-play.

| Datagen prior temperature | Unvisited move value | Unique training positions | Budget (s) | Evaluated leaves/position | Top move visit share | Policy target entropy (nats) |
|---:|---|---:|---:|---:|---:|---:|
| 2.00 | Parent Q − 0.15 | 876,800 | 3595.8 | 620.6 | 44.2% | 1.695 |
| 1.35 | Parent Q − 0.15 | 962,300 | 3590.4 | 546.3 | 51.3% | 1.434 |
| 1.00 | Parent Q − 0.15 | 1,035,700 | 3607.7 | 485.2 | 57.1% | 1.234 |
| 1.00 | Zero | 1,011,100 | 3598.0 | 495.5 | 55.6% | 1.264 |
| 1.35 | Zero | 932,400 | 3602.8 | 552.7 | 50.8% | 1.429 |

Top move share and entropy are averages over each arm’s held-out positions. On the same 130 opening prefixes (plies 1–6, at least 20 games per arm), the most-visited move took 61.2% of visits at 2.00 and 70.2% at 1.35, weighting each prefix equally.

| Candidate vs. opponent | Pairs | Candidate W/D/L | nElo (95% CI) | Result |
|---|---:|---:|---:|---|
| 2.00 vs. teacher · non-regression | 383 | 273/143/350 | −37.0 (−62.5, −11.4) | Failed |
| 1.35 vs. 2.00 | 1,000 | 925/313/762 | +30.2 (+15.0, +45.5) | Fixed |
| 1.35 vs. teacher · non-regression | 3,925 | 2986/1673/3191 | −8.4 (−17.8, +1.8) | Failed |
| 1.00 vs. 2.00 | 1,000 | 852/366/782 | +13.9 (−1.3, +29.1) | Fixed |
| 1.00 vs. teacher · non-regression | 651 | 471/274/557 | −23.9 (−43.6, −3.8) | Failed |
| 1.00, zero first play vs. 2.00 | 1,000 | 955/382/663 | +58.1 (+42.9, +73.4) | Fixed |
| 1.00, zero first play vs. teacher · non-regression | 2,041 | 1543/859/1680 | −11.0 (−22.4, +1.4) | Failed |
| Zero vs. parent first play · 1.00 | 1,000 | 821/416/763 | +11.7 (−3.5, +27.0) | Fixed |
| Zero vs. parent first play · 1.35 | 1,000 | 840/423/737 | +20.6 (+5.4, +35.8) | Fixed |
| 1.35, zero first play vs. teacher · non-regression | 1,197 | 949/511/934 | +0.1 (−15.2, +14.6) | Passed |
| 1.35, zero first play vs. teacher · gainer | 1,731 | 1387/693/1382 | +3.0 (−9.3, +16.1) | Failed |

Non-regression tests use [−15, 0] nElo, gainers [0, 15]. Head-to-head comparisons between generation settings use 1,000 fixed pairs.

## Equal training positions

Train both temperatures on 919,300 unique positions and 18 epochs. Total budgets were 3437.6s (1.35) and 3769.5s (2.00).

Over 1,000 fresh fixed pairs, 1.35 vs. 2.00 scored W/D/L 794/389/817, **−4.6 (−19.8, +10.6) nElo (95% CI)**.

Within each temperature, the following fixed matches change only the position count and the resulting optimizer steps.

| Larger vs. smaller training set | Pairs | Candidate W/D/L | nElo (95% CI) | Result |
|---|---:|---:|---:|---|
| 1.35 · 962,300 vs. 919,300 positions | 1,000 | 791/398/811 | −3.9 (−19.2, +11.3) | Fixed |
| 2.00 · 919,300 vs. 876,800 positions | 1,000 | 929/371/700 | +45.3 (+30.1, +60.6) | Fixed |

At 2.00, spreading visits over more moves raised the generation cost per position. The equal-count and within-temperature matches point to the smaller training allocation as a contributor to the failed refresh. First-play value also mattered: at 1.35, zero first-play beat parent-based first-play and cleared non-regression against the teacher. The match estimates describe these checkpoints; each training configuration used one training seed.

The [independent self-play replication](../2026.11.22-7-datagen-refresh-replication/README.md) confirmed the datagen settings. Artifacts and matched-speed evaluation logs are in `/data/chess/chess-engine-5/models/2026.11.22-datagen-search-diagnosis`.
