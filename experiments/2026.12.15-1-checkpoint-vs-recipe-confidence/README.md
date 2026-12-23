# How often does a neutral recipe look like a gainer?

Estimate how often different promotion rules would declare a gain when two recipes have the same mean playing strength.

| SD of true differences (nElo) | One checkpoint SPRT | Pool all games | Five seeds, one-sided 5% | Five seeds, 95% CI above zero |
|---:|---:|---:|---:|---:|
| 0 | 4.8% | 5.0% | 5.0% | 2.5% |
| 10 | 24.7% | 11.2% | 5.0% | 2.5% |
| 17 | 33.7% | 18.4% | 5.0% | 2.5% |
| 24 | 38.2% | 24.4% | 4.9% | 2.4% |
| 32 | 41.0% | 29.4% | 5.0% | 2.5% |

At 24 nElo, pooling games raised the false gain rate from 16.6% at 200 pairs per seed to 30.7% at 1,000. More pairs pin down how well those particular checkpoints play. They give no further samples of training luck.

## Simulation

We drew independent, normally distributed seed effects centered at zero. Two independent runs with [16.9 nElo training SD](../2026.12.14-1-training-seed-variance/) give about 24 nElo SD for their difference. Matching seeds can change this.

We symmetrized the 2,500 game-pair scores from the training seed study and tilted the five probabilities to produce each simulated effect. Each row used 20,000 runs of the engine’s [0, 15] nElo SPRT and 100,000 trials of five fixed 500-pair matches. Pooling treated all 2,500 pairs as independent at a one-sided 5% threshold. The last two columns used [Student’s t](https://www.itl.nist.gov/div898/handbook/prc/section3/prc311.htm) on the five direct match estimates. Requiring a positive two-sided 95% interval allocates 2.5% to the upper tail.

**The shape of the seed effects matters.** In a stress test with +12 nElo on 80% of seeds and −48 on 20%, the mean was still zero and SD still 24. The one-sided test passed 20.9% of trials and the stricter rule passed 14.9%. A small sample can miss rare training failures.
