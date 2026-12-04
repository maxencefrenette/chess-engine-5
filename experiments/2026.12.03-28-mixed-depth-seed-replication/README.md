# Repeat the mixed-depth training gain on the new seed

Test whether the previously promoted 400/800-visit recipe still improves on 800-only training when both models are trained on the same new seed.

The 800-only control trained on 1,004,900 positions in 60.0 budget minutes. The mixed-depth recipe trained on 1,195,000 positions in 61.7 minutes. Both used seed 20261203 and 18 epochs.

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| 400/800 vs 800 only | 1,000 | 750/600/650 | +21.4 (+6.2, +36.7) | Fixed |
