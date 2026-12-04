# Adapt root exploration to policy concentration

Test whether search should explore more or less when the root prior favors a few moves. The exploration multiplier is `(10 × Σp²)^(−exponent)`, clamped to [0.5, 2]. The exponents are +0.5 and −0.5, respectively.

| Candidate | Pairs | W/D/L | nElo (95% CI) |
|---|---:|---:|---:|
| More exploration on diffuse priors | 350 | 241/208/251 | -6.1 (-31.9, +19.7) |
| More exploration on concentrated priors | 350 | 232/215/253 | -14.3 (-40.1, +11.5) |

![Playing strength by root prior exponent](nelo.svg)

All candidates scored below the incumbent in the gauntlet.
