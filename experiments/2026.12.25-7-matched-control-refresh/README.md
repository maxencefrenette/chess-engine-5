# Refresh self-play with a matched control

Test whether fresh 400- and 800-visit games from the deployed model beat the existing data when both networks train from scratch with the same seed.

Seed `7802602483834289969`.

| Arm | Positions | Budget (min) | Held-out loss |
|---|---:|---:|---:|
| Control | 940,803 | 59.7 | 2.391568 |
| Treatment | 931,214 | 60.9 | 2.439799 |

| Test | Pairs | W/D/L | nElo (95% CI) | Result |
|---|---:|---:|---:|---|
| Candidate | 1,138 | 762/711/803 | -5.5 (-20.4, +10.0) | Failed |

The refresh failed the [−5, +10] nElo SPRT. Kept the original pools and checkpoint. The two losses use different held-out games.
