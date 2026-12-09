# Explore more root moves during self-play

Test whether broadening root exploration from 1.4 to 2.0 produces more useful policy targets at the existing 400- and 800-visit budgets.

Generated from the same teacher and game seed as the incumbent training data. Trained on 805,600 positions within 59.8 budget minutes.

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| Self-play exploration 2.0 | 741 | 492/467/523 | -6.6 (-25.1, +12.3) | Failed |

Kept root exploration 1.4 in self-play.
