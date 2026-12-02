# X-ray attack planes

Test whether showing the model sliding attacks through one blocker improves playing strength.

Each side gets one x-ray plane. A rook, bishop or queen marks squares beyond its first blocker through the second occupied square, inclusive. In 32,768 sampled training positions, 63.5% had a piece on an enemy x-ray.

| Candidate | Self-play positions | Budget (s) | Policy loss | WDL loss | Total loss |
|---|---:|---:|---:|---:|---:|
| Current baseline | 1,004,600 | 3596 | 1.79334 | 0.55344 | 2.34678 |
| With x-rays | 1,004,600 | 3602 | 1.79312 | 0.55388 | 2.34700 |

| Test | Pairs | Candidate visits | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---:|---|
| Gainer | 1,800 | 793 | 1513/692/1395 | +11.4 (-1.3, +23.3) | Inconclusive |

Kept the direct attack planes.
