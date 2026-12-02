# Give visited moves a parent-value prior

Test whether a parent-based first-play estimate should continue to influence a move after its first neural evaluation. Give that estimate one or four pseudo-visits when scoring children in PUCT.

Fixed gauntlet on 410 shared opening pairs.

| Parent pseudo-visits | Visits per move | W/D/L | nElo (95% CI) |
|---|---:|---:|---:|
| 1.0 | 800 | 305/234/281 | +12.3 (-11.5, +36.1) |
| 4.0 | 800 | 249/222/349 | -51.8 (-75.7, -28.0) |

![Playing strength by first-play pseudo-visits](nelo.svg)

| Test | Pairs | Candidate visits | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---:|---|
| Gainer · 1.0 | 894 | 800 | 612/540/636 | -3.3 (-20.0, +13.8) | Failed |

Kept the incumbent search settings.
