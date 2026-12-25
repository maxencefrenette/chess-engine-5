# Trade epochs for whole games

Test whether the simplified training objective benefits from seeing more games or repeating each game more often.

Screening seed `6589018053084932616`.

| Epochs | Positions | Budget (min) | Held-out loss |
|---|---:|---:|---:|
| 20 (control) | 933,485 | 60.2 | 2.405803 |
| 10 | 1,188,816 | 60.1 | 2.411513 |
| 14 | 1,070,452 | 60.3 | 2.402462 |
| 26 | 824,039 | 60.3 | 2.404963 |

![Screening results](sweep.svg)

Tested 14 epochs in confirmation with fresh seed `8560834622008483871`.

| Test | Pairs | W/D/L | nElo (95% CI) | Result |
|---|---:|---:|---:|---|
| Confirmation | 2,128 | 1481/1312/1463 | +4.2 (-7.0, +16.4) | Failed |

Fourteen epochs won on held-out loss but failed the gainer SPRT. Kept 20 epochs.
