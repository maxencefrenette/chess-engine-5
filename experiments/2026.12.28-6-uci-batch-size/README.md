# UCI inference batch size

Find the strongest batch size under a clock against the default of 4.

Played at 3+0.03. Screening seed `4754454769801355721`. Tested `32` on fresh seed `2984823465059849867`.

The batch 8 screen includes a loss when CE5 returned `0000` in a same-color bishop ending. Neither engine forfeited a game in confirmation. After the match, we fixed the UCI response and verified legal play by replaying all 292 plies.

![UCI inference batch size](sweep.svg)

| Test | Pairs | W/D/L | nElo (95% CI) | Result |
|---|---:|---:|---:|---|
| 8 | 128 | 118/104/34 | +165.9 (+123.2, +208.6) | Fixed |
| 16 | 128 | 155/91/10 | +350.4 (+307.7, +393.1) | Fixed |
| 32 | 128 | 157/88/11 | +425.7 (+383.0, +468.4) | Fixed |
| 64 | 128 | 150/100/6 | +363.5 (+320.8, +406.2) | Fixed |
| Confirmation | 500 | 630/323/47 | +367.8 (+346.3, +389.4) | Passed |

Promoted 32. The gainer passed at pair 70 and continued to the 500-pair floor. The candidate averaged 5,702 visits per move versus 2,191 for the control.
