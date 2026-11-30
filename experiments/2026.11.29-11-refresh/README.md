# Fresh self-play from the promoted checkpoint

Test whether the current teacher produces a stronger successor. Generated 1,365,019 positions over 10,000 games at 1,000 visits per move. The successor trained on 933,900 positions for 18 epochs and spent 3602 seconds of budget.

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| Gainer | 980 | 751/436/773 | -2.2 (-18.1, +14.3) | Failed |
| Non-regression | 1,061 | 837/469/816 | +1.5 (-14.6, +17.0) | Passed |

Kept the teacher.
