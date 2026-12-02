# Weight future values by support for the played move

Test whether future WDL targets should receive less weight after self-play departs from the most-visited move.

Multiplied the future-value weight by the square root of the played move’s visits divided by the visit leader’s count. On adjacent selected positions, search Q changed by -0.141 on average after moves below 10% of the leader’s visits and by +0.017 after a visit-leading move, from the player’s perspective.

The candidate trained on 1,004,600 positions for 18 epochs, using 60.2 minutes of budget.

| Test | Pairs | Candidate visits | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---:|---|
| Gainer | 1,535 | 800 | 1154/760/1156 | +2.2 (-10.8, +15.9) | Failed |

Kept the existing WDL target.
