# Adjust root exploration to the number of legal moves

Test whether allocating more or less exploration to roots with many moves helps the search spend its limited visits.

| Candidate | Pairs | W/D/L | nElo (95% CI) |
|---|---:|---:|---:|
| increase with mobility | 300 | 212/185/203 | +7.3 (-20.6, +35.1) |
| decrease with mobility | 300 | 200/193/207 | -6.0 (-33.9, +21.8) |

Fresh-seed gainer capped at 1,200 pairs.

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| increase with mobility | 1,126 | 777/779/696 | +15.8 (+0.1, +30.9) | Passed |

Promoted the increasing schedule for playing search. It multiplies the root exploration constant by `clamp(sqrt(legal_moves / 32), 0.5, 1.5)`. At 8 legal moves the constant falls from 1.5 to 0.75, and at 32 it remains 1.5.
