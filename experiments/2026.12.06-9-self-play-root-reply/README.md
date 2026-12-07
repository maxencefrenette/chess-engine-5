# Use the best searched reply when choosing self-play moves

Test whether self-play improves when the move favored by playing search exchanges sampling probability with the visit leader. The stored policy target remains the original visit distribution.

| Visits per move | Games | Positions generated | Training positions |
|---:|---:|---:|---:|
| 400 | 11,100 | 1,500,513 | 503,600 |
| 800 | 9,500 | 1,316,792 | 503,600 |

Comparing the first move from the same book openings, the change selected a different move in 11.1% of 400-visit games and 9.1% of 800-visit games.

Total training budget was 60.3 minutes.

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| Gainer | 259 | 160/149/209 | -36.8 (-67.4, -6.0) | Failed |

Kept the incumbent.
