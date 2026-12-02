# Prove terminal outcomes in search

Test whether backing up forced wins, draws and losses lets search recognize decisive lines earlier. One losing reply proves a win for its parent. A proven draw or loss requires resolving every reply. Both players used 800 visits per move.

| Test | Pairs | Candidate visits | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---:|---|
| Gainer | 328 | 800 | 228/174/254 | -26.9 (-54.1, +0.6) | Failed |

Kept the incumbent search.
