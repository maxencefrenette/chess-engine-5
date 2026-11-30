# Policy prior temperature in playing search

Compare policy prior temperature with the incumbent setting of 2 at 800 visits per move on 1,000 shared opening pairs (seed 2930).

| Policy prior temperature | W/D/L | nElo (95% CI) |
|---:|---:|---:|
| 2.4 | 716/508/776 | -13.1 (-28.3, +2.2) |
| 3.0 | 634/549/817 | -39.5 (-54.7, -24.3) |
| 4.0 | 576/472/952 | -79.5 (-94.7, -64.2) |

![Playing strength by policy prior temperature](nelo.svg)

Kept 2.
