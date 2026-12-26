# Keep a first-play estimate after expansion

Test whether treating the first-play value as extra observations during PUCT selection reduces the influence of noisy early evaluations.

For a nonterminal move with N visits and mean Q, selection used `(N × Q + k × first_play) / (N + k)`. The sweep varied k from 0.25 to 2. Backups and the exploration bonus used actual visits.

Screening seed `963790032682717623`.

![Screening results](sweep.svg)

Tested `one` with fresh seed `5445039580333942526`.

| Test | Pairs | W/D/L | nElo (95% CI) | Result |
|---|---:|---:|---:|---|
| quarter | 280 | 182/192/186 | -3.4 (-32.2, +25.4) | Fixed |
| half | 280 | 175/206/179 | -3.4 (-32.2, +25.5) | Fixed |
| one | 280 | 187/200/173 | +12.1 (-16.7, +41.0) | Fixed |
| two | 280 | 150/205/205 | -48.6 (-77.4, -19.8) | Fixed |
| Confirmation | 1,248 | 808/868/820 | +0.3 (-14.1, +15.3) | Failed |

One prior visit led the screen but failed the gainer. Kept the first-play estimate only for unvisited moves.
