# Chess Engine 5 vs Stockfish 19

We measured the deployed engine at 10+0.1 over UCI using 600 game pairs from `UHO_Lichess_4560_v1.epd`.

Stockfish used `UCI_Elo = 2400`, 8 threads and 256 MiB of hash. One game ran at a time with pondering off.

We fixed the opponent at 2400 after CE5 scored 56.25% in a separate eight-pair pilot. The 600 fresh pairs below establish the reference for future benchmarks.

**W/D/L 761/93/346** (67.29% score).
**+145.2 nElo** (+125.5, +164.9, paired 95% CI).

The score gives a rough CCRL estimate of **2525** (95% match interval 2507–2544). We added `400 × log10(score / (1 − score))` to `UCI_Elo`. [Stockfish’s CCRL 40/4 calibration](https://github.com/official-stockfish/Stockfish/wiki/UCI-Protocol-and-Stockfish-Commands#uci_elo) used 120+1. The interval covers match sampling only.

CE5 averaged 6672 visits per move, 29618 visits/s and 0.66s left on its clock. Games averaged 150.6 plies.

Neither engine lost on time, crashed or played an illegal move. The match took 11h 24m 53s.

Low-priority builds briefly overlapped the first four pairs. All pairs count. Excluding those four changes the rating estimate by one point.

Opening seed `504148060172938562`. [Settings](experiment.toml) · [Results](results.toml)

![nElo against the same Stockfish opponent with 95% match intervals](history.svg)
