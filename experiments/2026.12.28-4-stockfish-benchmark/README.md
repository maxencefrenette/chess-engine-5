# Chess Engine 5 vs Stockfish 19

We measured the deployed engine at 10+0.1 over UCI using 600 game pairs from `UHO_Lichess_4560_v1.epd`.

Stockfish used `UCI_Elo = 2600`, 8 threads and 256 MiB of hash. One game ran at a time with pondering off.

This sets the reference for UCI improvements against Stockfish 2600. After host maintenance at pair 429, play resumed at pair 430 with the same binaries, settings and opening sample.

**W/D/L 585/174/441** (56.00% score).
**+47.3 nElo** (+27.6, +67.0, paired 95% CI).

The score gives a rough CCRL estimate of **2642** (95% match interval 2624–2660). We added `400 × log10(score / (1 − score))` to `UCI_Elo`. [Stockfish’s CCRL 40/4 calibration](https://github.com/official-stockfish/Stockfish/wiki/UCI-Protocol-and-Stockfish-Commands#uci_elo) used 120+1. The interval covers match sampling only.

CE5 averaged 7769 visits per move, 35012 visits/s and 0.69s left on its clock. Games averaged 154.3 plies.

Neither engine lost on time, crashed or played an illegal move.

Opening seed `2765306834300939694`. [Settings](experiment.toml) · [Results](results.toml)

![nElo against the same Stockfish opponent with 95% match intervals](history.svg)
