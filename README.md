# Chess Engine 5

Yet another attempt at a chess engine. Name TBD. The goal of this project is to make a lc0-like engine with 100% original code and 100% original training data. The neural network, trainer and engines are all written in rust using [candle](https://github.com/huggingface/candle). No data from another engine was ever used. Training data was bootstrapped from a trivial handcrafted evaluation function. The vast majority of the code 

## Borrowed Methods

Chess has a long and rich history of building on innovations from other engines. Here are some methods borrowed from other engines.

* Neural MCTS — [AlphaGo](https://doi.org/10.1038/nature16961), [AlphaZero (chess)](https://arxiv.org/abs/1712.01815)
* PUCT — [Rosin (PUCB precursor)](https://www.chrisrosin.com/isaim2010final.pdf), [AlphaGo](https://doi.org/10.1038/nature16961)
* First-play urgency — [Gelly et al. (MoGo)](https://citeseerx.ist.psu.edu/document?doi=9f768e29c01db62b4b9326df6d3a29fca5d2f81b&repid=rep1&type=pdf)
* Virtual loss — [Chaslot, Winands & van den Herik](https://cris.maastrichtuniversity.nl/en/publications/parallel-monte-carlo-tree-search/)
* Lower-confidence-bound root move selection (“secure child”) — [Chaslot et al.](https://dke.maastrichtuniversity.nl/m.winands/documents/pMCTS.pdf)
* MCTS subtree reuse — [AlphaGo](https://doi.org/10.1038/nature16961)
* Win/draw/loss value head — [Leela Chess Zero](https://lczero.org/blog/2019/07/end-of-era/)
* Piece-type attack maps — [Stockfish](https://github.com/official-stockfish/Stockfish/blob/sf_15/src/evaluate.cpp#L313-L316)
* Smolgen attention bias — [Leela Chess Zero](https://lczero.org/blog/2024/02/transformer-progress/)
* From–to attention policy head — [Leela Chess Zero](https://lczero.org/dev/wiki/project-history/)
* Auxiliary opponent-policy prediction — [Wu (KataGo)](https://arxiv.org/abs/1902.10565)

## Original Methods

### Root negamax blending

A move can score well on average in MCTS even when the opponent has a strong reply. To account for that reply, the engine examines the first two plies of the completed search tree. At each position it considers moves with at least 15% as many visits as the most visited move there. It gives each root move’s mean value a 30% weight and the opponent’s best qualifying reply a 70% weight, reversing the reply’s sign to express both values from the same side. A move with no qualifying reply keeps its mean value. For final move selection, the engine applies a lower-confidence-bound heuristic to the blended scores, subtracting one estimated standard error of each move’s MCTS mean and playing the highest-ranked move.

### Mixed-budget self-play

Training interleaves equal numbers of positions from 400-visit and 800-visit self-play games. This is lower than self-play visits used by Lc0. We found that data generation budget is better spent on playing more games rather than on higher visit counts. We currently do not know why mixed visits self-play is better than a fixed intermediate visit-count.

## Improvement loop

In order to facilitate high experiment throughput, the data generation and neural net training are capped at a combined budget of 60min on our RTX 5070 system. The data generation process uses the previous best network to generate data. This allows studying this as a pretraining problem instead of a reinforcement learning problem, which is easier. This repository uses [nElo](https://cantate.be/Fishtest/normalized_elo_practical.pdf) everywhere. SPRT testing is run using a reimplementation of the ([fishtest](https://github.com/official-stockfish/fishtest)) methodology. SPRT bounds are [0,15] for gainers, [-15,0] for non-regression, and [-5,10] for data refreshes.

An agent is continuously running experiments on our RTX 5070 system. For more details on the methodology, see the [experiments skill](.agents/skills/experiments/SKILL.md).
