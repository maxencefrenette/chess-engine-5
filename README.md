# Chess Engine 5

Yet another attempt at a chess engine. Name TBD. The goal of this project is to make a lc0-like engine with 100% original code and 100% original training data. The neural network, trainer and engines are all written in rust using [candle](https://github.com/huggingface/candle). No data from another engine was ever used. Training data was bootstrapped from a trivial handcrafted evaluation function. The vast majority of the code 

## Methods

Chess has a long and rich history of building on innovations from other engines. This engine is no exception.

* MCTS with neural nets ([AlphaZero](https://arxiv.org/abs/1712.01815), [Leela Chess Zero](https://lczero.org/))

## Improvement loop

In order to facilitate high experiment throughput, the data generation and neural net training are capped at a combined budget of 60min on my RTX 5070 system. The data generation process uses the previous best network to generate data. This allows studying this as a pretraining problem instead of a reinforcement learning problem, which is easier. This repository uses [nElo](https://cantate.be/Fishtest/normalized_elo_practical.pdf) everywhere. SPRT testing is run using a reimplementation of the ([fishtest](https://github.com/official-stockfish/fishtest)) methodology. SPRT bounds are [0,15] for gainers, [-15,0] for non-regression, and [-5,10] for data refreshes.

An agent is continuously running experiments on my RTX 5070 system. For more details on the methodology, see the [experiments skill](.agents/skills/experiments/SKILL.md).
