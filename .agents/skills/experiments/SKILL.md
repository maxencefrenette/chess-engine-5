---
name: experiments
description: Plan and interpret model, training, self-play and search experiments and external Stockfish benchmarks.
---

# Experiments

Run experiments sequentially. Finish each evaluation and promotion decision before starting the next experiment.

Choose the experiment kind before running.

* `improvement` is the default choice and requires a gainer.
* `ablation` allows non-regression when removing significant complexity.
* `data_refresh` uses the incumbent to generate fresh self-play. Train the control on existing data and the candidate on fresh data with the same recipe and seed. Use the [−5, +10] nElo refresh SPRT.
* `benchmark` measures the deployed engine against a fixed Stockfish opponent over UCI. Use a fresh opening sample each time. The runner writes the report and strength history. There is no promotion.

Freeze the candidate before drawing a fresh seed independent of screening. Resume interrupted runs. Never retry a failed comparison with another seed. Review `results.toml` before using `experiment promote`.

Keep each training run within 60 minutes ±5%. Charge whole games once, including filtered positions. Exclude held-out games and unused surplus.

## Sweeps

Screen named variants together. Use held-out loss only when evaluation data, targets and loss definitions are comparable. Otherwise use a fixed-pair nElo gauntlet.

Append variants before confirmation if needed. Review the results and manually confirm one variant with a fresh seed. A failed confirmation ends the sweep.

## Timed search

Use `experiment new NAME --timed` for UCI batch size, time management, or search under a clock. Screen with timed gauntlets, then confirm with the usual SPRT.

## Outside the runner

* For behavior-preserving speedups, demonstrate correctness and benchmark the speedup.
* For measurement changes, explain how they improve nElo gains per day, cite relevant evidence and establish a new baseline if needed.

## Reports

Write a short `experiments/YYYY.MM.DD-N-name/README.md` for every experiment, including failures. Give the goal in one sentence, summarize the result and state the decision. Embed any SVG charts.

For each match, report candidate W/D/L, final nElo with its 95% CI and the SPRT verdict when applicable. Include the shared training seed for recipe comparisons. For early gainer passes, use the final fixed-sample estimate after reaching the pair floor.
