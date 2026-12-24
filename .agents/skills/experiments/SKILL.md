---
name: experiments
description: Plan, run, and interpret experiments on training data, model architecture, training recipes, model inference, and search in batched games.
---

# Experiments

Run experiments sequentially. Finish each evaluation and promotion decision before starting the next experiment.

Use `experiment` for individual promotion tests. Choose the kind before running.

* `improvement` is the default choice and requires a gainer.
* `ablation` allows non-regression when removing significant complexity.
* `data_refresh` regenerates self-play with the incumbent and keeps the recipe unchanged.

Freeze the candidate before drawing a fresh seed independent of screening. Resume interrupted runs. Never retry a failed comparison with another seed. Review `results.toml` before using `experiment promote`.

## Sweeps

Treat a sweep as one experiment. Screen all variants from the same baseline and send one candidate to the runner for confirmation.

* Keep each training run within 60 minutes ±5% as reported by the trainer. Charge whole games once, including positions later filtered out. Exclude held-out games and unused surplus from training and training sample selection.
* Use held-out loss for screening only when evaluation data, targets and loss definitions are comparable. Use a gauntlet to compare candidates by nElo against a common baseline.
* Supply match-only 95% bounds to nElo charts. Include training variance for one training run per candidate against a fixed checkpoint. Search comparisons use match uncertainty alone.

## Outside the runner

* For behavior-preserving speedups, demonstrate correctness and benchmark the speedup.
* For measurement changes, explain how they improve nElo gains per day, cite relevant evidence and establish a new baseline if needed.
* Time management requires timed games.

## Reports

Write a short `experiments/YYYY.MM.DD-N-name/README.md` for every experiment, including failures. Give the goal in one sentence, summarize the result and state the decision. Embed any SVG charts.

For each match, report candidate W/D/L, final nElo with its 95% CI and the SPRT verdict when applicable. Include the shared training seed for recipe comparisons. For early gainer passes, use the final fixed-sample estimate after reaching the pair floor.
