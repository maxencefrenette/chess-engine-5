---
name: experiments
description: Plan, run, and interpret experiments on training data, model architecture, training recipes, model inference, and search in batched games.
---

# Scope

This skill covers data generation and labeling, data selection and sampling, model architecture, training recipes, model inference, and search in batched games. All experiments should compare a candidate against the baseline with the goal of getting a measurable nElo gain.

## Multiple experiments

Run experiments sequentially. Finish each experiment’s evaluation and promotion decision before starting the next candidate in order to start from an updated baseline.

## Training budget

Match each run to 60 minutes (±5%) as reported by `mise run train`. The budget includes game generation, training target preparation, training, held-out evaluation and checkpoint saving. Exclude data loading and other setup.

Reserve held-out games first. For each source, take whole training games in seeded random order until reaching `num_positions`, including the game that crosses the target. Charge every position in those games once, even if later filtered, subsampled or repeated. Held-out games and unused surplus games are free and must not supply training targets or influence training selection. By default, train on every acquired position.

## Matched training seeds

For recipe changes, choose the candidate first, then draw one fresh random training seed independent of screening. Train both the baseline recipe and the candidate from scratch with `mise run train -- --set seed="$seed"`, using separate output directories. Share the self-play pool unless the experiment changes the data.

Use the freshly trained baseline as `$control_dir` for the promotion SPRT, including ablations. Never retry a failed comparison with another seed. Data refreshes, successor checks, and changes that require no retraining keep their usual opponents.

## Sweeps

Treat a sweep as one experiment. Start all variants from the same baseline settings and select the most promising candidate for the promotion match.

Use a gauntlet to compare multiple candidates by their estimated nElo against a common baseline. Run `mise run eval-model -- gauntlet PLAN.toml` for checkpoints or `mise run eval-search -- gauntlet PLAN.toml` for search settings.

For `nelo-numeric` and `nelo-categorical` charts, supply the match-only 95% bounds. Use `model` after the chart type to include training variance for one run per candidate against a fixed checkpoint, or `search` for match uncertainty alone.

## Ablations

When an experiment removes significant complexity, its promotion match may use non-regression in place of gainer. Follow the experiment category’s usual procedure. Example ablations:

* Removing smolgen
* Switching from multiple visit counts to a single visit count in datagen
* Removing the attack hints from the model inputs

## Experiment Types

Assign each experiment exactly one category based on its deliberate intervention. Speed and nElo changes are outcomes and do not determine the category. Supporting implementation work and budget reallocation follow the primary intervention.

### Data refresh

Generate fresh self-play with the current baseline and train its successor using the existing recipe. Since this doesn't introduce any complexity, we use looser SPRT bounds of [−5, +10] nElo.

```sh
mise run eval-model -- data-refresh "$candidate_dir" --matched-speed
```

### Data generation

Changes the self-play recipe used for data generation, such as search depth, number of visits.

Required evidence: `mise run eval-model -- gainer "$candidate_dir" --matched-speed --set baseline_dir="$control_dir"`

### Data mix

Changes which data sources contribute training examples or their relative proportions. This includes:

* Training on EGTB data

Required evidence: `mise run eval-model -- gainer "$candidate_dir" --matched-speed --set baseline_dir="$control_dir"`

### Training data usage

Changes which existing examples supervise each output, or when and how often they are presented. This includes position selection, epochs, curriculum order, and target masking.

Required evidence: `mise run eval-model -- gainer "$candidate_dir" --matched-speed --set baseline_dir="$control_dir"`

### Model architecture

Changes the shape of the model and can affect training and inference speed.

Examples:
* Model dimension
* Number of layers
* FFN width
* Changing the training and inference data type precision
* Input and output representations
* Smolgen

Required evidence:

* `mise run eval-model -- gainer "$candidate_dir" --set baseline_dir="$control_dir"`
* If inference speed is affected: generate self-play with the candidate, train a successor on it, then make sure the next generation doesn't regress `mise run eval-model -- non-regression "$successor_dir" --matched-speed --set baseline_dir="$candidate_dir"`

### Learning rule

Changes how predictions and targets produce parameter updates, including optimizers, learning-rate schedules, batch size, adding auxiliary heads. This includes:

* Training at a lower precision data type without changing the inference precision

Intermediate evidence: Held-out loss is a useful metric to determine if a candidate deserves a full SPRT test.
Required evidence:
* Train a budget-matched candidate, reinvesting any training time saved.
* `mise run eval-model -- gainer "$candidate_dir" --matched-speed --set baseline_dir="$control_dir"`

### Training objective

Changes what the deployed policy or value head is trained to predict, or how training weights errors on those outputs. Examples include sharpening visit targets and changing the relative weights of policy and value loss.

Required evidence: `mise run eval-model -- gainer "$candidate_dir" --matched-speed --set baseline_dir="$control_dir"`

### Inference approximation

Changes how a trained model's predictions are approximated during play, including inference precision and approximate operators. The goal is that the extra positions evaluated benefit more that the loss of accuracy incured.

Examples:
* Using an inference kernel that slightly changes numerical outputs

Required evidence:

* Use the incumbent weights for both sides without retraining. Run `mise run eval-model -- gainer "$candidate_dir"`.
* Generate self-play with the candidate, train a successor on it, then make sure the next generation doesn't regress `mise run eval-model -- non-regression "$successor_dir" --matched-speed --set baseline_dir="$candidate_dir"`

### Search

Changes how search turns predictions into moves during a match, including the PUCT exploration constant and subtree reuse. Changes made only to produce training games belong to Data generation. Time management requires timed games and is outside the scope of `eval-search`.

Use `eval-search` for a gainer with the configured baseline checkpoint and equal total root visits for both players. The baseline always plays with the settings in `config/engine.toml`. The candidate starts with those settings and takes overrides through `--set candidate.KEY=VALUE`.

```sh
mise run eval-search -- gainer --set candidate.KEY=VALUE
```

### Behavior-preserving speedup

Changes how the same computation is executed while preserving its intended results. This includes optimizations to training, inference, data generation, and match execution. A batching change belongs here only if it preserves each game's search behavior.

Required evidence:
* A benchmark showing a speedup
* A correctness comparison

### Experimental measurement

Changes how systems are measured or compared, including statistical tests, benchmarking, time matching, and budget definitions. These changes only require a theoretical justification as to why they're good for pursuing the goal of maximizing nElo gains per day. Add a new baseline if needed. Mention any relevant data that led to this decision.

### Combined intervention

Deliberately combines two or more independent changes from Data generation through Search. Use this category only when the changes are separate experimental choices. Supporting code changes and adjustments needed to match the budget do not make an experiment combined. Use your judgement to determine what evidence is required for a candidate to replace the baseline.

## Updates

When promoting a checkpoint, set `baseline_dir` in `config/eval-model.toml` to the candidate checkpoint directory. Carry forward winning settings in `config/training.toml` and `config/datagen.toml` where applicable. After a successful search-only match, promote the winning engine settings in `config/engine.toml`.

## Report

After finishing an experiment, regardless of if it's successful or not, write an experiment report in the experiments folder. Each experiment report is a folder of the form `experiments/{date}-{n}-{experiment-name}` where date is the date in `YYYY.MM.DD` format, n is the number of the experiment within a day and experiment-name is the name of the experiment. The folder should contain a README.md of the main experiment report.

An experiment report must include the following:
* The 1-sentence goal of the experiment
* [optional] svg charts, embedded in the README.md

If a baseline match was run, include:
* The shared training seed for recipe comparisons
* The candidate's wins, draws, and losses (W/D/L)
* Observed nElo with its 95% confidence interval from the final match summary. When a gainer passes early, use its fixed-sample estimate over all pairs at the configured floor.
* The SPRT verdict (passed, failed, or inconclusive)
