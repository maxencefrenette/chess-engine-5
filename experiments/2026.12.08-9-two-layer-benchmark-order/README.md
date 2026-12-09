# Counterbalance checkpoint order when measuring inference speed

Check whether loading the candidate second biases the matched-speed benchmark on the two-layer model.

A is the incumbent and B is the four-ply sampling candidate. Each cell uses four independent process launches.

| First loaded | Second loaded | Mean second/first time |
|---|---|---:|
| A | A | 0.9990 |
| B | B | 0.9990 |
| A | B | 0.9990 |
| B | A | 0.9987 |

Five of eight identical-checkpoint comparisons failed the standard speed check. For this batch, when the ordinary check fails, measure 31 independent pairs of A/B and B/A launches. Take the geometric mean of the A/B ratio and the reciprocal B/A ratio within each pair, then apply the existing paired log-ratio check.

The counterbalanced B/A time ratio was 0.9997, 95% CI [0.9991, 1.0002]. The match used equal visits.
