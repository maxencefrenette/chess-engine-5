# Hold the evaluation games fixed

Measure how much changing the held-out games contributes to apparent run-to-run loss variability.

We excluded every game used to train any of the 15 checkpoints or the incumbent. That left 1,015 games (154,646 positions) in the 800-visit pool. We reproduced each recorded loss exactly on its original 950-game split, then rescored all models on the shared games.

| Recipe | Total loss SD across five splits | Total loss SD on shared games |
|---|---:|---:|
| Current | 0.01171 | 0.00127 |
| Without next-position WDL | 0.01337 | 0.00299 |
| Without square prediction | 0.01253 | 0.00256 |

The current recipe’s raw loss SD fell ninefold. For a recipe comparison, subtract losses **within each seed**. Both models see the same held-out games there, even when the split varies across seeds.

[Square prediction](../2026.12.15-3-replicate-square-policy/) lowered loss in five of five comparisons on the original splits and two of five on the shared games. It won all five matches. Use loss to screen comparable runs, and let games decide strength.
