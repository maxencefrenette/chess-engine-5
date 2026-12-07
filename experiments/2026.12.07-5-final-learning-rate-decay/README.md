# Lower the learning-rate floor

Test whether finishing the cosine schedule at a smaller learning rate improves playing strength.

| Recipe | Positions | Budget (min) | Total held-out loss |
|---|---:|---:|---:|
| floor-0.03 | 996,000 | 60.5 | 2.43197 |

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| floor-0.03 | 782 | 508/521/535 | -5.2 (-22.9, +13.0) | Failed |

Kept the incumbent.
