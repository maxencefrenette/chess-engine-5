# Four shallow positions per deep position

Test whether increasing the share of 400-visit positions from two-thirds to 80% helps when every position gets 20 training passes.

Shared training seed `7338466970384080462`.

The [previous 4:1 test](../2026.12.26-5-four-to-one-equal-exposure/) repeated each 800-visit position 50 times. Here both arms use [one shared schedule](../2026.12.27-11-shared-epochs-for-both-sources/) and the same held-out 800-visit games.

| Arm | Positions | Budget (min) | Policy loss | WDL loss | Total loss |
|---|---:|---:|---:|---:|---:|
| Control | 1,039,328 | 60.2 | 1.84792 | 0.65507 | 2.50299 |
| Candidate | 1,091,293 | 60.1 | 1.84120 | 0.65482 | 2.49602 |

| Test | Pairs | W/D/L | nElo (95% CI) | Result |
|---|---:|---:|---:|---|
| Gainer | 500 | 355/373/272 | +38.4 (+16.9, +60.0) | Passed |

Promoted the 4:1 mix. It bought 51,965 extra positions across 448 additional games. The gainer passed at 244 pairs.
