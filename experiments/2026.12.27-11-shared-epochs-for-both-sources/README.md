# Shuffle both sources together

Test whether one epoch count can replace separate schedules for shallow and deep self-play.

Shared training seed `7857487845913636529`.

The control trained for 15 epochs on 400-visit positions and 30 on 800-visit positions, giving each source half the examples. The candidate shuffled both together for 20 epochs, giving 400-visit positions two-thirds of the examples. The total number of examples changed by less than 0.02%.

| Arm | Positions | Budget (min) | Policy loss | WDL loss | Total loss |
|---|---:|---:|---:|---:|---:|
| Control | 1,038,765 | 60.0 | 1.83394 | 0.63903 | 2.47297 |
| Candidate | 1,038,993 | 59.9 | 1.83023 | 0.63739 | 2.46763 |

| Test | Pairs | W/D/L | nElo (95% CI) | Result |
|---|---:|---:|---:|---|
| Non-regression | 282 | 210/189/165 | +33.1 (+3.5, +62.5) | Passed |

Passed non-regression. Promoted 20 shared epochs and removed the per-source scheduler.
