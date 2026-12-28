# 300 visits per self-play move

Test whether reducing self-play search from 400 to 300 visits buys enough extra positions to gain strength.

Shared training seed `7893641225947608120`.

Both arms generated 20,600 games with the same teacher and opening seeds. The 300-visit arm fit 9,612 games into training versus 8,741 at 400 visits. The losses use different held-out positions.

| Arm | Positions | Budget (min) | Policy loss | WDL loss | Total loss |
|---|---:|---:|---:|---:|---:|
| Control | 1,191,654 | 61.7 | 1.83649 | 0.61779 | 2.45428 |
| Candidate | 1,307,530 | 60.3 | 1.83122 | 0.61651 | 2.44773 |

| Test | Pairs | W/D/L | nElo (95% CI) | Result |
|---|---:|---:|---:|---|
| Gainer | 2,056 | 1348/1431/1333 | +4.1 (-7.3, +16.4) | Failed |

The gainer failed after 2,056 pairs. Kept 400 visits.
