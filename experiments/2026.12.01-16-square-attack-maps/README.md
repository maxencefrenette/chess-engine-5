# Attacked-square input planes

Test whether telling the transformer which squares each side attacks improves playing strength.

Two binary input channels mark squares attacked by the player to move and the opponent. Sliding attacks include the first blocker, friendly pieces can be defended, and pinned pieces retain their attacks. At batch 256, full inference took 1.051× baseline time when computing the maps on the CPU and 1.002× on the GPU. The match used the GPU encoder.

| Candidate | Self-play positions | Budget (s) | Policy loss | WDL loss | Total loss |
|---|---:|---:|---:|---:|---:|
| Baseline | 1,023,100 | 3609 | 1.77875 | 0.55527 | 2.33402 |
| Candidate | 1,023,100 | 3599 | 1.77253 | 0.55374 | 2.32627 |

On 16,384 sampled held-out boards, policy loss fell by 0.0287 when the most-visited move captured an undefended piece (1,634 boards). It rose by 0.0132 on defended captures (1,284 boards).

| Test | Pairs | Candidate visits | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---:|---|
| Gainer | 500 | 800 | 554/132/314 | +96.5 (+74.9, +118.0) | Passed |

The candidate generated 10,500 games. Its successor trained on 1,016,000 positions (3615 seconds of budget).

| Test | Pairs | Candidate visits | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---:|---|
| Successor vs. candidate · non-regression | 160 | 800 | 164/51/105 | +67.8 (+28.4, +107.1) | Passed |

Promoted the candidate.
