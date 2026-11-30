# Self-play cooling at ply 75

Test whether cooling from temperature 1 to 0.5 at ply 75 produces a stronger successor. The teacher used 1,000 visits per move and generated 1,340,447 positions in 10,000 games.

Self-play drew 696 of 10,000 games (7.0%), down from 1,141 (11.4%) with the same teacher and seed at ply 45. The successor trained on 896,900 positions for 18 epochs, spending 3,605 seconds of budget.

The [0, 15] nElo gainer for **cooling at ply 75** on seed 2920 **failed** after 248 pairs. Candidate W/D/L 172/101/223, nElo -39.0 (-70.3, -7.6), 95% CI.

The [−15, 0] nElo non-regression match on seed 2921 failed after 1,237 pairs. Candidate W/D/L 908/552/1014, nElo -14.8 (-29.2, +0.3), 95% CI.

Kept the incumbent checkpoint and datagen settings.
