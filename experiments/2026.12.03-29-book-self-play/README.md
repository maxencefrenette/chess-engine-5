# Generate self-play from evaluation-book openings

Test whether starting self-play from positions in the evaluation book produces a stronger model within the training budget.

Draw one opening per self-play game from UHO_Lichess_4560_v1.epd. Preserve side to move and apply cooling at the recorded game ply. Excluded all 20,601 book entries matching the 20,600 sampled board-and-turn combinations from both evaluation matches.

Training used 1,187,800 positions from 20,600 book games, 59.1 budget minutes and seed 20261203.

At ply 24, over 99.7% of standard-start positions and 100% of book-start positions were distinct within each visit depth.

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| Book vs standard start, same teacher and training seed | 1,000 | 832/552/616 | +45.5 (+30.3, +60.8) | Fixed |
| Book vs production incumbent | 500 | 414/285/301 | +49.3 (+27.7, +70.8) | Passed |

Promoted opening-book self-play.
