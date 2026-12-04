# Refresh the book-trained model on a fresh opening draw

Test whether the promoted book-trained checkpoint produces a stronger successor from a new sample of starting positions.

The data-generation seed was fixed at 20261205 before generating games. Of 20,600 new starts, 136 board-and-turn combinations also occurred in the previous draw. Excluded both draws from the refresh match.

Trained on 1,187,600 positions in 59.9 budget minutes.

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| Data refresh | 520 | 344/303/393 | -18.6 (-40.5, +3.6) | Failed |

Kept the book-trained incumbent.
