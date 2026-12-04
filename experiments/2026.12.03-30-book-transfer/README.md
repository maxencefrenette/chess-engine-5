# Check book self-play on a different opening distribution

Measure whether the book-trained model also gains from positions sampled from standard-start self-play games.

Sample one position between plies 20 and 50 per eligible game from the incumbent’s 800-visit holdout, deduplicate by board and side to move, and exclude book-training starts. Play 600 fixed pairs.

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| Book checkpoint vs previous incumbent | 600 | 509/240/451 | +25.1 (+5.4, +44.7) | Fixed |
