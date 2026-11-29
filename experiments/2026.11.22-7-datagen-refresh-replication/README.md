# Replicate the self-play refresh

Verify that self-play at prior temperature 1.35 with zero first-play value can produce a second non-regressing successor of the current teacher.

Generated 10,000 new games with seed 43 instead of 42. The successor trained on 935,200 positions for 18 epochs, spending 3,603 seconds of budget. Matches used fresh openings, 800 visits per move, playing prior temperature 2.00, and parent-based first-play.

| Test against teacher | Pairs | Candidate W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| Non-regression [−15, 0] | 949 | 751/420/727 | +2.5 (−14.2, +18.7) | Passed |
| Gainer [0, 15] | 827 | 636/354/664 | −4.5 (−21.9, +13.3) | Failed |

Adopted the tested 10,000-game self-play recipe. Both generation seeds passed non-regression, and neither passed a gainer. The playing checkpoint remains the teacher. For fresh data, the tested 60-minute allocation was 932,400–935,200 unique positions over 18 epochs.
