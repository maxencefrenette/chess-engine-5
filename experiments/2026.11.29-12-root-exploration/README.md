# Root exploration

Test whether the root benefits from a different PUCT exploration constant than interior nodes. The incumbent setting was 1.

Fixed gauntlet on 550 shared opening pairs (seed 3020).

| Root exploration | Candidate visits | W/D/L | nElo (95% CI) |
|---:|---:|---:|---:|
| 0.5 | 800 | 335/345/420 | -34.8 (-55.4, -14.3) |
| 0.75 | 800 | 373/304/423 | -20.2 (-40.7, +0.4) |
| 1.5 | 800 | 424/292/384 | +15.1 (-5.5, +35.6) |
| 2.0 | 800 | 421/269/410 | +4.3 (-16.3, +24.8) |

![Playing strength by root exploration](nelo.svg)

The [0, 15] nElo gainer for **1.5** on seed 3021 **passed** after 500 pairs. Candidate W/D/L 408/254/338, nElo +29.7 (+8.2, +51.3), 95% CI.

Promoted root exploration 1.5.
