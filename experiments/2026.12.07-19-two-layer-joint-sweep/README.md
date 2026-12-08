# Tune two transformer layers for matched inference time

Test whether two layers can replace the one-layer model within the training budget and the accepted non-regression margin.

| Width | FFN | Heads | Smolgen | Peak LR | Epochs | Positions | Budget (min) | Held-out loss |
|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 48 | 128 | 2 | both | 0.002 | 24 | 840,800 | 62.3 | 2.44539 |
| 48 | 128 | 2 | both | 0.0028 | 24 | 809,400 | 60.3 | 2.44981 |
| 48 | 128 | 2 | first | 0.0018 | 24 | 901,800 | 61.6 | 2.46673 |
| 48 | 128 | 2 | first | 0.0028 | 24 | 879,000 | 60.0 | 2.46287 |
| 64 | 96 | 2 | first | 0.0018 | 20 | 947,600 | 58.4 | 2.46499 |
| 64 | 96 | 2 | first | 0.0028 | 20 | 974,400 | 61.3 | 2.46079 |
| 32 | 128 | 2 | first | 0.0028 | 20 | 1,024,000 | 62.8 | 2.48818 |
| 64 | 160 | 2 | first | 0.0022 | 16 | 1,039,000 | 57.5 | 2.44620 |

The incumbent received 600–1,000 visits per move.

| Candidate | Pairs | Candidate visits | W/D/L | nElo (95% CI) |
|---|---:|---:|---:|---:|
| w48-ff128-enabled-lr0.002 | 240 | 511–852 | 161/130/189 | -25.8 (-56.9, +5.4) |
| w48-ff128-enabled-lr0.0028 | 240 | 512–853 | 138/123/219 | -74.0 (-105.1, -42.8) |
| w48-ff128-first-only-lr0.0018 | 240 | 527–879 | 113/133/234 | -114.7 (-145.8, -83.5) |
| w48-ff128-first-only-lr0.0028 | 240 | 527–879 | 124/131/225 | -89.5 (-120.6, -58.3) |
| w64-ff96-first-only-lr0.0018 | 240 | 469–782 | 89/129/262 | -168.1 (-199.3, -137.0) |
| w64-ff96-first-only-lr0.0028 | 240 | 469–782 | 122/114/244 | -112.1 (-143.2, -80.9) |
| w32-ff128-first-only-lr0.0028 | 240 | 650–1083 | 114/129/237 | -120.1 (-151.2, -88.9) |
| w64-ff160-first-only-lr0.0022 | 240 | 439–732 | 120/145/215 | -83.3 (-114.4, -52.1) |

The highest-scoring candidate played a fresh time-matched non-regression SPRT.

| Test | Pairs | W/D/L | nElo (95% CI) | Verdict |
|---|---:|---:|---:|---|
| w48-ff128-enabled-lr0.002 | 252 | 146/144/214 | -53.9 (-85.2, -22.5) | Failed |

Kept the one-layer incumbent.
