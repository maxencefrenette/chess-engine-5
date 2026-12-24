# FP32 inference

Test whether using FP32 for both training and inference would let us remove BF16 support without losing playing strength.

With identical weights, FP32 took 2.103 ms per benchmark batch versus 1.392 ms for BF16. Time matching gave FP32 397–662 visits per move against BF16’s 600–1,000.

**Failed** the [−15, 0] nElo non-regression SPRT after 121 pairs. FP32 scored 49/83/110 W/D/L and −115.0 nElo (95% CI −161.7, −68.3). Keep BF16.
