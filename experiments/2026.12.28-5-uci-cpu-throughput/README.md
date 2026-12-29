# Faster legal move generation and tree selection

Increase UCI visits per second without changing fixed-visit search results.

Outside check, test king safety only for king moves, moves by pinned pieces and en passant captures. Check repetition directly from the two possible en passant origins and score each child once per selection.

| Batch | Before (visits/s) | After (visits/s) | Change |
|---:|---:|---:|---:|
| 4 | 23,947 | 25,920 | +8.2% |
| 16 | 54,203 | 65,483 | +20.8% |
| 32 | 67,813 | 85,362 | +25.9% |
| 64 | 75,911 | 98,451 | +29.7% |

Each build searched the same 48 openings twice at 4,096 visits, reversing build order on the second pass. All best moves and UCI scores matched at each batch size. A separate comparison on 928,656 positions from random playouts found identical legal move lists, check status and repetition keys.

Kept the changes. Most of the speedup came from skipping redundant king safety checks.
