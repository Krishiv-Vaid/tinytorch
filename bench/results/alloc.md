MLP 64 -> 6 x (GELU, LayerNorm, Linear) -> 10, Adam, 200 steps per measurement

| batch x width | allocator | ms / step | system allocations / step |
|---|---|---:|---:|
| 32 x 64 | malloc (aligned new/delete) | 0.559 | 105.00 |
| 32 x 64 | caching (default) | 0.508 | 0.00 |
| 32 x 64 | ArenaScope per step | 0.436 | 0.00 |
| 64 x 256 | malloc (aligned new/delete) | 4.357 | 105.00 |
| 64 x 256 | caching (default) | 3.117 | 0.00 |
| 64 x 256 | ArenaScope per step | 2.696 | 0.00 |
| 256 x 512 | malloc (aligned new/delete) | 18.403 | 105.00 |
| 256 x 512 | caching (default) | 13.551 | 0.00 |
| 256 x 512 | ArenaScope per step | 14.978 | 0.00 |
