MLP 64 -> 6 x (GELU, LayerNorm, Linear) -> 10, Adam, 200 steps per measurement

| batch x width | allocator | ms / step | system allocations / step |
|---|---|---:|---:|
| 32 x 64 | malloc (aligned new/delete) | 0.494 | 105.00 |
| 32 x 64 | caching (default) | 0.450 | 0.00 |
| 32 x 64 | ArenaScope per step | 0.466 | 0.00 |
| 64 x 256 | malloc (aligned new/delete) | 3.939 | 105.00 |
| 64 x 256 | caching (default) | 3.280 | 0.00 |
| 64 x 256 | ArenaScope per step | 3.404 | 0.00 |
| 256 x 512 | malloc (aligned new/delete) | 17.839 | 105.00 |
| 256 x 512 | caching (default) | 15.372 | 0.00 |
| 256 x 512 | ArenaScope per step | 17.455 | 0.00 |
