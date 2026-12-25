### Keeping layers on a 32 GB card: 7 to 11 % less time, and no recommendation

- On Qwen3-30B-A3B and one RTX 5090, 16 layers kept whole read 0.889 to 0.894 of today's step for 3.5 GB more, and the MoE half of 24 layers 0.918 to 0.925.
- **`E4B_MOE_KEEP_LAYERS` at all 48 layers ran out of memory on the longest text**, after 60 steps that fitted. The docs do not recommend it for this card.
- Every kept arm gave the same gradients as the plain one, byte for byte. No package change, and no default moves. The page is `bench/kml/RESULTS-kml.md`.
