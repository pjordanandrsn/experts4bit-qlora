# Lane DNM's receipts

One rented NVIDIA GeForce RTX 5090 (32 GB) a box, run on 2026-12-29 and 2026-12-30. The readings are in [`../RESULTS-dnm.md`](../RESULTS-dnm.md).

| box | on the page | amendment | kit | experts4bit-qlora | grouped-nf4-gemm | the box's own verdict |
|---|---|---|---|---|---|---|
| [`dnm-5090-2-r1`](dnm-5090-2-r1/) | second | 1 | `59f3c1f21` | `45ef056d8` | `fff2909bf` | [`dnm_reading.json`](dnm-5090-2-r1/dnm_reading.json) |
| [`dnm-5090-3`](dnm-5090-3/) | third | 2 | `78605ae43` | `45ef056d8` | `fff2909bf` | [`dnm_reading.json`](dnm-5090-3/dnm_reading.json) |
| [`dnm-5090-4`](dnm-5090-4/) | fourth | 3 | `4b3dd7f72` | `6097ab0bf` | `d86d7b7bc` | [`dnm_reading.json`](dnm-5090-4/dnm_reading.json) |
| [`dnm-5090-5`](dnm-5090-5/) | fifth | 4 | `333e7ef40` | `4b9a2dcc1` | `d86d7b7bc` | [`dnm_loop_reading.json`](dnm-5090-5/dnm_loop_reading.json) |
| [`dnm-5090-6`](dnm-5090-6/) | sixth | 5 | `6ca791ba4` | `27ddca8c9` | `d86d7b7bc` | [`dnm_pad_reading.json`](dnm-5090-6/dnm_pad_reading.json) |
| [`dnm-5090-7`](dnm-5090-7/) | seventh | 6 | `f23ba612e` | `27ddca8c9` | `d86d7b7bc` | [`dnm_whole_reading.json`](dnm-5090-7/dnm_whole_reading.json) |
| [`dnm-5090-8`](dnm-5090-8/) | eighth | 7 | `38db76595` | `f506c0a8c` | `d86d7b7bc` | [`dnm_sort_reading.json`](dnm-5090-8/dnm_sort_reading.json) |
| [`dnm-5090-9`](dnm-5090-9/) | ninth | 8 | `223d2a7bf` | `f506c0a8c` | `d86d7b7bc` | [`dnm_full_reading.json`](dnm-5090-9/dnm_full_reading.json) |
| [`dnm-5090-12`](dnm-5090-12/) | twelfth | 9 and 11 | `1d042f71d` | `764cb042b` | `d86d7b7bc` | [`dnm_eval_reading.json`](dnm-5090-12/dnm_eval_reading.json) |
| [`dnm-5090-13`](dnm-5090-13/) | thirteenth | 10 and 11 | `1d042f71d` | `f506c0a8c` | `d86d7b7bc` | [`dnm_bucket_reading.json`](dnm-5090-13/dnm_bucket_reading.json) |
| [`dnm-5090-14-r2`](dnm-5090-14-r2/) | fourteenth | 12 | `c51422079` | `f506c0a8c` | `d86d7b7bc` | [`dnm_default_reading.json`](dnm-5090-14-r2/dnm_default_reading.json) |
| [`dnm-5090-15`](dnm-5090-15/) | fifteenth | 13 | `f8a5fc5fb` | `ce0bcda7f` | `d86d7b7bc` | [`dnm_keep_reading.json`](dnm-5090-15/dnm_keep_reading.json) |

In each folder:

| file | what it is |
|---|---|
| `dnm_*reading.json` | the verdict that the box's own program wrote |
| `turns-*.json`, `loop-*.json`, `dnm-times.json` | each turn or training: times, losses, memory, the micro-batches it made |
| `dnm-gradients.json.gz`, `dnm-*pairs.json.gz` | the gradients beside the fp32 calculation |
| `proof.json`, `packages-e4b.json`, `torch.json` | the two packages by commit and digest, and every other version |
| `machine.json`, `gpuclk.txt` | the host's floors, and the card's clock |

**Not here:** the logs, each step's own record and the profiles. `STORE-ONLY.sha256` lists their digests, and those of the files over 30 kB before they were packed; the originals are in the private receipt store.
`SHA256SUMS` lists the files that are here. No value in them was changed.

**The programs** that measured and read all this are not part of a release. They are in the [lane's folder at `b24998b99`](https://github.com/pjordanandrsn/experts4bit-qlora/tree/b24998b9913366787da91f9569a5ccf95cd28ab8/bench/dnm), with the tests and the shared helpers beside it.
Two plans linked to pages that are only there; those three links now lead to that commit. Nothing else in a plan was changed after its box ran.
