### Training estimate: name the card, and the cuBLAS workspaces and the frozen experts' GEMM route are priced as that card runs them (#2213)

`estimate_qlora_footprint` takes two optional keywords, `compute_capability` (an NVIDIA card's `(major, minor)`, for
example `torch.cuda.get_device_capability(device)`) and `torch_version` (the run's torch, this process's by default). The
estimate still touches no device: the caller names the card. **Without them nothing changes**: every item, detail and
number is what #2225 returned (`tests/test_estimate_train_route.py` pins 22 configurations byte for byte against
c4120a53).

Lane TPEAK's census on three cards (RTX 5090 sm_120 in `bench/tpeak/RESULTS-tpeak.md`, #2221; H100 NVL sm_90 and L40S sm_89
in `bench/tpeak/RESULTS-tpeak-a1.md`, #2227) found what the card-independent estimate cannot know. On sm_90 torch's cuBLAS
workspace is 32 MiB, against 8,519,680 B elsewhere. On sm_90 grouped-nf4-gemm's `GNF4_TRAIN_GEMM=auto` also takes its
grouped_mm route, which dequantizes the present experts to bf16 for each call: the H100 NVL's 32 x 128 peak is gate_up's
dgrad, with a 748,683,264 B stack live and no padded delta buffer. With the card named:

- **The cuBLAS workspaces** are torch's own: two handles (the loop's thread and autograd's), each with the workspace
  `CublasHandlePool.cpp` gives that card and release, plus cuBLASLt's 1 MiB as a bound. The table was read at every tag
  from v2.2.0 to v2.15.0. 32 MiB applies on sm_90 through 2.11, on majors 9, 10 and 12 in 2.12 and 2.13, and on majors 9,
  10, 11 and 12 from 2.14; elsewhere the default is `:4096:2:16:8`. `CUBLAS_WORKSPACE_CONFIG` and `CUBLASLT_WORKSPACE_SIZE`
  are parsed as torch parses them. A release outside that range keeps the 32 MiB bound.
- **The frozen projections' GEMM route** is asked of the installed grouped-nf4-gemm's own `nf4_route.route_for`. It answers
  from the card's facts, without a device, for every present-group count a call can have; a mirror answers when the
  package is not installed. Each route adds a recompute moment and a dgrad moment to the activation item, item by item:
  - the route's decoded weights: none on `fused`, two experts on `dense`, the whole present stack `[G, N, K]` on
    `grouped_mm`, and one chunk on `decoded`;
  - the absmax the call expands;
  - the gate_up delta's state held through the down call;
  - at the dgrad, its bf16 operands (the incoming gradient, the LoRA delta's input gradient and the dgrad's output).

  A card on which no route trains (below compute capability 8.0, `GNF4_TRAIN_GEMM=grouped_mm` off sm_90, an unknown
  value) is a refusal.
- **Effect at TPEAK's setups.** Only the cuBLAS item moves: -50,069,504 B on the RTX 5090 and the L40S, 0 on the H100 NVL.
  On the H100 NVL the grouped_mm dgrad moment is priced at 1,528,823,808 B (at 128 groups; 1,472,200,704 B at the census's
  119, against 1,344,864,840 B live). It stays under the bucketed delta's backward, 1,570,766,848 B, which binds the
  estimate on every card. Against each box's requested peak:

  | arm | RTX 5090 | L40S | H100 NVL |
  |---|---|---|---|
  | `fd8` | +1,923,920 | +1,924,632 | +1,923,608 |
  | `fd32` | +583,827,716 | +583,791,776 | +248,973,752 |
  | `f32a8` | -131,127,004 | -131,126,928 | -131,122,732 |

  `fd8` is covered inside the cuBLASLt bound's 2 MiB. torch 2.8 holds no cuBLASLt workspace at that peak, and the census's
  sub-MiB blocks pass the 4 MiB small-allocations heuristic by about 172 KB there. `f32a8` stays under by the same 131 MB
  on every card: the recompute's working set past the estimate's terms, the follow-up #2225 named. The allocator's block
  rounding stays the caller's to add.
- **TPEAK's bars do not move.** Its reducer's frozen bars and its P0 verdicts read the same; with a card the estimate is
  each bar plus #2225's terms less exactly the cuBLAS difference.
- **Not wired anywhere yet.** No caller in the package calls the estimate. The callers that know their device are lane
  kits whose registrations are frozen (`bench/tpeak/tpeak_census.py`, `bench/fp1/fp1_measure.py`), so they are left as
  registered.
