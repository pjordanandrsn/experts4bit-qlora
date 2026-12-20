# LIN Amendment 3: every arm on the fused expert path, and a second pre-flight (before any study box)

This amends `LIN-PREREG.md` and Amendments 1 and 2. It is pushed alone on `registration/lin` before the kit changes it
asks for and before any box runs on them. The pre-flight `lin-pre-1` has run and, as registered, was read for no
prediction. No study box has run, and no data for any prediction exists.

The owner approved three things, and only these: this amendment, the kit update for it, and one more pre-flight box,
`lin-pre-2`, with a hard cap of 8 USD in total. The approval is recorded, paraphrased, on #2242
(issuecomment-7876550265). No study box and no further rental runs without a new owner line.

Line numbers are read at these commits:
- the package: `main` `2d22a5ba` (release 0.60.0). The launch commit merges it, and its package differs from it only in
  the feature's `lora.py`;
- `lora.py` and the kit: `93b611c7`, lin-pre-1's launch commit;
- the kernel package: grouped-nf4-gemm `30adb1bf` (v0.51.0), the kit's pin.

## 1. Why: lin-pre-1 ran the reference loop

- **The registration fixes the path** as the one the trainer takes for this model on the box, stated in the kit and the
  same in every arm. The kit stated the trainer's default (`lin_run.sh` 25-26): `FAST_TRAIN` unset, which is the
  per-expert reference loop. `train.py` 80-81 turns the fused path on only when `FAST_TRAIN` is `1`, or when
  `LAYER_MAJOR=1` implies it. lin-pre-1's receipt records `fast_train: false`.
- **lin-pre-1's numbers** (one H100 NVL, r = 16, `normal`, seed 0, 20 steps; #2242 issuecomment-7857305214):
  - load 89 s, median step 112.9 s, evaluation 182 s;
  - T = 23,844 s against a box's cap C = 10,602 s, so `lin_plan.py` named STOP: no tier fits.
- **At that step time** the study's 36 processes need about 226 GPU-hours for their 7,200 steps alone.
- **The fused expert path has run on this model.** On RLG's Qwen3.6 box, its training steps took 10 to 23 s against the
  reference's 37 to 42 s (`bench/rlg/RESULTS-rlg-families.md` 300-302). That was a different step: one batch of 512
  tokens on an L40S, under RLG's deterministic mode. It is not a projection for LIN; lin-pre-2 measures LIN's step.

## 2. The change: `FAST_TRAIN=1` in every arm

- **Every process runs the package trainer with `FAST_TRAIN=1`**, every arm and the pre-flight alike. Nothing else the
  trainer reads changes.
- **The trainer's code is unchanged.** `FAST_TRAIN` is a variable `train.py` already reads (80-81); only its value
  changes.
- **The step is still the plain loop.** `OFFLOAD_EXPERTS` and `LAYER_MAJOR` stay unset (68 and 74). So the experts stay
  resident, and each step runs the loop over micro-batches (675-691), never `layer_major_step` (651-667).
- **What `FAST_TRAIN=1` does** (`train.py` 460-478):
  - before the first evaluation, it turns gradient checkpointing on and calls `enable_fast_train(model, dgrad=True,
    absmax_dq=False)`;
  - it refuses the run if that patched no expert wrapper (472-474).
- **What `enable_fast_train` does** (`engines/fast.py` 865-1042):
  - it rebinds each `ExpertsLoRA` module's forward to `fused_experts_train_forward` (983-988);
  - the backward through the frozen experts takes grouped-nf4-gemm's dgrad kernel (`dgrad=True`);
  - it applies the defaults that ride on it (1004-1041): the fused rotary embedding, the fused frozen RMSNorm, the chunked
    LM loss where its threshold engages, e4b's reentrant checkpoint, and the fused q/k/v projection.
- **What those did on Qwen3.6**, as RLG's box recorded them (`RESULTS-rlg-families.md` 77-83):
  - the RMSNorm fused;
  - the rotary was patched and never called, because Qwen3.6 rotates only part of each head and the fused kernel hands
    those calls back to transformers;
  - the q/k/v fusion did not apply: it fuses `Qwen3MoeAttention` only (`engines/train_qkv_fuse.py` 58);
  - the MoE was patched on all 40 layers, none skipped.
- **The expert absmax** is double-quantized by the trainer's own resident default (`train.py` 92 and 412-413), as in
  lin-pre-1. `absmax_dq=False` only keeps `enable_fast_train` from doing it a second time.
- **One expert path for every forward.** The patch is made before the first evaluation (460-471), so the evaluations,
  the generations and every training step take it.
- **Every lever stays at its default.** The kit sets no `E4B_`, `GNF4_` or `NF4_QLORA_` variable, and refuses one set
  from outside, as before.
- **The Gated DeltaNet layers** still run transformers' torch functions, since neither flash-linear-attention nor
  causal-conv1d is on the box (as in lin-pre-1). `enable_fast_train` lists them as recurrent fallbacks (990), and every
  arm runs them alike.

## 3. The arm's draw reaches the fused path

- **The fused forward uses the module's own adapters.** It hands `gate_up_lora_A`, `gate_up_lora_B`, `down_lora_A`,
  `down_lora_B` and `scaling` to `nf4_qlora.fused_grouped_lora` (`fast.py` 811-820 and 842-851).
- **That function adds `scaling · B(A x)`** per expert group, from those tensors, to the frozen projection before the
  activation (`kernel/nf4_qlora.py` 1045-1050; `lora_delta_grouped` at 439).
- **Those are the parameters `ExpertsLoRA.__init__` drew** (`lora.py` 514-521). So the fused path's `A` is the arm's
  draw, and `B` starts at zero as before.
- **The attention adapters are not rebound**, since the q/k/v fusion does not apply to this model.
- **Measured on a CPU before this amendment.** `lin_measure.py`, with `FAST_TRAIN=1` added to its trainer environment
  (the change section 7 makes), ran through the real trainer:
  - the model was a two-layer Qwen3.5-MoE (transformers' class for Qwen3.6's text tower; hidden and expert width 64,
    8 experts, top-2);
  - only grouped-nf4-gemm's frozen grouped GEMM was stood in, since it needs CUDA;
  - every fused call received the modules' own `A` and `B`, and both expert modules were patched, with the dgrad
    backward and none skipped;
  - at r = 2, P1's ratio, `normal` over `fanin_normal`, read 6.9291 (gate/up) and 6.9270 (down), against
    √(3·64)/2 = 6.9282; P2's ratio read 1.0001 and 1.0002, with k = 1 in both arms.

  This checks the wiring. It is not a reading.

## 4. What changes in the predictions' reading

Nothing graded changes. The arms, the bars, the kinds and the predictions stand as registered and amended. The fused
path changes how a step is computed, the same in every arm.

- **P1 to P3.** The registration's mechanism holds on the fused path as on the reference loop. The delta is linear in
  `A` and zero while `B` is zero, so P1 against `fanin_normal` is exact in arithmetic, and the bars cover rounding.
  The fused path's token gather has a backward built on float atomics, so dL/dx varies in its last bits from process
  to process (`fast.py` 777-785). That is far below every bar.
- **P5.** Every arm's held-out losses are read on the fused path, at the same budget. No number from the reference
  path enters any prediction: lin-pre-1 is read for none.
- **P6.** It compares the three draws of a rank within one box, all on the fused path, and its bars stand. On this
  path the grouped kernels' groups, and the LoRA delta's padded block, are sized by the routing. The draws change the
  routing after the first non-zero step, as they changed the reference loop's rows per expert.
- **The claim rows** (the registration's Consequence) name the path. They hold for the fused expert path at the stated
  settings and extend to no other path.

## 5. The 0.60.0 defaults: backward prefetch and the backward index cache

- **Where 0.60.0 turns them on.** Both are on by default only for a `layer_major_step` whose experts are offloaded:
  - `layer_major_step` opens both defaults only for an offloaded step (`engines/layer_major.py` 375-381);
  - unset, `E4B_BACKWARD_PREFETCH` reads as on only while that scope is open (`engines/offload.py` 432-453), and it acts
    only where an offloaded expert stack is staged (750-752);
  - unset, `E4B_BACKWARD_INDEX_CACHE` is on for an offloaded `layer_major_step` and off for a resident one
    (`engines/index_cache.py` 51-58). The fused forward reaches it only while that step holds it (`fast.py` 853-856).
- **LIN's step is neither offloaded nor layer-major** (section 2). So both are off on LIN's path, in every arm.
- **Decision: both stay unset**, the shipped defaults, in every arm. Pinning them to 0 would change no computation on
  this path, and would add two levers set by hand to a lane registered on the trainer's defaults. The kit refuses
  either if it is set from outside, as it refuses every `E4B_` variable.
- **The receipt records each as it was:**
  - its value in the environment;
  - whether it read as on at the first training forward and at the first backward;
  - its counters at the end of the process (`BPF_STATS`; the index cache's `STATS`).
- **A receipt that shows either one engaged is VOID**, since it contradicts this section.

## 6. The dependency line

- **0.60.0's `[train]` extra now requires grouped-nf4-gemm** (`>= 0.43.0`, `pyproject.toml` 102).
- **The kit installs e4b without extras**, and installs grouped-nf4-gemm itself at the pin it already names: v0.51.0,
  `30adb1bf`, e4b CI's kernel commit (`lin_run.sh` 53 and 137-139). That meets the floor.
- **That release requires** torch `>= 2.8.0.dev0` and, on Linux, triton `>= 3.4` (its `pyproject.toml` 31 and 38).
  - The image's torch 2.8.0+cu128 meets the first, and the kit's constraint file still holds torch there (135).
  - lin-pre-1's box recorded triton 3.4.0, which meets the second.
- **lin-pre-1 installed the same package**, but did not run it for the experts. On the fused path, its `nf4_qlora` runs
  the expert projections.
- **On an H100 NVL its `auto` route is `grouped_mm`**: dequantize, then `torch._grouped_mm` (`kernel/nf4_route.py` 106-107
  and 118-145). TC1c's e4b receipts recorded that route on an H100
  (`bench/h2h-2026-10-02/tc1c/RESULTS-tc1c-samestack-h100.md` 109).
- **The tripwire records** the installed triton and the route the card takes.

## 7. The kit

- **Setting the variable.** `lin_run.sh` sets `FAST_TRAIN=1` for the box after its lever check, which still refuses a
  `FAST_TRAIN` set from outside. `lin_measure.py` sets it in each process's trainer environment, and refuses any other
  value set from outside.
- **The tripwire refuses the box (exit 9) before the model download** if the trainer would not take the fused path:
  - the trainer reads `FAST_TRAIN` as off, or `LAYER_MAJOR` or `OFFLOAD_EXPERTS` as on;
  - the trainer's fused block is not the one section 2 cites;
  - `nf4_qlora.fused_grouped_lora` does not import, or has no dgrad argument;
  - either 0.60.0 default reads as on.
- **Each process refuses before the model load** if the trainer did not read `FAST_TRAIN=1`.
- **The receipt** (`lin-receipt/3`; the pre-flight's is `lin-preflight/2`):
  - its path block records `fast_train`, the fused engagement (modules patched and skipped, the dgrad backward, the
    recurrent fallbacks) and the two 0.60.0 flags as section 5 says;
  - the kernels' counters (the route, the LoRA delta's path, the fusions that ride along) are recorded outside the
    path block, because they depend on the routing.
- **The rule.** The path block must show all of these, or the run is VOID, both for the plan (`lin_plan.py` refuses
  the receipt) and for every prediction (`lin_reduce.py`):
  - `fast_train: true`;
  - every `ExpertsLoRA` module patched, with the dgrad backward and none skipped;
  - neither 0.60.0 default engaged.

## 8. The second pre-flight, `lin-pre-2`

- **What it is.** One H100 NVL box, run id `lin-pre-2`. It runs the same process as lin-pre-1 (Amendment 1, section 5:
  r = 16, `normal`, `SEED` 0, `STEPS` 20, `EVAL_EVERY` 10), on the fused path. It measures load, step and evaluation
  times on that path, and it is read for no prediction.
- **The plan rule is Amendment 2's, unchanged.** `lin_plan.py` on its receipt names THREE, SIX, TWELVE or STOP. STOP
  means a further amendment before any box. Whatever it names, the study's boxes need their own owner line.
- **Cost: at most 8 USD in total**, setup and download included:
  - the rate is the 3.50 USD/h Amendment 2 uses, and the download is 80 GB at 0.02 USD/GB (1.60 USD);
  - the deadline is 1.8 h, so the worst case is 7.90 USD.
- **How the deadline was set.** By the cap and by `lin_run.sh`'s pre-install guard fit, not by an expected speed-up.
  The guard fit is 6,375 s (1.77 h), the shortest deadline the box accepts.
- **Why it is enough without a speed-up.** lin-pre-1's box ran about 62 minutes in all: 546 s before its process, and
  3,085 s in it (load, 20 steps, four evaluations). If the fused path is slower than that, the process's alarm and the
  deadline stop it, and the box reports what it reached.
- **The registration's host exclusion still applies.**

## Erratum, before lin-pre-2 (pushed alone, before any box)

An independent review of the kit at `5a921f66`, made before money was spent, found that section 8's deadline left too
little room. Four corrections; nothing graded changes, and the kit is unchanged.

1. **The deadline is 1.82 h, not 1.8 h; the worst case is 7.97 USD, not 7.90 USD** (3.50 USD/h × 1.82 h + the 1.60 USD
   download allowance), still within the owner's 8 USD cap. The guard fit at `bench/lin/lin_run.sh:126-133` needs 6,375 s
   left before the deadline when the runner reaches it, and the deadline counts from the launch. At 1.8 h (6,480 s) only
   105 s would cover box creation, ssh, the launcher's pre-flight, staging and the CUDA probe. lin-pre-1 used 98 s of it
   (its summary reads `need=6375s left=6382s`), so an ordinary slower start would refuse the box with exit 41 and end
   the read. 1.82 h leaves 177 s.
2. **"The shortest deadline the box accepts"** in section 8 is not 6,375 s: it is 6,375 s plus the time from the launch
   to the runner's guard check, about 6,473 s on lin-pre-1's timing.
3. **If the process runs past its alarm**, it does not report what it reached. The alarm (`bench/lin/lin_run.sh:327`)
   ends the Python process without running its `finally`, so no receipt is written, the box ends with exit 32 and only
   the process log is kept. Section 8's sentence saying otherwise is wrong. The alarm is 3,600 s; lin-pre-1's process
   took 3,085 s on the reference loop.
4. **Section 2's kernel.** On an H100 the fused path's backward through the frozen experts takes grouped-nf4-gemm's
   `grouped_mm` route, where `dgrad=True` runs `grouped_mm_dgrad`, not the dgrad kernel named in section 2. This is
   descriptive only; the receipt's kernel counters record which one ran.
