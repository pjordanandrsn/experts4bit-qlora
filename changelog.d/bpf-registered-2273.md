### BPF registered (#2273): backward prefetch (`E4B_BACKWARD_PREFETCH`) on P140's layer-major step, one RTX 5090, with its kit (bench and tests only)

Lane BPF asks whether prefetching the next layer's offloaded experts in the backward (#2274) makes `layer_major_step`
faster on P140's configuration (Qwen3-30B-A3B, experts offloaded, `enable_fast_train(dgrad=True)`, P140's recipe and data,
route-plan reuse on in both arms), byte for byte. No run has happened; none is authorized until #2273 carries an owner
line.
- **The registration** (`bench/bpf/BPF-PREREG.md`, committed alone on `registration/bpf` before the change was merged
  there and before the kit):
  - the design numbers: 339,738,624 B per layer, 47 of a backward's 48 stagings prefetched, why they sit on the critical
    path (borrowed box records), and what can hide;
  - the arms `off` and `on`, interleaved four presentations a training step (RPX's design, two arms);
  - the rule: VOID, REFUSED_MEMORY, and exact bindings of the copies by policy and the prefetch counters;
  - the predictions: identity under the deterministic mode at `moe_group` 1 and 4 (P1, P1x); gross gradient (P1g) and
    loss (P1s) checks on the speed run; speed P2 at RPX's bar 1.05, with a band [1.10, 1.40] and the hidden fraction of
    the box's own measured staging time; memory at most one staging plus 16 MiB (P3); held-out bits (P4).
- **The kit** (`bench/bpf/`, RPX's by named substitution):
  - `bpf_run.sh`: the box side under `bench/tc1/tc1_drive.sh`, with pins, lever and card refusals, the tripwire and a
    181-test premise on the card;
  - `bpf_box.py`: one process. The warm-up, the census, 34 steps of four presentations, and the probe with held-out
    losses; every call's copies by policy, copy times, prefetch stall and slack, and counters;
  - `bpf_reduce.py`: the rule, with 55 self-test cases;
  - `bpf_manifest_template.json`.
- **Tests** (`tests/test_bpf_kit.py`):
  - the two self-tests;
  - the bars, counts and premise against the registration and the runner, and the premise against the collected count;
  - the manifest template and its guards;
  - a CPU rehearsal that runs the real box script and reducer as processes on a tiny Qwen3-MoE. The change's counters
    bind on every call there, and the reducer VOIDs the rehearsal, as it must.
- **Amendment 1** (`bench/bpf/BPF-PREREG-AMENDMENT-1.md`, pushed alone): `bpf-5090-1` refused at its premise (USD
  0.117). Two layer-major cases of the side-stream stream-order test found no copy in flight, because the host outran a
  timed sleep, and failed before their byte check. The test now gates each copy until its layer is staged and always
  checks the bytes. `bench/bpf/bpf_drive.sh` hands the box's exit code to the launcher under BPF's own registered codes,
  so a premise refusal no longer reads as a harness error. Nothing else changes; `bpf-5090-2` is the reading.
