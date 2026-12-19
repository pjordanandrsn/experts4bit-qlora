### BIX registered (#2303): backward prefetch with the backward's index tensors kept on the device (`E4B_BACKWARD_INDEX_CACHE`) on P140's layer-major step, one RTX 5090, with its kit (bench and tests only)

Lane BIX asks whether keeping the backward's index tensors on the device makes backward prefetch's expert copy overlap
the backward on P140's configuration (Qwen3-30B-A3B, experts offloaded, `enable_fast_train(dgrad=True)`, P140's recipe
and data, route-plan reuse on in every arm), and so speeds up `layer_major_step`, byte for byte. No run has happened; none
is authorized until #2303 carries an owner line.
- **The registration** (`bench/bix/BIX-PREREG.md`, committed alone on `registration/bix` before the change was merged
  there and before the kit), **Amendment 1** (the box reports its anonymous and file-backed resident memory, after a BPH
  box's peak resident set read 81.7 GiB) and **Amendment 2** (the fused route's uploads, which the change now covers by
  building the dgrad's tiles ahead; the memory bound; the host RAM floor at 88 GiB of what the box may use; no
  credentials; uploads by site) and **Amendment 3** (upload sites read only in the census and the probe, never in a timed
  presentation; one spare memo entry per dispatch; two more token variables refused).
- **The arms:** `off`, `bpf` (prefetch), `bpfx` (prefetch and the change) and `idx` (the change alone), at `moe_group` 1
  and 4, sixteen presentations a training step in a Williams-square order.
- **The questions:** Q1, `bpfx1` against `off1` at BPF's bar (1.05, with self-pairs); Q2, the device's busy time drops by
  at least half the prefetch copies' time; P2, the change leaves the backward with no pinned index upload; BPH's identity
  checks over four arms and a 16 MiB memory bar. REPORTING: every other pair, the `moe_group=4` block, an upload trace
  from the profiler (bytes, waits, uploads that started only after a prefetch copy ended), upload counts per arm, and the
  host's class.
- **The kit** (`bench/bix/`): `bix_box.py`, `bix_reduce.py`, `bix_run.sh`, `bix_drive.sh` and the manifest template,
  BPH's by named substitution, with `tests/test_bix_kit.py` (self-tests, the bars against the text, the box's backward
  reader, the driver's codes, and a CPU rehearsal of the real box script and reducer).
