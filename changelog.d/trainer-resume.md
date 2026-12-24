### An interrupted training run can be continued

`python -m experts4bit_qlora.train` with `SAVE_EVERY=N` writes `OUT/resume.pt` after every N completed steps, replacing the
previous one only once the new file is whole. The same command with `RESUME_FROM=OUT/resume.pt` goes on from there: trained
weights, optimizer, learning-rate schedule, random state, place in the data, token budget and best adapter. The frozen base is
not in the file; it is loaded and quantized again. The CUDA random states come back only on a machine with as many CUDA devices;
otherwise the run says so and goes on. Off by default.

A file from a different run is refused, and the message names what differs. Settings, seed and base model are compared before the
model loads, the data and the trained tensors after it. The base is recognised by its config and a sample of every tensor's
bytes, so the same weights in another folder or on another card go on. `TRAIN_ARENA` runs are not covered and are refused. If a snapshot cannot be written, on a full
disk say, the run goes on and keeps the previous one. On CPU a resumed run ends bit for bit as the uninterrupted one. On CUDA
expect it to be as close as two runs of the same command are. On one RTX 5090 (OLMoE-1B-7B, 24 steps, one seed) that was bit for
bit, on the reference path and on the fused one in its deterministic mode (`bench/rsm/RESULTS-rsm.md`, #2334).
