# `ead-h100-1-r1`: lane EAD's one box, CANNOT_TELL

One rented NVIDIA H100 PCIe (80 GB), launched on 2026-12-23 from `47aec150c81ef657d2d07e97349ea0657587305e`, the head of
`registration/ead`. The installed code, pins and digests are in `launch.json`; `registration.json` is the launcher's record of what the
box read. The box ran 8 training runs, read its verdict and exited 0. It stayed inside its time and spending limits, and its removal was
proven.

The first id, `ead-h100-1`, was created and did not start: the launch script compared the time limit with a rounded copy of itself and
refused before anything was installed. It measured nothing. The registration allows this retry. The two boxes together cost USD 3.58.

- `runs/*.json`: every training run with its settings, its steps and the loss of each scored row.
- `verdict.json`: the box's reading. `stop.json`: why the second question was not started.
- `SHA256SUMS`: the digests of every other file here. The logs are in the receipt store alone.

The reading is in [`../../RESULTS-ead.md`](../../RESULTS-ead.md).
