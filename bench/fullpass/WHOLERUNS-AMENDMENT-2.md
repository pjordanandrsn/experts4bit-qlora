# Amendment 2 to the whole runs' plan: e4b's command names its torch

**Written on 2026-12-25, before anything was measured.** It corrects one sentence of [the plan](WHOLERUNS-PREREG.md) and adds one rule for a box that ends before its start. One limit of [Amendment 1](WHOLERUNS-AMENDMENT-1.md) rises: e4b's box with its refusals may cost $6.75 instead of $6.25. The $17.00 for all three stay, and nothing else changes.

**What happened.** e4b's development box installed all three libraries, and then ended at the plan's own rule that all three run on the same build of torch. e4b's command had brought torch 2.16.0 (CUDA 13.2), the other two 2.14.1 (CUDA 13.0). The plan says that `cu130` is "what the other two install". For e4b that was wrong: its page names no torch, so pip takes the newest. Unsloth's release allows only versions below 2.15. The fault is our kit's. No model was loaded, so the box did not count as a start, and there is no result.

**The change.** e4b's command names `torch==2.14.1`, on the development boxes and in the race. In the package index that is the `cu130` build, of the same commit that the other two install. **This is our change to our own command:** whoever installs e4b by its page today gets torch 2.16.0. It is listed in the settings beside Unsloth's named build, and the results say so.

**The rules now:**

- The check of the builds stays as it is. If a new release of torch, or anything else, makes them differ again, the box ends again, and the plan is amended in the open.
- A box that ends before its start through a fault of our kit is repeated once the fault is named and mended. It is counted in the results and named with its reason, like a refused machine.
