### TC1 amendment 84: amendment 80's confirmation box can be launched and read from today's `main`

Amendment 80's rule refused the device time that amendment 81's arm writes, so a box launched from any current commit would have read
NOT_READ. The rule now reads the arm's kernels-only `device_ms` as recorded, and refuses any profile that does not state that method or
does not match its own receipt. On amendment 79's four real profiles the two readings agree within 0.016 ms a step. The box also pins the
shared training stack to amendment 79's versions (bitsandbytes 0.50.2, peft 0.21.2, accelerate 1.15.0, transformers 5.17.0):
bitsandbytes 0.51.0 changes the 8-bit AdamW weight-decay order, and transformers decides the model code. A NaN or infinite figure now
voids its draw; before, it passed every bar. The launch commit becomes amendment 84's merge. No reading changes: no
such box has run.
