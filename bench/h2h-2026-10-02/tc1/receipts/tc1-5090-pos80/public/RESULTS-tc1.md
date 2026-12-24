# TC1 — Qwen3-30B-A3B on one RTX 5090: e4b vs Unsloth vs HF+PEFT vs axolotl at matched work, init and adapter precision (tc1)
Rule (tc1/TC1-PREREG.md): status per attempt in the vocabulary OK / REFUSED / OOM / INSTALL_FAILED / LOAD_FAULT / HARNESS_ERROR / ALARM / NOT_RUN; VALID/VOID per tp4's predicates plus the matched-set predicates (R3: matched init complete, fp32 adapters, step-0 held-out within 0.005 of e4b/reference_attn4_m); VERDICT exactly one of VALID / VOID / QUALITY_FAIL / OOM / UNSUPPORTED / HARNESS_ERROR / ALARM / NOT_RUN (QUALITY_FAIL = held-out |Δ| at N > 0.05 vs e4b/fused_attn4_m); positions = s/step ratios other/e4b from the medians over both draws (stability |d1-d2|/mean ≤ 5 % e4b / 10 % others, else UNSTABLE), quoted only when both arms are VALID; equivalence vs e4b/reference_attn4_m EQUIVALENT ≤ 0.02 / COMPARABLE ≤ 0.05 / else DIVERGENT; frozen base SAME-BYTES / DIFFERENT / N-A per slot; predictions P1–P10 (+ P1b) scored HELD / FALSIFIED / UNTESTED. VOID never enters a ratio or an equivalence reading. Nothing is licensed; no cross-box number is divided into these.
`versions.txt`
```
e4b 0.58.1 @605d21e67958fa94d5e73fc3a95ffcb5c8eae02d (GitHub main)
gnf4 0.51.0 @30adb1bfa76f95f9ce4a4c29734b8f36de907eca (GitHub main)
torch(e4b/hf) 2.8.0+cu128
triton(e4b/hf) 3.4.0
transformers(e4b/hf) 5.18.0
bitsandbytes(e4b/hf) 0.50.2
peft(hf) 0.21.2
huggingface_hub(e4b/hf) 2.8.0
httpx2(e4b/hf) 2.18.2
brotli(e4b/hf) 1.2.1
unsloth(unsloth-t28) 2026.10.8
unsloth_zoo(unsloth-t28) 2026.10.8
torch(unsloth-t28) 2.8.0+cu128
triton(unsloth-t28) 3.4.0
transformers(unsloth-t28) 5.17.0
bitsandbytes(unsloth-t28) 0.51.0
peft(unsloth-t28) 0.22.0
torchao(unsloth-t28) None
moe_backend(unsloth-t28) unsloth_triton
unsloth(unsloth) 2026.10.8
unsloth_zoo(unsloth) 2026.10.8
torch(unsloth) 2.12.1+cu130
triton(unsloth) 3.7.1
transformers(unsloth) 5.17.0
bitsandbytes(unsloth) 0.50.2
peft(unsloth) 0.21.2
torchao(unsloth) 0.18.0+cu130
moe_backend(unsloth) grouped_mm
e4b(t212) 0.58.1 (PyPI)
gnf4(t212) 0.51.0 (PyPI)
torch(e4b-t212) 2.12.1+cu130
bitsandbytes(t212) 0.50.2
peft(t212) 0.21.2
accelerate(t212) 1.15.0
transformers(t212) 5.17.0
```
`box.json`
```
{
 "box": "A",
 "run_id": "tc1-5090-pos80",
 "gpu": "NVIDIA GeForce RTX 5090",
 "driver": "595.99.02",
 "cpu": "Intel(R) Xeon(R) 676X",
 "nproc": 64,
 "mem_total_kb": "791325096",
 "cgroup_memory_max": "347888156672",
 "disk_root": "overlay         220G   71M  220G   1% /",
 "cgroup_cpu_max": "1228800 100000",
 "affinity_cpus": 64,
 "cgroup_cpuset_effective": "0-63",
 "registered_gpu_class": "5090",
 "prereg": "tc1/TC1-PREREG.md",
 "local_box": null,
 "local_snapshot": null
}
```

### Qwen3-30B-A3B (amendment 80: amendment 79's box at the 0.58.1 release, PyPI wheels, F15 v2, the card floor; two profiled draws each) (`qwen3pos80`, registered n_layers 48, attention census 192)
- model `Qwen/Qwen3-30B-A3B` @ `ad44e777bcd1`; tokens sha `bfc742f67e37`; N=60; fixture template alpaca seq 2048 micro-batch 2 × accum 4 lr 0.0002 r 16 α 16 optimizer adamw_8bit(lr=0.0002, weight_decay=0.001) schedule=linear warmup_steps=5 autocast False; e4b trainable 642514944; box_class RTX 5090 gpu NVIDIA GeForce RTX 5090
| framework | arm | status | validity | **VERDICT** | matched | init / dtype | step-0 class | N | s/step med(11+) | tok/s | peak GB | J/step | train first→last | held-out 0→final | quality Δ | engagement | trainable | regime | reason / why |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| e4b | fused_attn4_m_fd | **OK** | VALID | **VALID** | yes | matched:3407 (complete 12480/12480) / float32 | SAME-BYTES-CLASS (0.0000) | 60 | 2.084 | 745.6 | 26.500 | 687.8 | 2.0685→0.8178 | 1.9784→0.7558 | 0.0000 | patched 48 / kcalls 768 | 642514944 | 4-bit experts (e4b NF4) + NF4 attention |  |
| unsloth | ckpt_unsloth_m_fv | **OK** | VOID | **VOID** | yes | matched:3407 (complete 12480/12480) / float32 | NEAR (0.0241) | 60 | 1.330 | 937.4 | 24.221 | 529.6 | 2.0653→0.8138 | 1.9543→0.7539 | -0.0019 | stacks 96 / fwd 384 / u8 48 | 642514944 | 4-bit expert stacks + bnb-4bit attention (Params4bit stacks 96, Linear4bit 384) | card floor: busy SM median 2433.5 MHz < floor 2700 |
| unsloth | ckpt_unsloth_m_fv_d2 | **OK** | VOID | **VOID** | yes | matched:3407 (complete 12480/12480) / float32 | NEAR (0.0241) | 60 | 1.326 | 1043.4 | 24.221 | 514.5 | 2.0710→0.8198 | 1.9543→0.7581 | 0.0023 | stacks 96 / fwd 384 / u8 48 | 642514944 | 4-bit expert stacks + bnb-4bit attention (Params4bit stacks 96, Linear4bit 384) | card floor: busy SM median 2415.0 MHz < floor 2700 |
| e4b | fused_attn4_m_fd_d2 | **OK** | VALID | **VALID** | yes | matched:3407 (complete 12480/12480) / float32 | SAME-BYTES-CLASS (0.0000) | 60 | 2.092 | 782.7 | 26.500 | 612.2 | 2.0685→0.8177 | 1.9784→0.7567 | 0.0010 | patched 48 / kcalls 768 | 642514944 | 4-bit experts (e4b NF4) + NF4 attention |  |
- prologue `e4b/fused_attn4_m_fd` **56.6 s** before step 1 (21% of the arm): c1_before 19.3, c1_after 13.1, load_weights 12.9, eval0 7.7; unattributed 2.912; budget 1260.0
- prologue `unsloth/ckpt_unsloth_m_fv` **82.2 s** before step 1 (38% of the arm): c1_before 39.6, c1_after 20.0, load_weights 17.1, eval0 9.9; unattributed 9.442; budget 1260.0
- prologue `unsloth/ckpt_unsloth_m_fv_d2` **75.8 s** before step 1 (38% of the arm): c1_before 39.5, c1_after 20.0, load_weights 16.2, eval0 6.5; unattributed 7.579; budget 1260.0
- prologue `e4b/fused_attn4_m_fd_d2` **63.5 s** before step 1 (24% of the arm): c1_before 37.1, c1_after 13.1, load_weights 12.2, attn4 3.4; unattributed 1.366; budget 1260.0
- draws (R1): `e4b/fused_attn4_m_fd` STABLE (2.084/2.092 s, |Δ|/mean 0.4% vs 5%); `unsloth/ckpt_unsloth_m_fv` — (unsloth/ckpt_unsloth_m_fv is VOID)
- e4b internal parity: NO-ARM
- **NO MATCHED POSITION QUOTED (unsloth)** — not quoted: e4b STABLE / unsloth no receipt
- **NO MATCHED POSITION QUOTED (hf)** — not quoted: e4b STABLE / hf no receipt
- **NO MATCHED POSITION QUOTED (axolotl)** — not quoted: e4b STABLE / axolotl no receipt
- equivalence vs `e4b/fused_attn4_m` (I/H; EQUIVALENT iff both ≤ band = max(0.005, 3 × fused-vs-reference |Δ|) = none (no reference arm: COMPARABLE is the ceiling); COMPARABLE ≤ 0.05; draw-noise floor 0.0010): `unsloth/ckpt_unsloth_m_fv` **N-A** — validity: anchor VALID, arm VOID (VOID never enters an equivalence reading); `unsloth/ckpt_unsloth_m_fv_d2` **N-A** — validity: anchor VALID, arm VOID (VOID never enters an equivalence reading); `e4b/fused_attn4_m_fd_d2` **COMPARABLE** (median step |Δ| 0.0009, |Δ held-out at N| 0.0010, step-0 0.0000 SAME-BYTES-CLASS, |Δ loss at step 2| 0.0230, paired rows mean +0.0010 ± 0.0019 SE over 8, favouring arm 2 / anchor 6) — no reference arm ran: the EQUIVALENT band cannot be set, COMPARABLE is the ceiling
- matched_init_sha (B, name-free, canonical slot order): anchor `f7832488926eda91`; `e4b/fused_attn4_m_fd` same; `unsloth/ckpt_unsloth_m_fv` same; `unsloth/ckpt_unsloth_m_fv_d2` same; `e4b/fused_attn4_m_fd_d2` same
- frozen base (R5), anchor `e4b/fused_attn4_m`: gate_up nf4/64+dq sha e2bed944143e control detects, down nf4/64+dq sha f2ade29dafdb control detects, q_proj nf4/64 sha 5c5e402ce51d control detects
- frozen base `unsloth/ckpt_unsloth_m_fv`: gate_up **SAME-BYTES** (nf4/64+dq) control detects, down **SAME-BYTES** (nf4/64+dq) control detects, q_proj **N-A** (regime differs: anchor nf4/64 vs nf4/64+dq) control detects
- frozen base `unsloth/ckpt_unsloth_m_fv_d2`: gate_up **SAME-BYTES** (nf4/64+dq) control detects, down **SAME-BYTES** (nf4/64+dq) control detects, q_proj **N-A** (regime differs: anchor nf4/64 vs nf4/64+dq) control detects
- frozen base `e4b/fused_attn4_m_fd_d2`: gate_up **SAME-BYTES** (nf4/64+dq) control detects, down **SAME-BYTES** (nf4/64+dq) control detects, q_proj **SAME-BYTES** (nf4/64) control detects

## Verdicts
| family | arm | VERDICT | validity | quality | note |
|---|---|---|---|---|---|
| qwen3pos80 | e4b/fused_attn4_m_fd | **VALID** | VALID | 0.0000 |  |
| qwen3pos80 | unsloth/ckpt_unsloth_m_fv | **VOID** | VOID | -0.0019 | card floor: busy SM median 2433.5 MHz < floor 2700 |
| qwen3pos80 | unsloth/ckpt_unsloth_m_fv_d2 | **VOID** | VOID | 0.0023 | card floor: busy SM median 2415.0 MHz < floor 2700 |
| qwen3pos80 | e4b/fused_attn4_m_fd_d2 | **VALID** | VALID | 0.0010 |  |

## Amendment 80: the field recipe's same-stack position at the 0.58.1 release against Unsloth 2026.10.8 (PyPI wheels, F15 v2, the card floor)
| arm | VERDICT | s/step (11..N) | device ms / profiled step, kernels only | annotation ms (excluded) | F15 v2 | SM MHz busy median / clean | peak GB | held-out N |
|---|---|---|---|---|---|---|---|---|
| e4b/fused_attn4_m_fd | VALID | 2.084 | 1905.3 | 34.8 | — | 2872 / 0.8141 | 26.500 | 0.75577 |
| unsloth/ckpt_unsloth_m_fv | VOID | 1.330 | 1330.5 | 23.1 | ENGAGED | 2433.5 / 0.8971 | 24.221 | 0.75387 |
| unsloth/ckpt_unsloth_m_fv_d2 | VOID | 1.326 | 1330.9 | 19.0 | ENGAGED | 2415.0 / 0.8316 | 24.221 | 0.75805 |
| e4b/fused_attn4_m_fd_d2 | VALID | 2.092 | 1895.8 | 32.0 | — | 2872 / 0.8116 | 26.500 | 0.75674 |
- unsloth/ckpt_unsloth_m_fv: F15 v1 (reported, not binding): torch._grouped_mm 0/step against 6*L*A = 1152
- unsloth/ckpt_unsloth_m_fv_d2: F15 v1 (reported, not binding): torch._grouped_mm 0/step against 6*L*A = 1152
- unsloth/ckpt_unsloth_m_fv compile cache (reported, never ruled): Unsloth: Mega-cache no trusted bundle for key <key> (will compile locally and save on exit); Unsloth: Mega-cache saved bundle for key <key> (42385881 bytes)
- unsloth/ckpt_unsloth_m_fv_d2 compile cache (reported, never ruled): Unsloth: Mega-cache loaded bundle for key <key> (42385881 bytes); Unsloth: Mega-cache merged 28 artifact(s) from the existing bundle; Unsloth: Mega-cache saved bundle for key <key> (42396605 bytes)

**Amendment 80 rule: NOT_READ**
- two VALID profiled draws a side are registered: e4b ok, Unsloth missing

| prediction | family | verdict | evidence |
|---|---|---|---|
| P225 | qwen3pos80 | **HELD** | ckpt_unsloth_m_fv: ENGAGED (E 384/step on the triton path); ckpt_unsloth_m_fv_d2: ENGAGED (E 384/step on the triton path) |
| P226 | qwen3pos80 | **UNTESTED** | the rule read NOT_READ, so no ratio is quoted |

## Load gate (TC1-PREREG amendment 33): 0 draw(s) voided for host load and run again
Each line: the arm, the attempt, the median host load1 over that attempt's run, the gate. A VOID attempt's files are in loadvoid/; the last attempt of each arm stands whatever its load.

- `qwen3pos80/e4b/fused_attn4_m_fd attempt 0 load1_median 1.41 gate 6.0 status ok over 0`
- `qwen3pos80/unsloth/ckpt_unsloth_m_fv attempt 0 load1_median 1.59 gate 6.0 status ok over 0`
- `qwen3pos80/unsloth/ckpt_unsloth_m_fv_d2 attempt 0 load1_median 1.82 gate 6.0 status ok over 0`
- `qwen3pos80/e4b/fused_attn4_m_fd_d2 attempt 0 load1_median 1.77 gate 6.0 status ok over 0`
