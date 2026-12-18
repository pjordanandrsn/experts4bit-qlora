# RPF Amendment 1 — the cross-lane registration rules (before any data)

Lane RPF (experts4bit-qlora#2258). `RPF-PREREG.md` was registered at `af39f314` without the eight registration rules of
`bench/common/README.md` ("Registration rules (new lanes)"), which every lane registered after them must state. This
amendment states them for RPF. It is written before any box, dry run or reading exists. It changes no arm, prediction,
bar or band. Where it differs from the registration (the run ids and the flicker rule), this amendment governs.

1. **Launch commit and stack.**
   - The launch commit is the lane head on `registration/rpf` at launch. At this amendment it is the commit that holds
     this file and the kit that follows it.
   - The stack under test is that commit's e4b, grouped-nf4-gemm 0.51.0 at `30adb1bfa76f95f9ce4a4c29734b8f36de907eca`,
     torch 2.8.0+cu128, transformers 5.18.0 and bitsandbytes 0.50.2.
   - A box launched from a later lane head first gets a pre-run note on the issue. It lists every change to the measured
     path (`engines/route_plan.py`, `fast.py`, `ckpt_offload.py`, `layer_major.py`, `offload.py`, the loader and the kit)
     since the previous launch commit, and says why the reading still stands.
2. **Run ids.** These replace the registration's ids and its flicker rule.
   - Reading ids, one per box allowed to start: `rpf-olmoe-5090-1` to `-3` and `rpf-mixtral-5090-1` to `-3`. An id is
     never reused.
   - Retry ids `rpf-<family>-5090-r1` to `-r8`, for a box after one that was created but did not start. A box did not
     start if it was NOT_RUN, or if its runner refused before its first install: the guard fit (rc 41), a host refusal
     (13 disk, 16 host RAM, 18 CUDA), the card (15) or the image's torch (28).
   - A refusal at create uses no id: the launcher receipts it under `<id>-refused-*`, and the next attempt takes the
     same id.
   - Ids are labels, not budget. Nothing parses an id's number; the caps below govern.
3. **Outcome classes**, read from the launcher's receipt and the runner's exit, never by hand:

   | outcome | started? | counts toward |
   |---|---|---|
   | refused at create | no | nothing |
   | NOT_RUN | no | nothing |
   | refused before the install (rc 41, 13, 15, 16, 18, 28) | no | rc 41 alone is no strike; two consecutive rc 41 on one family are one strike |
   | started | yes | the started-box cap. It is a strike only when not read: HARNESS_ERROR, a VOID reading, or a fault mid-install or mid-run |

4. **Cap, stop and worst case.**
   - At most **3** started boxes per family.
   - **Two strikes stop** that family until a simplification amendment lands.
   - The lane is bounded by the registration's money ceilings, counted as spent: at most 6 USD per box and 10 USD for the
     lane. A box launches only if the lane's spend so far plus that box's worst case stays within 10 USD.
   - A box that does not start costs its time to the refusal, at most about 0.25 USD: the launcher's 420 s ssh wait,
     staging, and the pre-install checks, at 1.00 USD/h, with no download.
5. **Boot slack.** The guard (the cap) keeps at least 540 s beyond the fit's need, and (540 s + fit) × 1.25 is within the
   guard. The fit is the runner's install-to-gate allowance plus the run's gate plus the 600 s reserve:

   | family | fit | need (× 1.25) | guard | guard − need |
   |---|---|---|---|---|
   | OLMoE | 1,500 + 2,400 + 600 = 4,500 s | 5,625 s | 7,200 s | 1,575 s |
   | Mixtral | 2,700 + 4,500 + 600 = 7,800 s | 9,750 s | 10,800 s | 1,050 s |

   `tests/test_rpf_kit.py` asserts both inequalities.
6. **Pins at the frozen commit, once closed.** When the lane records its verdicts, its tests assert its literal pins
   against that frozen commit (`git show <frozen>:<path>`), named in a constant.
7. **Every reducer gate fails closed.**
   - A missing speed-arm record makes the reading VOID.
   - A missing probe record, or a probe that could not start, makes P1 UNTESTED.
   - A missing `census.json` or arm makes P5 UNTESTED.
   - Each has a self-test with its evidence removed.
   - A missing census leaves P6 unread; P6 is REPORTING.
8. **A fetch never imports links.**
   - The rental fetch is `rsync -az --no-links`.
   - The dry box's tar fetch is followed by `find <dir> -type l`, which refuses with exit 22 before anything reads the
     tree.
