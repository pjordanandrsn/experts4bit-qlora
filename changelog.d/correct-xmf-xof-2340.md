### Correction: lanes XMF and XOF are void for citation, and XMF's claim row is retired (#2340; docs and tests only)

- **What was wrong.** Both registrations void a run when `main`'s package tree at the lane's merge is not the one the box
  installed. That happened to both lanes (XMF: #2274 landed in between; XOF: #2299, #2304 and #2308). Neither re-ran, and
  neither RESULTS file said so. Both now say it at the top.
- **Withdrawn:** `moe_group=4`'s 1.513x step time and held-out reading on Mixtral-8x7B
  (`e4b.train.xmf.moe-group-4.layer-major-offload.mixtral.5090.2026-12-18`, now `retired`), with its README and STATUS
  sentences, and lane XOF's held-out readings on OLMoE-1B-7B. The 0.60.0 release notes quote both and are not edited.
- **Not shown to be wrong.** Whether the changes in between would have moved any number is not known.
- **Still standing, on lanes that are not void:** under the fp32 router, `moe_group=4` passes the held-out check on
  OLMoE-1B-7B (lane FRP). Under the stock router it is not recommended there, because its step-0 losses are past the gross
  bar (lane XFF's reading; it was cited to XMF).
- No package file, registration, receipt or verdict changes.
