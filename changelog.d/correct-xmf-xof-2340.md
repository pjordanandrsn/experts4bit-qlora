### Correction: lanes XMF, XOF and RPF are void for citation, and XMF's claim row is retired (#2340; docs and tests only)

- **What was wrong.** XMF's and XOF's registrations void a run when `main`'s package tree at the lane's merge is not the
  one the box installed. That happened to both (XMF: #2274 landed in between; XOF: #2299, #2304 and #2308). It happened to
  RPF too (#2261), under AGENTS.md section 10. None re-ran, and no RESULTS file said so. All three now say it at the top.
- **Withdrawn:** `moe_group=4`'s 1.513x step time and held-out reading on Mixtral-8x7B
  (`e4b.train.xmf.moe-group-4.layer-major-offload.mixtral.5090.2026-12-18`, now `retired`), with its README and STATUS
  sentences; lane XOF's held-out readings on OLMoE-1B-7B; and lane RPF's route-plan-reuse speeds, with their README
  sentence. The 0.59.0 and 0.60.0 release notes quote these lanes and are not edited.
- **Not shown to be wrong.** Whether the changes in between would have moved any number is not known.
- **Still standing, on lane FRP, whose run is not void:** under the opt-in fp32 router, `moe_group=4` passes the held-out
  check on OLMoE-1B-7B, and `moe_group > 1` there wants that router. README and STATUS now cite FRP for it alone.
- **Two bench files stop carrying a void reading:** FRP's Q2 licence (XOF's) and RDH's note on route-plan reuse (RPF's).
- **Section 10 reaches three more lanes.** FRL's seven runs and TPEAK's first box keep their claim rows as recorded
  exceptions, because the package code that changed was never called there; each RESULTS file gives the evidence. RLG's
  first box read nothing.
- No package file, registration, receipt or verdict changes.
