# HTG, Amendment 11 (2026-12-16, before its box starts): a new name for a box whose model download failed

A sibling of `HTG-PREREG.md` and its earlier amendments, none of which is edited. No bar moves.

Amendment 7's box `htg4k-mixtral-h100nvl-1` stopped while downloading the model, before the bake or any measurement:
14 of 26 files had arrived when a download raised `TypeError: process() takes no keyword arguments` inside the image's
HTTP client (`httpx2` 2.18.1, decoding a compressed response). The box exited 10 (`FETCH FAILED`); its launcher receipt
reads `HARNESS_ERROR` at 0.845 USD. It holds no measurement. Box `htg-mixtral-l40s-1` fetched the same revision on the
same image without error, so the failure is taken as transient. A run id is used once, so this amendment registers the
reading, before it starts, under a new name:

- `htg4k-mixtral-h100nvl-2`: exactly Amendment 7's `htg4k-mixtral-h100nvl-1` (family `mixtral`, the 4,096-token
  fixture, one H100 NVL, the same kit, predictions, bars and P4 bar of 117,440,512 B), on a host other than the first.
- `htg4k-mixtral-h100nvl-1` reads nothing: no prediction is read from it, and it licenses nothing.
- **If the download fails again,** no third box is rented on this kit: the next amendment first makes the kit retry the
  download, and says so.
- **Cost.** Worst case 10.75 USD (2.5 h at 3.50 USD/h plus 100 GB at 0.02 USD/GB). The owner line is on #2191.
