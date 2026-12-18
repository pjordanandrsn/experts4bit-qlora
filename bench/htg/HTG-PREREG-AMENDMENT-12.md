# HTG, Amendment 12 (2026-12-16, before its box starts): Mixtral at 4,096 tokens after a host refused at pre-flight

A sibling of `HTG-PREREG.md` and its earlier amendments, none of which is edited. No bar moves.

Amendment 11's box `htg4k-mixtral-h100nvl-2` was rented and refused by the launcher's pre-flight before anything was
installed: the host offered 25 GB of free disk on `/root` against the 110 GB the check requires (220 GB were ordered).
Its receipt is `NOT_RUN` (0.005 USD) and holds no measurement; it reads nothing and licenses nothing.

- `htg4k-mixtral-h100nvl-3` takes the reading: exactly Amendment 7's `htg4k-mixtral-h100nvl-1` (family `mixtral`, the
  4,096-token fixture, one H100 NVL, the same kit, predictions, bars and P4 bar of 117,440,512 B), on a host other than
  the first two.
- **Should `htg4k-mixtral-h100nvl-3` also be refused at the launcher's pre-flight with nothing installed** (`NOT_RUN`),
  `htg4k-mixtral-h100nvl-4` takes the reading on the same terms. A pre-flight refusal measures nothing, so naming the
  next box here moves no bar. No box past `-4` is rented without a further amendment.
- Amendment 11's rule stands: a second model-download failure (exit 10) stops this reading until the kit retries the
  download.
- **Cost.** Worst case 10.75 USD per box that runs (2.5 h at 3.50 USD/h plus 100 GB at 0.02 USD/GB). The owner line is
  on #2191.
