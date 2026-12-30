# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane DNM, Amendment 10, on the card: dnm_pad_card.py with this plan's arms and token budgets.

    dnm_bucket_card.py turns-2048 --out FOLDER            with dnm_bucket_reduce.environment in the environment; turns-4096 has the lane's own budget
    dnm_bucket_card.py pairs --out FOLDER --until SECOND

The pairs are taken from micro-batches of 2,048 places, because only there an arm without buckets has none."""
import sys
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "wholeruns")]
import dnm_bucket_reduce as red  # noqa: E402
import dnm_pad_card as C  # noqa: E402


counters_ = C.counters


def counters():
    """The pairs count which way the adapters went, too."""
    import nf4_qlora
    return {**counters_(), **{f"adapters {k}": (nf4_qlora.LORA_PATH_STATS, k) for k in red.WAYS}}


def main(argv=None):
    with mock.patch.object(C, "red", red.pad), mock.patch.object(C, "counters", counters), mock.patch.dict(C.R.SETTINGS, micro_tokens=red.BUDGET[red.USUAL]):
        return C.main(argv)


if __name__ == "__main__":
    sys.exit(main())
