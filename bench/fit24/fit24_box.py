#!/usr/bin/env python3
# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Look FIT24 on the box, the second one: lane KML's helper (kml_box.py, the same commands) with this look's pins, card, settings and hooks. New here: the card is an RTX 4090 with nothing
else on it, ``tripwire`` also writes down how much memory CUDA hands out there and which defaults are off, and the layers by length are computed again for this card."""
import importlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _d in (HERE, HERE.parent / "kml", HERE.parent / "kbl", HERE.parent / "common"):      # in the repository; on the box every file lies beside this one
    if _d.is_dir() and str(_d) not in sys.path:
        sys.path.append(str(_d))
import fit24_look as look  # noqa: E402
import kml_box as kml  # noqa: E402

FAM, PLAN = "qwen3fit24", Path("bench/fit24/FIT24-LOOK-2.md")
FILES = {"bench/fit24/fit24_run.sh": None, "bench/fit24/fit24_box.py": None, "bench/fit24/fit24_hook.py": None, "bench/fit24/fit24_look.py": None,
         "bench/fit24/fit24_layers.json": None, str(PLAN): None,      # this look's own
         # lane KBR's, KBL's and KML's, at the bytes of lane KBR's box
         "bench/kbr/kbr_hook.py": "3b920a253feb0afb48e7100ad41230adb8880be28cad996458e1713ae7119420",
         "bench/kbr/kbr_reduce.py": "9c3fd3afdf2563ec76aed43613d02b2959e6fd24bcb3c40f4d8c7486539a3590",
         "bench/kbl/kbl_hook.py": "1e51fe6228e46bda8bf6a3e6689f21c5d0d3ed7714a6c41758a9eac5807b8fbb",
         "bench/kbl/kbl_reduce.py": "7be04a1453c648518edabf102f147a7246bf719c11df97cd4c0c605c887b2c61",
         "bench/kbl/kbl_layers.py": "1a5eec0c8ed6596a2ecf522f6393e0eb8586282e9b41c1bdd22c8191194b338f",
         "bench/kbl/kbl_layers.json": "50ea6963259716e9f715421e09964edfddcbb7019cc2d4050e034cef32a39d94",
         "bench/kml/kml_box.py": "3d4951f499ffa339ebe62b4e3078d55866874cfb18de08930aeb190f7e3be308",
         "bench/kml/kml_hook.py": "8954aa0781c1460d64fb5b58767a7ff0c15455467cbf92391af15b6ccd6a6862",
         "bench/kml/kml_reduce.py": "8ac3ef04347ba3015e50a35bd0ecec76ce4a6cedbe2f527c79034223914c6a8b",
         **{f: sha for f, sha in kml.FILES.items() if not f.startswith("bench/kml/") or f.endswith("kml_grad_gate.py")}}
Refused, DRAWS = kml.Refused, kml.DRAWS
BUSY_MIB = 600                                        # used on the card before we start; an idle one shows a few MiB
_kml = {name: getattr(kml, name) for name in ("check", "door", "draw", "gate", "tripwire")}


def check(*env):
    return _kml["check"](*env).replace("KML", "FIT24")


def door(*where):
    said = _kml["door"](*where)
    box = {**json.loads((DRAWS / "box.json").read_text(encoding="utf-8")), "python": list(sys.version_info[:3]), "used_mib_before": kml._smi("memory.used")[0]}
    (DRAWS / "box.json").write_text(json.dumps(box, indent=1) + "\n", encoding="utf-8")
    if box["card"] != look.CARD:                      # there is an RTX 4090 D with as much memory and fewer cores
        raise Refused(f"card {box['card']!r}, not {look.CARD!r}", 18)
    if not box["used_mib_before"].isdigit() or int(box["used_mib_before"]) > BUSY_MIB:
        raise Refused(f"{box['used_mib_before']} MiB of the card are in use before we start", 18)
    return said


def table(config, card=look.CAPABILITY):
    """{setting: the longest micro-batch, in padded positions, that keeps at least 1, 2, ... layers}, on this card, from the package that is installed."""
    import kbl_layers
    out = {}
    for arm, gb in look.LIMITS.items():
        if gb is not None:
            kbl_layers.red.LIMIT_GB = gb
            out[arm] = kbl_layers.table(config, card=card)["F"]
    return out


def config():
    """The model's configuration alone, a few kB: the weights are fetched only if the table is right."""
    from huggingface_hub import hf_hub_download
    return str(Path(hf_hub_download(kml.MODEL, "config.json", revision=kml.REVISION)).parent)


def tripwire():
    said = _kml["tripwire"]()
    import nf4_grouped
    import torch
    from experts4bit_qlora.engines import adamw8bit, kept_tensors, one_node_loss, triton_prebind
    shim = importlib.import_module("_triton_shim")
    here = torch.device("cuda")
    if torch.cuda.get_device_capability() != look.CAPABILITY:
        raise Refused(f"compute capability {torch.cuda.get_device_capability()}, not {look.CAPABILITY}", 9)
    must = {"the one-node loss works 128 positions at a time and is off until asked for": one_node_loss.ROWS == 128 and not one_node_loss.one_node_loss_requested(),
            "the optimizer waits once a step": adamw8bit.AdamW8bit.one_wait is True, "bitsandbytes' own update can be called directly": adamw8bit._kernel("cuda") is not None,
            "a kept layer hooks its saved tensors one by one": kept_tensors.DIRECT is True and kept_tensors._trial() is True,
            "both packages bind their launches under this Triton": triton_prebind._triton_version() in triton_prebind.SUPPORTED_TRITON and shim._triton_version() in shim.PREBIND_TRITON}
    off = [what for what, on in must.items() if not on]
    if off:
        raise Refused(f"not so with the installed packages: {'; '.join(off)}", 9)
    if table(config()) != look.TABLE:
        raise Refused("the installed package keeps other numbers of layers by length than fit24_layers.json", 9)
    free, total = torch.cuda.mem_get_info()
    as_5090 = bool(nf4_grouped._is_rtx_5090(here))    # no: one write, one upload and the 64-row tile are defaults of that card alone
    card = {"handed_out": int(total), "free_at_the_start": int(free), "capability": list(look.CAPABILITY), "shader_modules": int(nf4_grouped._sm_count(here)), "defaults_of_the_5090": as_5090}
    (DRAWS / "card.json").write_text(json.dumps(card, indent=1) + "\n", encoding="utf-8")
    return f"{said}; layers by length as planned; CUDA hands out {total / 1e9:.3f} GB; the RTX 5090's defaults are {'ON' if as_5090 else 'off'}"


def draw(tag, work):
    argv, env = _kml["draw"](tag, work)
    argv[argv.index("--prereg") + 1] = str(PLAN)
    return argv, {**env, "TC1_BOX_CLASS": "RTX 4090", "TC1_ARM_HOOK": "fit24_hook:make", "TC1_ARM_HOOK_SHA256": kml.sha256("fit24_hook.py")}


def gate(tag, work):
    argv, env = _kml["gate"](tag, work)               # it starts from ``draw`` above
    return argv, {**env, "TC1_ARM_HOOK": "fit24_hook:gate"}


red = look
CARD, CARD_MIB = "4090", (24000, 25000)           # cards of this name with more memory soldered on exist
for _name in ("red", "FAM", "PLAN", "FILES", "CARD", "CARD_MIB", "check", "door", "draw", "gate", "tripwire"):
    setattr(kml, _name, globals()[_name])
kml.KNOBS = (*kml.KNOBS, "KBL_", "KBR_", "NF4_", "FIT24_")

if __name__ == "__main__":
    sys.exit(kml.main(sys.argv[1:]))
