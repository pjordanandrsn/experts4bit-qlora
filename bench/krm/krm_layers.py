#!/usr/bin/env python3
# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane KBL's table of layers by length, at each of lane KRM's limits: krm_layers.json.   python krm_layers.py CONFIG_FOLDER > krm_layers.json
"Now" is that lane's own limit and its registered row, which its part of the box's tripwire makes again."""
import json
import sys

import krm_reduce as red
import kbl_layers


def tables(config, **more):
    of, old = kbl_layers.red.TABLE, kbl_layers.red.LIMIT_GB
    assert red.SETTINGS["now"] == old
    out = {"up_to": of["up_to"], "now": of["F"]}
    try:
        for setting in ("room", "all"):
            kbl_layers.red.LIMIT_GB = red.SETTINGS[setting]
            out[setting] = kbl_layers.table(config, up_to=of["up_to"], **more)["F"]
    finally:
        kbl_layers.red.LIMIT_GB = old
    return out


if __name__ == "__main__":
    print(json.dumps(tables(sys.argv[1])))
