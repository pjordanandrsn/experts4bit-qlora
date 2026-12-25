# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Are a side's files in the host's memory right before its clock starts? (FULLPASS-PREREG.md, *Time*)

    fullpass_files.py memory                  the memory this box may use, against the floor
    fullpass_files.py warm DIR [DIR ...]      read every file once, then as ``check``
    fullpass_files.py check DIR [DIR ...]     the share of the files that is resident. Under the bar they are read once more
    fullpass_files.py compiled DIR [DIR ...]  whether every Python file has its compiled one, but for those that this Python can't read

One JSON line each. Exit 0 when it holds, 18 when it does not. The share comes from ``mincore``, which looks and reads nothing. Links are followed
and a file counts once.
"""

import argparse
import ctypes
import importlib.util
import json
import mmap
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

BAR = 0.99
FLOOR = 100 * 10**9                                        # bytes. A whole box with this model peaked at 97.6 GB (receipts of tc1-5090-91)
REFUSED = 18
LIMITS = ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes")


def files(folders):
    """Every file below the folders, by its real path, once. A folder that is not there is an error, not an empty one."""
    found = {}
    for top in folders:
        if not os.path.isdir(top):
            raise FileNotFoundError(top)
        for at, _, names in os.walk(top, followlinks=True):
            for n in names:
                p = os.path.realpath(os.path.join(at, n))
                if os.path.isfile(p) and os.path.getsize(p):
                    found[p] = os.path.getsize(p)
    if not found:
        raise FileNotFoundError(f"no files in {folders}")
    return found


def read(paths, threads=4):
    def one(p):
        with open(p, "rb", buffering=0) as fh:
            while fh.read(1 << 24):
                pass
    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(one, paths))


def resident(path):
    """Bytes of one file that are in the page cache."""
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mincore.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p)
    size, page = os.path.getsize(path), mmap.PAGESIZE
    with open(path, "rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_COPY) as m:
        first = ctypes.c_char.from_buffer(m)
        pages = (size + page - 1) // page
        seen = ctypes.create_string_buffer(pages)
        failed = libc.mincore(ctypes.addressof(first), size, seen)
        del first                                          # the map can't close while this points into it
        if failed:
            raise OSError(ctypes.get_errno(), "mincore", path)
    here = sum(b & 1 for b in seen.raw)
    return min(here * page, size)


def share(found):
    have = sum(map(resident, found))
    return have / sum(found.values())


def check(folders, bar=BAR, warm=False):
    t, found = time.monotonic(), files(folders)
    if warm:
        read(found)
    first = now = share(found)
    if first < bar:
        read(found)
        now = share(found)
    return {"files": len(found), "bytes": sum(found.values()), "share": round(now, 5), "share_at_first": round(first, 5), "bar": bar, "seconds": round(time.monotonic() - t, 1),
            "holds": now >= bar}


def compiled(folders):
    """``compileall`` ends 1 for a file that is no Python 3 and for a full disk alike, and 0 for a folder that is not there. So this looks for itself,
    with the Python whose compiled files they are. It walks as ``compileall`` does: links to folders are not followed."""
    n, bad, missing = 0, 0, []
    for top in folders:
        found = [os.path.join(at, x) for at, _, names in os.walk(top) if os.path.basename(at) != "__pycache__" for x in names if x.endswith(".py")]
        if not found:
            raise FileNotFoundError(f"no Python files in {top}")
        n += len(found)
        for p in found:
            if not os.path.isfile(importlib.util.cache_from_source(p)):
                try:
                    with open(p, "rb") as fh:
                        compile(fh.read(), p, "exec", dont_inherit=True)
                except (SyntaxError, ValueError):          # ValueError: a zero byte in the source
                    bad += 1
                else:
                    missing.append(p)
    return {"files": n, "not_this_python": bad, "missing": len(missing), "first_missing": missing[:3], "holds": not missing}


def memory(limits=LIMITS, meminfo="/proc/meminfo"):
    """The smaller of the machine's memory and this container's limit, in bytes. An unreadable machine is refused."""
    with open(meminfo, encoding="ascii") as fh:
        total = next(int(line.split()[1]) * 1024 for line in fh if line.startswith("MemTotal:"))
    for p in limits:
        try:
            with open(p, encoding="ascii") as fh:
                total = min(total, int(fh.read()))
        except (OSError, ValueError):                      # not this version of cgroups, or "max"
            pass
    return {"bytes": total, "floor": FLOOR, "holds": total >= FLOOR}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=("memory", "warm", "check", "compiled"))
    ap.add_argument("folders", nargs="*")
    o = ap.parse_args(argv)
    if (o.what == "memory") == bool(o.folders):
        ap.error("memory takes no folders, and the others need them")
    got = memory() if o.what == "memory" else compiled(o.folders) if o.what == "compiled" else check(o.folders, warm=o.what == "warm")
    print(json.dumps(got))
    return 0 if got["holds"] else REFUSED


if __name__ == "__main__":
    sys.exit(main())
