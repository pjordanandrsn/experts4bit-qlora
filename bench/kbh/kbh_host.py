# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""What kit KBH reads and sets of the host: the card's NUMA node, the groups of CPUs that share an L3 cache, one of them for the arms that are bound, and
what the kernel counts of one thread. Standard library only, Linux only: a file that cannot be read gives None and never an error, and the scoring says
which arm cannot be read without it."""
import ctypes
import os
import platform
import re
import resource
import time
from pathlib import Path

MIN_CORES = 4                                              # of a group: the two busy threads, the driver's own and one to spare
CALLS = {"x86_64": 238, "aarch64": 237}                    # set_mempolicy
MPOL_BIND = 2


def text(path):
    try:
        return Path(path).read_text(errors="replace")
    except OSError:
        return None


def cpulist(s):
    """``"0-3,64-67"`` as numbers."""
    out = set()
    for part in (s or "").strip().split(","):
        if part.strip():
            a, _, b = part.strip().partition("-")
            out |= set(range(int(a), int(b or a) + 1))
    return tuple(sorted(out))


def may_use():
    """The CPUs that this process may run on."""
    return os.sched_getaffinity(0)


def shown(cpus):
    """The same numbers as the kernel writes them."""
    runs = []
    for c in sorted(cpus):
        if runs and c == runs[-1][1] + 1:
            runs[-1][1] = c
        else:
            runs.append([c, c])
    return ",".join(str(a) if a == b else f"{a}-{b}" for a, b in runs)


def card_node(pci, root=Path("/")):
    """The NUMA node that the card hangs on; None when the kernel names none. ``pci`` as nvidia-smi writes it, with eight digits in front."""
    s = text(root / "sys/bus/pci/devices" / re.sub(r"^0{4}(?=[0-9a-f]{4}:)", "", pci.strip().lower()) / "numa_node")
    return int(s) if s and int(s) >= 0 else None


def nodes(root=Path("/")):
    """{node: its CPUs}"""
    base = root / "sys/devices/system/node"
    return {int(p.name[4:]): cpulist(text(p / "cpulist")) for p in sorted(base.glob("node[0-9]*"))} if base.is_dir() else {}


def shared_l3(cpu, root=Path("/")):
    for p in sorted((root / f"sys/devices/system/cpu/cpu{cpu}/cache").glob("index*")):
        if (text(p / "level") or "").strip() == "3":
            return cpulist(text(p / "shared_cpu_list"))
    return ()


def cores(cpus, root=Path("/")):
    """How many physical cores these CPUs are."""
    return len({text(root / f"sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list") or c for c in cpus})


def busy(seconds=2.0, root=Path("/"), sleep=time.sleep):
    """{cpu: the share of ``seconds`` that it was not idle}, everyone's work on this machine."""
    def read():
        out = {}
        for line in (text(root / "proc/stat") or "").splitlines():
            m = re.match(r"cpu(\d+) (.*)", line)
            if m:
                v = [int(x) for x in m.group(2).split()][:8]
                out[int(m.group(1))] = sum(v), v[3] + v[4]
        return out
    a = read()
    sleep(seconds)
    b = read()
    return {c: round(1 - (b[c][1] - a[c][1]) / max(1, b[c][0] - a[c][0]), 3) if b[c][0] > a[c][0] else 0.0 for c in b if c in a}


def choose(pci, allowed, root=Path("/"), load=None):
    """One group of CPUs that share an L3 cache: inside the card's NUMA node, with at least ``MIN_CORES`` physical cores of those that this container may
    use, and of such groups the least busy one just now; the first of equals. ``cpus`` is None, with the reason, when there is no such group."""
    node, all_nodes, allowed = card_node(pci, root), nodes(root), set(allowed)
    near = set(all_nodes.get(node, ())) if node is not None else set()
    out = {"node": node, "nodes": len(all_nodes), "node_is_the_whole_machine": len(all_nodes) == 1 or None if len(all_nodes) < 2 else False, "allowed": shown(allowed), "cpus": None}
    if not all_nodes or len(all_nodes) > 1 and not near:
        return {**out, "why": "the kernel does not say which NUMA node the card is on"}
    groups = {g for g in (tuple(c for c in shared_l3(c, root) if c in allowed) for c in (near & allowed if len(all_nodes) > 1 else allowed)) if g}
    fit = sorted(g for g in groups if cores(g, root) >= MIN_CORES)
    if not fit:
        return {**out, "why": f"no group of {MIN_CORES} cores that share an L3 cache" if groups else "the kernel names no L3 cache"}
    load = busy(root=root) if load is None else load
    of = {g: round(sum(load.get(c, 0.0) for c in g) / len(g), 3) for g in fit}
    best = min(fit, key=lambda g: (of[g], g))
    return {**out, "cpus": shown(best), "cores": cores(best, root), "groups": len(fit), "busy": of[best], "busiest": max(of.values())}


def bind_memory(node, n_nodes):
    """Memory of this process and what it starts from the card's node alone. A container is often not allowed to ask; then the kernel's own rule stays,
    which takes memory from the node that the asking CPU is on."""
    if node is None or n_nodes < 2:
        return "one node"
    call = CALLS.get(platform.machine())
    if call is None or os.uname().sysname != "Linux":
        return "not on this machine"
    libc, mask = ctypes.CDLL(None, use_errno=True), (ctypes.c_ulong * 16)()
    mask[node // 64] = 1 << (node % 64)
    ctypes.set_errno(0)
    if libc.syscall(call, MPOL_BIND, ctypes.byref(mask), 16 * 64) == 0:
        return "bound"
    return f"refused: {os.strerror(ctypes.get_errno())}"


# -- while it runs ---------------------------------------------------------------------------------------------------------------------------------
COUNTS = ("run_ns", "wait_ns", "migrations", "gave_up", "was_taken", "minor_faults", "major_faults", "last_cpu")


def thread(tid, root=Path("/proc/self/task")):
    """What the kernel has counted of thread ``tid`` until now: nanoseconds on a CPU and waiting for one, moves between CPUs, how often it gave up its CPU by
    itself and how often the CPU was taken from it, page faults without a disk and with one, and the CPU that it last ran on. In the order of ``COUNTS``."""
    d, stat = root / str(tid), None
    ran = (text(d / "schedstat") or "").split()
    s = text(d / "stat")
    if s:
        stat = s.rsplit(")", 1)[1].split()                 # from field 3 on
    moved = re.search(r"nr_migrations\s*:\s*(\d+)", text(d / "sched") or "")
    switches = [re.search(rf"^{k}:\s*(\d+)", text(d / "status") or "", re.M) for k in ("voluntary_ctxt_switches", "nonvoluntary_ctxt_switches")]
    return [int(ran[0]) if len(ran) == 3 else None, int(ran[1]) if len(ran) == 3 else None, int(moved.group(1)) if moved else None,
            *(int(m.group(1)) if m else None for m in switches), *(int(stat[i]) if stat else None for i in (7, 9, 36))]


def less(now, before):
    """``now`` less ``before``, both of ``thread``; the CPU that it ran on last stays as it is. All None for a thread that was not known yet."""
    if now is None or before is None:
        return [None] * len(COUNTS)
    return [*(None if a is None or b is None else a - b for a, b in zip(now[:-1], before[:-1])), now[-1]]


def state(tid, root=Path("/proc/self/task")):
    """R: it runs or could run; S: it waits; ? where the kernel does not say."""
    s = text(root / str(tid) / "stat")
    return s.rsplit(")", 1)[1].split()[0] if s else "?"


def allowed(tid, root=Path("/proc/self/task")):
    """The CPUs that thread ``tid`` may run on, as the kernel writes them."""
    m = re.search(r"^Cpus_allowed_list:\s*(\S+)", text(root / str(tid) / "status") or "", re.M)
    return m and m.group(1)


def mhz(cpu, root=Path("/")):
    s = text(root / f"sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_cur_freq") if cpu is not None else None
    return round(int(s) / 1e3) if s and s.strip().isdigit() else None


def throttled(root=Path("/")):
    """How often, and for how many microseconds, this container used up its share of CPU time: ``[times, microseconds]``. None where it isn't shown."""
    for path, key, ns in (("cpu.stat", "throttled_usec", 1), ("cpu/cpu.stat", "throttled_time", 1000)):      # the second is the older kind of cgroup
        s = text(root / "sys/fs/cgroup" / path) or ""
        found = [re.search(rf"^{k}\s+(\d+)", s, re.M) for k in ("nr_throttled", key)]
        if all(found):
            return [int(found[0].group(1)), int(found[1].group(1)) // ns]
    return [None, None]


PROCESS = ("cpu_ms", "major_faults", "gave_up", "was_taken", "read_bytes", "throttled", "throttled_us")


def process(root=Path("/")):
    """The same of the whole process with all its threads, and of its container, in the order of ``PROCESS``."""
    u = resource.getrusage(resource.RUSAGE_SELF)
    return [round((u.ru_utime + u.ru_stime) * 1e3, 3), u.ru_majflt, u.ru_nvcsw, u.ru_nivcsw, u.ru_inblock * 512, *throttled(root)]


# -- what two processes of one arm do not share ------------------------------------------------------------------------------------------------------------
PARTS = {"program": r"/python[\d.]*$", "heap": r"\[heap\]", "stack": r"\[stack\]", "libc": r"/libc[.-]", "libtorch": r"/libtorch_cpu\.so", "driver": r"/libcuda\.so"}
HUGE = ("Rss", "Anonymous", "AnonHugePages", "ShmemPmdMapped", "FilePmdMapped", "Private_Hugetlb", "Shared_Hugetlb", "Swap")


def layout(held=None, root=Path("/")):
    """Where this process lies: the start of its program, heap, stack and three libraries, every mapping of a megabyte or more that the driver made, and the
    buffers ``held``, {name: address}, with their place inside a page of 2 MB and the mapping around them. Then what decides that, the kernel's rule for random
    addresses and the seed of Python's hashes, and how much of the process is in huge pages."""
    maps = []
    for line in (text(root / "proc/self/maps") or "").splitlines():
        m = re.match(r"([0-9a-f]+)-([0-9a-f]+) \S+ \S+ \S+ \S+\s*(.*)", line)
        if m:
            maps.append((int(m.group(1), 16), int(m.group(2), 16), m.group(3)))
    kb = {k: int(v) for k, v in re.findall(r"^(\w+):\s+(\d+) kB", text(root / "proc/self/smaps_rollup") or "", re.M)}
    mode = re.search(r"\[(\w+)\]", text(root / "sys/kernel/mm/transparent_hugepage/enabled") or "")
    return {"random_addresses": (text(root / "proc/sys/kernel/randomize_va_space") or "").strip() or None, "hash_seed": os.environ.get("PYTHONHASHSEED"), "a_hash": hash("kbh"),
            "starts": {name: next((hex(a) for a, _, what in maps if re.search(p, what)), None) for name, p in PARTS.items()},
            "driver": [[hex(a), b - a, what] for a, b, what in maps if what.startswith("/dev/") and b - a >= 1 << 20][:200],
            "held": {name: [hex(at), at % (2 << 20), next((what or "no name" for a, b, what in maps if a <= at < b), None)] for name, at in (held or {}).items()},
            "huge_pages": mode and mode.group(1), "kb": {k: kb.get(k) for k in HUGE}}


def node_of(cpu, root=Path("/")):
    return next((n for n, cpus in nodes(root).items() if cpu in cpus), None)


def memory_by_node(path=Path("/proc/self/numa_maps")):
    """{node: GB} of this process's pages. None where the kernel does not say."""
    s, out = text(path), {}
    if s is None:
        return None
    for line in s.splitlines():
        size = re.search(r"kernelpagesize_kB=(\d+)", line)
        for node, pages in re.findall(r"\bN(\d+)=(\d+)", line):
            out[node] = out.get(node, 0) + int(pages) * int(size.group(1) if size else 4) * 1024
    return {k: round(v / 1e9, 3) for k, v in sorted(out.items())}
