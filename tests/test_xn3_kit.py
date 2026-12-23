"""Lane XN3's kit (bench/xn3/, XN3-PREREG.md): the reducer's and the box's self-tests; the registered bars, K and the power
table against the registration and the shipped power script; the runner as XMB's by named substitution; the manifest template;
and a CPU rehearsal of the real box script and the real reducer, each as a real process, on a tiny Qwen3-MoE (never a reading:
the reducer must VOID it, and say why).
"""
import json
import os
import re
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
XN3 = os.path.join(ROOT, "bench", "xn3")
XMB = os.path.join(ROOT, "bench", "xmb")
sys.path.insert(0, XN3)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import xn3_power  # noqa: E402
import xn3_reduce  # noqa: E402
from manifest_guard import holds  # noqa: E402


def _read(*p):
    with open(os.path.join(ROOT, *p)) as f:
        return f.read()


PREREG = _read("bench", "xn3", "XN3-PREREG.md")


def test_reducer_self_test():
    assert xn3_reduce.self_test() == 0


def test_xmbs_box_is_the_registered_bytes():
    """XN3's box imports XMB's unchanged: the bytes XN3-PREREG.md cites (registration/xmb's head, #2256's head)."""
    import hashlib

    want = "ca889a865a149f7175f6a127320bea49a9fa84ea5a6c7868d9efde6de975dfd2"
    with open(os.path.join(XMB, "xmb_box.py"), "rb") as f:
        assert hashlib.sha256(f.read()).hexdigest() == want
    assert want in PREREG


def test_box_self_test_imports_xmbs_box():
    r = subprocess.run([sys.executable, os.path.join(XN3, "xn3_box.py"), "--self-test"], capture_output=True, text=True,
                       timeout=300)
    assert r.returncode == 0 and "xn3_box self-test OK" in r.stdout, (r.stdout, r.stderr)


def test_the_reducer_holds_the_registered_rule():
    r = xn3_reduce
    assert (r.K, r.BAR, r.ALPHA, r.G1_BAR, r.G2_BAR) == (12, 0.02, 0.05, 1e-2, 0.9)
    assert (r.STAGE0, r.STEADY, r.N_LAYERS, r.WARM, r.TIMED, r.MEM_START_TOL) == (96, 95, 48, 2, 32, 16 * 2 ** 20)
    assert r.tags()[:6] == ("G1-01", "G2-01", "G4-01", "G4-02", "G2-02", "G1-02") and len(r.tags()) == 36
    assert r.DET_TAGS == ("D1a", "D1b")
    assert f"{r.t_ppf(0.95, 22):.4f}" == "1.7171" and f"{r.t_ppf(0.975, 22):.4f}" == "2.0739"
    for text in ("**K = 12**", "`t1 = t_{0.95, 22} = 1.7171`", "`t2 = t_{0.975, 22} = 2.0739`", "bar `B = 0.02`",
                 "`|gap| + t1 se <= B`", "`|gap| - t1 se > B`", "`|gap| > t2 se`", "`G1-01`"):
        assert text in PREREG, text
    # XMB's gross-check bars and engagement counts, borrowed unchanged
    sys.path.insert(0, XMB)
    import xmb_reduce
    assert (xmb_reduce.G1_BAR, xmb_reduce.G2_BAR, xmb_reduce.N3_BAR) == (r.G1_BAR, r.G2_BAR, r.BAR)
    assert all(xmb_reduce.expected_xmb(g) == r.expected_xmb(g) for g in (1, 2, 4))
    assert xmb_reduce.PINS == r.PINS and (xmb_reduce.STAGE0, xmb_reduce.STEADY) == (r.STAGE0, r.STEADY)


def test_the_registered_noise_estimates():
    s, n, up = xn3_power.sigma_hat(xn3_power.PAIRS_READ)
    assert (f"{s:.4f}", n, f"{up:.4f}") == ("0.0104", 5, "0.0152")
    assert "| **0.0104** | 5 | **0.0152** |" in PREREG
    s, n, up = xn3_power.sigma_hat({**xn3_power.PAIRS_READ, **xn3_power.PAIRS_VOID})
    assert (f"{s:.4f}", n, f"{up:.4f}") == ("0.0169", 8, "0.0223")
    assert "| 0.0169 | 8 | 0.0223 |" in PREREG
    # the pairs are the receipts' and P140's numbers, as the registration tabulates them
    for d in ("0.0098, 0.0018", "0.0101, 0.0044, 0.0293", "0.0057, 0.0570, 0.0142"):
        assert d in PREREG, d
    diffs = [abs(a - b) for a, b in list(xn3_power.PAIRS_READ.values()) + list(xn3_power.PAIRS_VOID.values())]
    assert [f"{x:.4f}" for x in diffs] == ["0.0098", "0.0018", "0.0101", "0.0044", "0.0293", "0.0057", "0.0570", "0.0142"]


def test_the_power_table_is_the_scripts():
    rows = re.findall(r"^\| (0\.0\d\d) \| (\d+) \| (.+) \|$", PREREG, re.M)
    assert len(rows) == 12
    for sigma, k, cells in rows:
        got = xn3_power.tables(ks=(int(k),), sigmas=(float(sigma),))
        assert got == [f"| {sigma} | {k} | {cells} |"], (sigma, k)


def test_k_is_the_registered_rules_smallest():
    """The registration's rule for K: the smallest K in the grid with P(EQUIV | 0) >= 0.85 and P(BEYOND | 0.04) >= 0.90 at
    sigma 0.015."""
    ok = [k for k in xn3_power.KS if xn3_power.power(k, 0.015, 0.0)["EQUIV"] >= 0.85
          and xn3_power.power(k, 0.015, 0.04)["BEYOND"] >= 0.90]
    assert ok[0] == xn3_reduce.K == 12


# The runner is XMB's with these substitutions, each applied once and in this order.
RUN_SUBS = [
    ("# bench/xmb/xmb_run.sh -- lane XMB, BOX side (bench/xmb/XMB-PREREG.md; #2245). Started by bench/tc1/tc1_drive.sh as its\n"
     "# TC1_RUNNER (TC1_EXTRA_STAGE carries this file, xmb_box.py, xmb_reduce.py, bench/p140/p140_box.py and the data slice\n"
     "# data.json), so it speaks tc1_drive's contract: the nonce handshake (TC1_RUN_NONCE within 30 s), summary.txt one line per\n",
     "# bench/xn3/xn3_run.sh -- lane XN3, BOX side (bench/xn3/XN3-PREREG.md; #2253). XMB's runner (bench/xmb/xmb_run.sh) by\n"
     "# named substitution: the lane, the staged files, the box script and its reducer, one tripwire line.\n"
     "# Started by bench/tc1/tc1_drive.sh as its TC1_RUNNER (TC1_EXTRA_STAGE carries this file, xn3_box.py, xn3_reduce.py,\n"
     "# bench/xmb/xmb_box.py, bench/p140/p140_box.py and the data slice data.json), so it speaks tc1_drive's contract: the\n"
     "# nonce handshake (TC1_RUN_NONCE within 30 s), summary.txt one line per\n"),
    ("# One process (xmb_box.py): one load of Qwen3-30B-A3B, the warm-up, the arms G1a G2a G4a G4b G2b G1b; then the reducer.",
     "# One process (xn3_box.py): one load of Qwen3-30B-A3B, XMB's warm-up, 12 rounds of g = 1, 2, 4, two REPORTING draws; "
     "the reducer."),
    ('xmb: $*"', 'xn3: $*"'),
    ("SRC=/root/xmb-e4bsrc ", "SRC=/root/xn3-e4bsrc "),
    ('# ---- the registered pins (XMB-PREREG.md "The arms and the run")',
     '# ---- the registered pins (XN3-PREREG.md "The stack", XMB\'s unchanged)'),
    ("for f in xmb_box.py xmb_reduce.py p140_box.py data.json; do", "for f in xn3_box.py xn3_reduce.py xmb_box.py p140_box.py "
     "data.json; do"),
    ('echo "XMB_DATA staged', 'echo "XN3_DATA staged'),
    ('assert hasattr(lm, "_XMB_VERIFIED") and set(lm.XMB_STATS) == {"guard", "dispatches", "micro_batches"}\n',
     'assert hasattr(lm, "_XMB_VERIFIED") and set(lm.XMB_STATS) == {"guard", "dispatches", "micro_batches"}\n'
     "from experts4bit_qlora.engines import fast\n"
     'assert "det_gather" in fast.FAST_TRAIN_STATS and not fast.det_gather_enabled(), "the gather lever: absent, or not at '
     'its default"\n'),
    ('print("xmb tripwire OK"', 'print("xn3 tripwire OK"'),
    ("python xmb_reduce.py --self-test", "python xn3_reduce.py --self-test"),
    ("python xmb_box.py --self-test", "python xn3_box.py --self-test"),
    ('say "the warm-up and the arms, one process"', 'say "the warm-up, the 36 arms and the two REPORTING draws, one process"'),
    ("exec @ARGV' python xmb_box.py --model", "exec @ARGV' python xn3_box.py --model"),
    ('grep -a "^XMB_LOAD"', 'grep -a "^XN3_LOAD"'),
    ('grep -a "^XMB_WARMUP\\|^XMB_STOP"', 'grep -a "^XMB_WARMUP\\|^XN3_STOP"'),
    ('grep -a "^XMB_ARM"', 'grep -a "^XN3_ARM"'),
    ('python xmb_reduce.py --dir "$W"', 'python xn3_reduce.py --dir "$W"'),
]


def test_the_runner_is_xmbs_by_named_substitution():
    src = _read("bench", "xmb", "xmb_run.sh")
    for old, new in RUN_SUBS:
        assert src.count(old) == 1, old
        src = src.replace(old, new)
    assert src == _read("bench", "xn3", "xn3_run.sh")
    assert "PREMISE_PASSED=72 " in src and "alarm 6000; exec @ARGV' python xn3_box.py" in src


def test_manifest_template():
    m = json.loads(_read("bench", "xn3", "xn3_manifest_template.json"))
    run = _read("bench", "xn3", "xn3_run.sh")
    assert m["preregistration"] == "experts4bit-qlora bench/xn3/XN3-PREREG.md, at the launch commit"
    assert m["work_id"] == "experts4bit-qlora#2253" and m["gpu"] == "RTX 5090" and m["run_id"] == "__XN3_RUN_ID__"
    assert "heads" not in m and "heads" in m["lane_record"]["filled_at_launch"]
    assert re.fullmatch(r"[0-9a-f]{40}", m["lane_record"]["launcher_head"])
    assert m["est_usd"] <= m["usd_per_hour"] * m["wallclock_h"] and m["usd_per_hour"] <= 1.0 and m["wallclock_h"] <= 2.5
    worst = m["usd_per_hour"] * m["wallclock_h"] + m["download_gb"] * m["max_download_usd_per_gb"]
    assert abs(worst - m["lane_record"]["worst_usd"]) < 1e-9 and worst <= 6.0
    assert "Worst case 2.5 x 1.00 + 65 x 0.02 = 3.80 USD" in PREREG
    assert re.search(r"^MIN_DISK_GB=(\d+);", run, re.M).group(1) == str(m["lane_record"]["min_disk_gb"])
    assert [x["machine_id"] for x in m["exclude_vast_machines"]] == ["56838", "34917"]
    assert "**56838**" in PREREG and "**34917**" in PREREG
    for g in m["guards"]:
        assert g["repo"] == "e4b" and holds(g["pattern"], _read(g["path"])), g
    staged = re.search(r'TC1_EXTRA_STAGE=\\?"([^"\\]+)', m["command"]).group(1).split()
    for f in staged:
        if not f.startswith("$HOME"):
            assert os.path.exists(os.path.join(ROOT, f)), f
    names = {os.path.basename(f) for f in staged}
    for f in re.search(r"^for f in (.+?); do", run, re.M).group(1).split():
        assert f in names, f
    assert "TC1_RUNNER=xn3_run.sh" in m["command"] and "GNF4_SHA=" + xn3_reduce.PINS["gnf4_commit"] in m["command"]


# ------------------------------------------------------------------------------------------------- the rehearsal --

def test_cpu_rehearsal_of_the_box_and_the_reducer(tmp_path):
    """The real box script on CPU (``--smoke``: fp32, nothing pinned, no fused path; one round), then the real reducer. The
    warm-up, three main arms and the deterministic pair run; each records every step's losses and the gather counter; the
    reducer VOIDs the rehearsal and names why."""
    pytest.importorskip("bitsandbytes")
    from test_xmb_kit import _tiny_checkpoint

    model_dir = tmp_path / "tiny"
    model_dir.mkdir()
    _tiny_checkpoint(str(model_dir))
    rows = [{"instruction": f"say {i % 7} things", "input": "", "output": f"ok {i}"} for i in range(400)]
    (tmp_path / "data.json").write_text(json.dumps(rows))
    out = tmp_path / "out"
    out.mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith(("E4B_", "GNF4_", "NF4_QLORA_"))}
    env["PYTHONPATH"] = ROOT + os.pathsep + env.get("PYTHONPATH", "")
    env["CUDA_VISIBLE_DEVICES"] = ""
    r = subprocess.run([sys.executable, os.path.join(XN3, "xn3_box.py"), "--smoke", "--smoke-rounds", "1", "--model",
                        str(model_dir), "--data", str(tmp_path / "data.json"), "--outdir", str(out), "--revision", "tiny"],
                       capture_output=True, text=True, timeout=1800, env=env)
    assert r.returncode == 0, (r.stdout[-3000:], r.stderr[-3000:])
    warm = json.loads((out / "warmup.json").read_text())
    assert warm["error"] is None and [c["moe_group"] for c in warm["calls"]] == [1, 2, 4]
    assert warm["recipe"]["k"] == 12 and warm["recipe"]["tags"] == list(xn3_reduce.tags())
    layers = 3
    hexes = {}
    for tag in ("G1-01", "G2-01", "G4-01") + xn3_reduce.DET_TAGS:
        a = json.loads((out / f"arm_{tag}.json").read_text())
        g = 1 if tag.startswith("D") else int(tag[1])
        assert a["adapter_sha_at_start"] == a["adapter_sha_snapshot"] == warm["adapter_sha_snapshot"]
        assert len(a["steps"]) == 34 and "oom" not in a and "error" not in a, tag
        assert a["heldout_hex"] == float(a["heldout"]).hex() and a["moe_group"] == g
        assert all(len(s["losses_hex"]) == 4 for s in a["steps"])                    # every step's losses kept
        assert all(s["kernel"]["FAST_TRAIN_STATS"] == {"det_gather": 0} for s in a["steps"])   # no fused path on CPU
        assert a["det_gather_env"] == ("1" if tag.startswith("D") else None)
        want = {"dispatches": 0, "micro_batches": 0} if g == 1 else {"dispatches": 2 * layers * -(-4 // g),
                                                                       "micro_batches": 2 * layers * 4}
        assert all(s["xmb"] == want for s in a["steps"]), (tag, a["steps"][0]["xmb"])
        assert a["steps"][0]["grads_vs_ref"]["n_tensors"] > 0
        hexes[tag] = a["step0_hex"]
    assert hexes["D1a"] == hexes["D1b"] == hexes["G1-01"]
    assert not (out / "arm_G1-02.json").exists()
    v = subprocess.run([sys.executable, os.path.join(XN3, "xn3_reduce.py"), "--dir", str(out), "--out",
                        str(out / "verdict.json")], capture_output=True, text=True, timeout=300)
    assert v.returncode == 0, v.stderr
    verdict = json.loads((out / "verdict.json").read_text())
    assert verdict["verdict"] == "VOID"
    rs = verdict["reasons"]
    assert any("patched 0, not 48" in x for x in rs) and any("off-pin" in x for x in rs)
    assert any("arm G1-02 is missing" in x for x in rs)
