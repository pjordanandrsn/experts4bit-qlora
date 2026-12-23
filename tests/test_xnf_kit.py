"""Lane XNF's kit (bench/xnf/, XNF-PREREG.md): the reducer's and the box's self-tests; the sources the kit imports, pinned to
the bytes the registration cites; XN3's statistics, pinned to their source at registration/xn3's a1e2d486; the registered
rule and the power tables against the registration and the shipped power script; the runner as XMB's by XN3's named
substitutions and then XNF's; the manifest template; and a CPU rehearsal of the real box script (both processes) and the
real reducer, each as a real process, on a tiny Qwen3-MoE (never a reading: the reducer must VOID it, and say why).
"""
import hashlib
import inspect
import json
import os
import re
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
XNF = os.path.join(ROOT, "bench", "xnf")
sys.path.insert(0, XNF)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import xnf_power  # noqa: E402
import xnf_reduce  # noqa: E402
from manifest_guard import holds  # noqa: E402


def _read(*p):
    with open(os.path.join(ROOT, *p)) as f:
        return f.read()


PREREG = _read("bench", "xnf", "XNF-PREREG.md")


def test_reducer_self_test():
    assert xnf_reduce.self_test() == 0


def test_box_self_test():
    pytest.importorskip("torch")
    r = subprocess.run([sys.executable, os.path.join(XNF, "xnf_box.py"), "--self-test"], capture_output=True, text=True,
                       timeout=300)
    assert r.returncode == 0 and "xnf_box self-test OK" in r.stdout, (r.stdout, r.stderr)


# The sources the kit imports unchanged, at the bytes XNF-PREREG.md cites (main at 8796d61a).
SOURCES = {
    ("bench", "xmb", "xmb_box.py"): "ca889a865a149f7175f6a127320bea49a9fa84ea5a6c7868d9efde6de975dfd2",
    ("bench", "xfr", "xfr_box.py"): "eda30bfff5c4a56a0bd5d7bddce50483f9b9b74dd209cdd67223abc3d538b64e",
    ("bench", "frl", "frl_router.py"): "d7626f7760fd7a8fdf17f2a14120f930ddf80514c97b68bede4062f6738b8d7d",
    ("bench", "p140", "p140_box.py"): "47e887de17a3827e503199a4fba18464f7012290d23e81d0a5ed2b82cde7368a",
}


def test_the_imported_sources_are_the_registered_bytes():
    for parts, want in SOURCES.items():
        with open(os.path.join(ROOT, *parts), "rb") as f:
            assert hashlib.sha256(f.read()).hexdigest() == want, parts
        assert f"`{want}`" in PREREG, parts


# XN3's reducer (bench/xn3/xn3_reduce.py at a1e2d486 on registration/xn3): each function's source, sha256 of its text.
XN3_FUNCTIONS = {
    "_betacf": "ded1ca6711a3bd81e1ad799b8ce3bde30117c606e0c35d61cb36b2a377277e47",
    "betainc": "4c81e61d4d5768063f2ce163d0c9435843eb7cfd8791d86e326477ce7788d6ff",
    "gammainc": "0179c9e05014f62a864b7bf451ed28e99112be3d97c3e5369d0d054b62afcb8b",
    "t_cdf": "b4564f736ab5ba54f5689129ca2012b769b1915feddd6877ba0ab87a1c754992",
    "_bisect": "ed4d90de5c04dfcb9bda67d303bc4f103867436460f61b2e46a81bd5b6e45c1b",
    "t_ppf": "fba53688c0ea20a95a8a6f1d193245cb5dcd84b7951acb89244ab1fe2e6ccfae",
    "chi2_ppf": "25905e5ae0bdffd744ba2dd33c9dae2bdb5ca3f30b0a5487560545f8ed1a43f0",
    "contrast": "1e8b16aaea8f7df4c943fd169c88d7d96bbfcb28cf192c8c9d9890d1f0c5dbf8",
    "sd_interval": "c4399d7db811539809ed976300d18120ff341ed8cc3dd718a032815023bc6f6e",
    "_spearman": "235b3d4f29c65a337144b5b450586f8053868d2c904f80d689319a2c57e86cae",
}


def test_xn3s_statistics_are_its_bytes():
    for name, want in XN3_FUNCTIONS.items():
        src = inspect.getsource(getattr(xnf_reduce, name))
        assert hashlib.sha256(src.encode()).hexdigest() == want, name


def test_the_reducer_holds_the_registered_rule():
    r = xnf_reduce
    assert (r.K, r.K_C, r.KC_MIN, r.ROUND_S, r.DEADLINE_MARGIN_S) == (12, 12, 6, 420, 900)
    assert (r.BAR, r.ALPHA, r.G1_BAR, r.G2_BAR, r.BF16_EXACT_MAX) == (0.02, 0.05, 1e-2, 0.9, 0.01)
    assert (r.STAGE0, r.STEADY, r.N_LAYERS, r.WARM, r.TIMED, r.MEM_START_TOL) == (96, 95, 48, 2, 32, 16 * 2 ** 20)
    assert r.tags()[:6] == ("F1-01", "F2-01", "F4-01", "F4-02", "F2-02", "F1-02") and len(r.tags()) == 36
    assert r.control_tags()[:4] == ("B1-01", "B4-01", "B4-02", "B1-02") and len(r.control_tags()) == 24
    assert [r.expected_router_calls(g) for g in (1, 2, 4)] == [280, 144, 76]
    assert f"{r.t_ppf(0.95, 22):.4f}" == "1.7171" and f"{r.t_ppf(0.975, 22):.4f}" == "2.0739"
    assert f"{r.t_ppf(0.95, 44):.4f}" == "1.6802"
    for text in ("**K = 12**", "`t1 = 1.7171`, `t2 = 2.0739`", "`t_{0.95, 44} = 1.6802`", "bar `B = 0.02`",
                 "`|gap| + t1 se <= B`", "`|gap| - t1 se > B`", "`|gap| > t2 se`", "`ROUND_S` = 420 s",
                 "less 900 s", "less 600 s", "under **6**", "`2 x 34 x ceil(4 / g) + 8`", "(280, 144",
                 "at least 3,120 s away", "`I = (mean_B4 - mean_B1) - (mean_F4 - mean_F1)`", "FRL's bar"):
        assert text in PREREG, text
    sys.path.insert(0, os.path.join(ROOT, "bench", "xmb"))
    import xmb_reduce
    assert (xmb_reduce.G1_BAR, xmb_reduce.G2_BAR, xmb_reduce.N3_BAR) == (r.G1_BAR, r.G2_BAR, r.BAR)
    assert all(xmb_reduce.expected_xmb(g) == r.expected_xmb(g) for g in (1, 2, 4))
    assert xmb_reduce.PINS == r.PINS and (xmb_reduce.STAGE0, xmb_reduce.STEADY) == (r.STAGE0, r.STEADY)


def test_the_power_tables_are_the_scripts():
    want = xnf_power.table_contrast() + xnf_power.table_contrast_xn3_sds()
    rows = re.findall(r"^\| (0\.0\d{3}|XN3's sds, g = \d) \| ([0-9. |]+) \|$", PREREG, re.M)
    assert [f"| {a} | {b} |" for a, b in rows][:5] == want
    want = xnf_power.table_control()
    rows = re.findall(r"^\| (0\.0\d{3}) \| (0\.\d\d \| 0\.\d\d \| 0\.\d\d \| 0\.\d\d \| 0\.\d\d \| 0\.\d\d) \|$", PREREG, re.M)
    assert [f"| {a} | {b} |" for a, b in rows] == want
    want = xnf_power.table_joint()
    rows = re.findall(r"^(\| (?:all of it|half of it|none of it|no shift on the box) \| .+ \|)$", PREREG, re.M)
    assert rows == want


# The runner is XMB's by XN3's substitutions (tests/test_xn3_kit.py at a1e2d486, its RUN_SUBS, copied), then XNF's.
XN3_RUN_SUBS = [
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
#: sha256 of XN3's runner at a1e2d486: the first stage of the derivation must land on it exactly.
XN3_RUN_SHA = "787b8222c494cbed119bc56102c39271bb66c39fb560a2e70bb713a545b30361"

XNF_RUN_SUBS = [
    ("# bench/xn3/xn3_run.sh -- lane XN3, BOX side (bench/xn3/XN3-PREREG.md; #2253). XMB's runner (bench/xmb/xmb_run.sh) by\n"
     "# named substitution: the lane, the staged files, the box script and its reducer, one tripwire line.\n"
     "# Started by bench/tc1/tc1_drive.sh as its TC1_RUNNER (TC1_EXTRA_STAGE carries this file, xn3_box.py, xn3_reduce.py,\n"
     "# bench/xmb/xmb_box.py, bench/p140/p140_box.py and the data slice data.json), so it speaks tc1_drive's contract: the\n",
     "# bench/xnf/xnf_run.sh -- lane XNF, BOX side (bench/xnf/XNF-PREREG.md; #2269). XN3's runner (bench/xn3/xn3_run.sh on\n"
     "# registration/xn3 at a1e2d486, itself XMB's by named substitution) by named substitution: the lane, the staged files,\n"
     "# the box script and its reducer, the switch's tripwire lines, and two box processes in place of one.\n"
     "# Started by bench/tc1/tc1_drive.sh as its TC1_RUNNER (TC1_EXTRA_STAGE carries this file, xnf_box.py, xnf_reduce.py,\n"
     "# bench/xfr/xfr_box.py, bench/frl/frl_router.py, bench/xmb/xmb_box.py, bench/p140/p140_box.py and the data slice\n"
     "# data.json), so it speaks tc1_drive's contract: the\n"),
    ("# One process (xn3_box.py): one load of Qwen3-30B-A3B, XMB's warm-up, 12 rounds of g = 1, 2, 4, two REPORTING draws; "
     "the reducer.",
     "# Two processes (xnf_box.py): the fp32 router (one load, XMB's warm-up, 12 rounds of g = 1, 2, 4), then the bf16 control\n"
     "# (one load, XMB's warm-up, up to 12 rounds of g = 1, 4 before its deadline); the reducer."),
    ('xn3: $*"', 'xnf: $*"'),
    ("SRC=/root/xn3-e4bsrc ", "SRC=/root/xnf-e4bsrc "),
    ('# ---- the registered pins (XN3-PREREG.md "The stack", XMB\'s unchanged)',
     '# ---- the registered pins (XNF-PREREG.md "The stack", XN3\'s and XMB\'s unchanged)'),
    ("for f in xn3_box.py xn3_reduce.py xmb_box.py p140_box.py data.json; do",
     "for f in xnf_box.py xnf_reduce.py xfr_box.py frl_router.py xmb_box.py p140_box.py data.json; do"),
    ('echo "XN3_DATA staged', 'echo "XNF_DATA staged'),
    ('assert hasattr(nf4_qlora, "LORA_PATH_STATS") and hasattr(nf4_grouped, "PREFILL_BM_STATS") and hasattr(nf4_route, '
     '"ROUTE_STATS")\n',
     'assert hasattr(nf4_qlora, "LORA_PATH_STATS") and hasattr(nf4_grouped, "PREFILL_BM_STATS") and hasattr(nf4_route, '
     '"ROUTE_STATS")\n'
     "import frl_router as FR  # the staged switch: the kernels package must not import, the registered variants\n"
     'FR.refuse_kernels()\n'
     'assert FR.VARIANTS == ("bf16", "fp32"), FR.VARIANTS\n'),
    ('print("xn3 tripwire OK"', 'print("xnf tripwire OK"'),
    ("python xn3_reduce.py --self-test", "python xnf_reduce.py --self-test"),
    ("python xn3_box.py --self-test", "python xnf_box.py --self-test"),
    ("# ---- one process: the load, the warm-up, the six arms\n"
     'say "the warm-up, the 36 arms and the two REPORTING draws, one process"\n'
     "perl -e 'alarm 6000; exec @ARGV' python xn3_box.py --model \"$snap\" --revision \"$QWEN_REV\" --data data.json "
     "--outdir \"$W\" > logs/box.log 2>&1\n"
     "rc=$?\n"
     '{ echo "box rc=$rc"; grep -a "^XN3_LOAD" logs/box.log | tail -1; } | tee -a summary.txt\n'
     'grep -a "^XMB_WARMUP\\|^XN3_STOP" logs/box.log | cut -c1-400 | tee -a summary.txt\n'
     'grep -a "^XN3_ARM" logs/box.log | cut -c1-400 | tee -a summary.txt\n'
     '[ "$rc" = 0 ] || { tail -8 logs/box.log | cut -c1-300 | tee -a summary.txt; echo "THE BOX SCRIPT FAILED (rc=$rc): the '
     'reducer reads what exists" | tee -a summary.txt; }\n'
     'python xn3_reduce.py --dir "$W"',
     "# ---- two processes: the fp32 router's 36 arms, then the bf16 control until its deadline\n"
     "box(){  # router alarm_s: one box process, its lines into summary.txt\n"
     '  say "the $1 router: the load, the warm-up and its rounds, one process"\n'
     "  perl -e \"alarm $2; exec @ARGV\" python xnf_box.py --router \"$1\" ${3:+--deadline-epoch \"$3\"} --model \"$snap\" "
     "--revision \"$QWEN_REV\" \\\n"
     "    --data data.json --outdir \"$W\" > \"logs/box_$1.log\" 2>&1\n"
     "  rc=$?\n"
     '  { echo "box $1 rc=$rc"; grep -a "^XNF_LOAD" "logs/box_$1.log" | tail -1; } | tee -a summary.txt\n'
     '  grep -a "^XMB_WARMUP\\|^XNF_STOP\\|^XNF_DEADLINE" "logs/box_$1.log" | cut -c1-400 | tee -a summary.txt\n'
     '  grep -a "^XNF_ARM" "logs/box_$1.log" | cut -c1-400 | tee -a summary.txt\n'
     '  [ "$rc" = 0 ] || { tail -8 "logs/box_$1.log" | cut -c1-300 | tee -a summary.txt; echo "THE $1 BOX PROCESS FAILED '
     '(rc=$rc): the reducer reads what exists" | tee -a summary.txt; }\n'
     "  return $rc\n"
     "}\n"
     "DL=${TC1_DEADLINE_EPOCH:-0}; DL=${DL%%.*}; [ \"$DL\" -gt 0 ] 2>/dev/null || DL=$((START + 9000))   # none: 2.5 h "
     "from the start\n"
     "F_ALARM=$((DL - 600 - $(date +%s))); [ \"$F_ALARM\" -lt 6000 ] || F_ALARM=6000; [ \"$F_ALARM\" -ge 60 ] || "
     "F_ALARM=60   # XMB's 6,000 s, inside the deadline (alarm 0 would be none)\n"
     "box fp32 \"$F_ALARM\"\n"
     "frc=$?\n"
     "CTL_DEADLINE=$((DL - 900)); CTL_ALARM=$((DL - 600 - $(date +%s)))                  # XNF-PREREG.md: the control's "
     "deadline\n"
     'if [ "$frc" = 0 ] && [ $((CTL_DEADLINE - $(date +%s))) -ge 3120 ]; then             # 600 s + KC_MIN x ROUND_S\n'
     "  box bf16 \"$CTL_ALARM\" \"$CTL_DEADLINE\"\n"
     "else\n"
     '  echo "XNF_CONTROL_SKIPPED fp32 rc=$frc, $((CTL_DEADLINE - $(date +%s)))s before the control\'s deadline" | tee -a '
     'summary.txt\n'
     "fi\n"
     'python xnf_reduce.py --dir "$W"'),
    (": > summary.txt; mkdir -p logs\n", ": > summary.txt; mkdir -p logs; START=$(date +%s)\n"),
]


def test_the_runner_is_xn3s_by_named_substitution():
    src = _read("bench", "xmb", "xmb_run.sh")
    for old, new in XN3_RUN_SUBS:
        assert src.count(old) == 1, old
        src = src.replace(old, new)
    assert hashlib.sha256(src.encode()).hexdigest() == XN3_RUN_SHA
    for old, new in XNF_RUN_SUBS:
        assert src.count(old) == 1, old
        src = src.replace(old, new)
    assert src == _read("bench", "xnf", "xnf_run.sh")
    assert "PREMISE_PASSED=72 " in src and 'box fp32 "$F_ALARM"' in src and "-ge 3120 ]" in src


def test_manifest_template():
    m = json.loads(_read("bench", "xnf", "xnf_manifest_template.json"))
    run = _read("bench", "xnf", "xnf_run.sh")
    assert m["preregistration"] == "experts4bit-qlora bench/xnf/XNF-PREREG.md, at the launch commit"
    assert m["work_id"] == "experts4bit-qlora#2269" and m["gpu"] == "RTX 5090" and m["run_id"] == "__XNF_RUN_ID__"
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
    assert "TC1_RUNNER=xnf_run.sh" in m["command"] and "GNF4_SHA=" + xnf_reduce.PINS["gnf4_commit"] in m["command"]


# ------------------------------------------------------------------------------------------------- the rehearsal --

def test_cpu_rehearsal_of_both_processes_and_the_reducer(tmp_path):
    """The real box script on CPU (``--smoke``: fp32, nothing pinned, no fused path; one round), under the fp32 router and
    then the bf16 control, then the real reducer. Each process writes its warm-up, its round's arms and its receipt; the
    fp32 arms count each layer's router calls as registered; the reducer VOIDs the rehearsal and names why."""
    pytest.importorskip("bitsandbytes")
    from test_xmb_kit import _tiny_checkpoint

    model_dir = tmp_path / "tiny"
    model_dir.mkdir()
    _tiny_checkpoint(str(model_dir))
    rows = [{"instruction": f"say {i % 7} things", "input": "", "output": f"ok {i}"} for i in range(400)]
    (tmp_path / "data.json").write_text(json.dumps(rows))
    out = tmp_path / "out"
    out.mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith(("E4B_", "GNF4_", "NF4_QLORA_", "FRL_"))}
    nok = tmp_path / "nokernels"                         # the box installs no kernels package (FRL's switch refuses one)
    nok.mkdir()
    (nok / "sitecustomize.py").write_text('import sys\nsys.modules["kernels"] = None\n')
    env["PYTHONPATH"] = os.pathsep.join([str(nok), ROOT, env.get("PYTHONPATH", "")])
    env["CUDA_VISIBLE_DEVICES"] = ""
    layers = 3
    for router, tags in (("fp32", ("F1-01", "F2-01", "F4-01")), ("bf16", ("B1-01", "B4-01"))):
        r = subprocess.run([sys.executable, os.path.join(XNF, "xnf_box.py"), "--smoke", "--smoke-rounds", "1", "--router",
                            router, "--model", str(model_dir), "--data", str(tmp_path / "data.json"), "--outdir", str(out),
                            "--revision", "tiny"], capture_output=True, text=True, timeout=1800, env=env)
        assert r.returncode == 0, (router, r.stdout[-3000:], r.stderr[-3000:])
        warm = json.loads((out / f"warmup_{router}.json").read_text())
        assert warm["error"] is None and [c["moe_group"] for c in warm["calls"]] == [1, 2, 4] and warm["router"] == router
        assert warm["recipe"] == json.loads(json.dumps(xnf_reduce.RECIPE))
        hexes = {}
        for tag in tags:
            a = json.loads((out / f"arm_{tag}.json").read_text())
            g = int(tag[1])
            assert a["adapter_sha_at_start"] == a["adapter_sha_snapshot"] == warm["adapter_sha_snapshot"]
            assert len(a["steps"]) == 34 and "oom" not in a and "error" not in a, tag
            assert a["heldout_hex"] == float(a["heldout"]).hex() and a["moe_group"] == g and a["router"] == router
            assert all(len(s["losses_hex"]) == 4 for s in a["steps"])
            assert all(s["kernel"]["FAST_TRAIN_STATS"] == {"det_gather": 0} for s in a["steps"])
            want = {"dispatches": 0, "micro_batches": 0} if g == 1 else {"dispatches": 2 * layers * -(-4 // g),
                                                                           "micro_batches": 2 * layers * 4}
            assert all(s["xmb"] == want for s in a["steps"]), (tag, a["steps"][0]["xmb"])
            calls = [xnf_reduce.expected_router_calls(g)] * layers if router == "fp32" else [None] * layers
            assert a["router_calls"] == calls, (tag, a["router_calls"])
            assert a["steps"][0]["grads_vs_ref"]["n_tensors"] > 0
            hexes[tag] = a["step0_hex"]
        assert not (out / f"arm_{tags[0][0]}1-02.json").exists()
        rr = json.loads((out / f"router_{router}.json").read_text())
        assert rr["variant"] == router and rr["rounds_run"] == 1 and rr["stopped_by_deadline"] is False
        ev = rr["receipt"]["evidence"]
        assert len(ev) == layers and all(e["rebound"] == (router == "fp32") for e in ev)
        if router == "fp32":
            assert all(e["weight_bits_equal"] and e["logits_dtypes"] == ["torch.float32"] for e in ev)
        assert rr["receipt"]["tf32_at_start"] == rr["receipt"]["tf32_at_receipt"] == xnf_reduce.TF32_OFF
    v = subprocess.run([sys.executable, os.path.join(XNF, "xnf_reduce.py"), "--dir", str(out), "--out",
                        str(out / "verdict.json")], capture_output=True, text=True, timeout=300)
    assert v.returncode == 0, v.stderr
    verdict = json.loads((out / "verdict.json").read_text())
    assert verdict["verdict"] == "VOID" and verdict["control"]["status"] == "UNTESTED"
    rs = verdict["reasons"]
    assert any("patched 0, not 48" in x for x in rs) and any("off-pin" in x for x in rs)
    assert any("arm F1-02 is missing" in x for x in rs)


def test_the_box_runs_its_rounds_in_order():
    pytest.importorskip("torch")
    sys.path.insert(0, XNF)
    import xnf_box
    assert [r for r, _ in xnf_box.rounds_of(xnf_reduce.control_tags())] == list(range(1, 13))
