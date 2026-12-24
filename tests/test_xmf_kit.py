"""Lane XMF's kit (bench/xmf/, XMF-PREREG.md, #2277): the reducer's and the box's self-tests; the registered rule, the speed
arithmetic, the power table and K against the registration and the shipped scripts; the copied statistics block and the
borrowed box pinned by bytes; the family tables in agreement; the runner as XMB's by named substitution; the guard fit; the
manifest templates; and a CPU rehearsal of the real box script and the real reducer, each as a real process, on a tiny OLMoE
and a tiny Mixtral (never a reading: the reducer must VOID it, and say why).
"""
import hashlib
import json
import math
import os
import re
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
XMF = os.path.join(ROOT, "bench", "xmf")
sys.path.insert(0, XMF)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import xmf_reduce  # noqa: E402
from manifest_guard import holds  # noqa: E402


def _read(*p):
    with open(os.path.join(ROOT, *p)) as f:
        return f.read()


PREREG = _read("bench", "xmf", "XMF-PREREG.md")
FAMS = ("olmoe", "mixtral")


def _sha(path):
    with open(os.path.join(ROOT, path), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def test_reducer_self_test():
    assert xmf_reduce.self_test() == 0


def test_box_self_test_imports_xmbs_box():
    r = subprocess.run([sys.executable, os.path.join(XMF, "xmf_box.py"), "--self-test"], capture_output=True, text=True,
                       timeout=300)
    assert r.returncode == 0 and "xmf_box self-test OK" in r.stdout, (r.stdout, r.stderr)


def test_borrowed_files_are_the_bytes_the_kit_was_built_on():
    """XMF's box imports XMB's box and P140's fixture unchanged; the runner is XMB's by substitution; the driver is TC1's."""
    assert _sha("bench/xmb/xmb_box.py") == "ca889a865a149f7175f6a127320bea49a9fa84ea5a6c7868d9efde6de975dfd2"
    assert _sha("bench/p140/p140_box.py") == "47e887de17a3827e503199a4fba18464f7012290d23e81d0a5ed2b82cde7368a"
    assert _sha("bench/xmb/xmb_census.py") == "21ae54d0bbcca953a8a3615e928725c2fb549934296dd3365c6fff8f76d84d30"


def test_the_statistics_block_is_xn3s_byte_for_byte():
    src = _read("bench", "xmf", "xmf_reduce.py")
    start = src.index("# " + "-" * 105 + " statistics --\n")
    end = src.index("# " + "-" * 108 + " records --\n")
    block = src[start:end]
    assert hashlib.sha256(block.encode()).hexdigest() == "c146791ffb6d18839273857a510526ceef2b21705e42cef6e7f4417ef39bc067"
    assert "c146791ffb6d18839273857a510526ceef2b21705e42cef6e7f4417ef39bc067" in PREREG


def test_the_reducer_holds_the_registered_rule():
    r = xmf_reduce
    assert (r.K, r.K_MIN, r.BAR, r.ALPHA, r.G1_BAR, r.G2_BAR, r.S_MIN) == (20, 12, 0.02, 0.05, 1e-2, 0.9, 1.05)
    assert (r.SELF_LO, r.SELF_HI, r.MEM_BAR, r.MEM_START_TOL) == (0.98, 1.02, 24 * 2 ** 30, 16 * 2 ** 20)
    assert f"{r.t_ppf(0.95, 38):.4f}" == "1.6860" and f"{r.t_ppf(0.975, 38):.4f}" == "2.0244"
    for text in ("**K = 20**", "K_MIN = 12", "`t1 = 1.6860` and `t2 = 2.0244` on 38 df", "bar `B = 0.02`",
                 "`|gap| + t1 se <= B`", "`|gap| - t1 se > B`", "`|gap| > t2 se`", "**[0.98, 1.02]**", "**1.05**",
                 "**24 GiB**", "**0.9**", "**0.044 s**", "**0.686 s**", "`G1_a G4_a G4_b G1_b`"):
        assert text in PREREG, text
    assert r.order(0) == [("G1", "a"), ("G4", "a"), ("G4", "b"), ("G1", "b")]
    assert r.tags("olmoe")[:6] == ("G1-01", "G2-01", "G4-01", "G4-02", "G2-02", "G1-02")
    assert r.tags("mixtral")[:4] == ("G1-01", "G4-01", "G4-02", "G1-02")
    for g, n in ((2, 16), (4, 16), (4, 32)):
        assert r.expected_xmb(g, n) == {"dispatches": 2 * n * (4 // g), "micro_batches": 8 * n}


def test_the_family_tables_agree():
    import xmf_census as C
    run = _read("bench", "xmf", "xmf_run.sh")
    for f in FAMS:
        fam = xmf_reduce.FAMILIES[f]
        assert C.SPEC[f] == (fam["n"], fam["experts"], fam["top_k"], fam["hidden"], fam["inter"]) and C.ROUTE[f] == fam["route"]
        m = re.search(rf"FAMILY={f}; MODEL=(\S+); MODEL_REV=([0-9a-f]{{40}})", run)
        assert m and m.groups() == (fam["model"], fam["revision"]), f
        assert f"`{fam['model']}` @ `{fam['revision']}`" in PREREG
        assert abs(C.L1_REF_S[f] - fam["ref_step_s"]) < 5e-5
    assert xmf_reduce.FAMILIES["olmoe"]["groups"] == (1, 2, 4) and xmf_reduce.FAMILIES["mixtral"]["groups"] == (1, 4)


def test_the_speed_arithmetic_is_the_registered_table():
    pytest.importorskip("numpy")
    import xmf_census as C
    pos = C.load_positions()
    # RPF's tokens table and XMB's fixture, reproduced from the committed positions
    assert C.plan_summary(pos["olmoe"]) == {"min": 322, "max": 1686, "mean": 852.6, "widest": 828}
    assert C.plan_summary(pos["mixtral"]) == {"min": 394, "max": 1854, "mean": 931.2, "widest": 926}
    assert C.plan_summary(pos["qwen3"]) == {"min": 326, "max": 1668, "mean": 798.3, "widest": 800}
    a = C.arithmetic(pos)
    assert [round(a["qwen3_check"][k]["4"], 3) for k in C.KINDS] == [0.408, 0.515]      # XMB's R_4
    for line in C.table(a):
        assert line in PREREG, line
    for f in FAMS:
        lo, hi = a[f]["g"]["4"]["delta_s"]
        fam = xmf_reduce.FAMILIES[f]
        assert fam["bar_s"] == math.floor(lo * 1000) / 1000 == fam["band_s"][0]
        assert fam["band_s"][1] == math.ceil(hi * 1000) / 1000


def test_the_power_table_and_k():
    import xmf_power as W
    rows = re.findall(r"^\| (0\.0\d+) \| (\d+) \| (.+) \|$", PREREG, re.M)
    assert len(rows) == 12
    for sigma, k, cells in rows:
        assert W.tables(ks=(int(k),), sigmas=(float(sigma),)) == [f"| {sigma} | {k} | {cells} |"], (sigma, k)
    assert W.choose_k() == xmf_reduce.K == 20
    assert W.power(20, 0.022, 0.02)['SHIFT'] == 0.80175 and f"{W.power(16, 0.022, 0.02)['SHIFT']:.4f}" == "0.6963"


# The runner is XMB's with these substitutions, each applied once and in this order.
RUN_SUBS = [
    ("# bench/xmb/xmb_run.sh -- lane XMB, BOX side (bench/xmb/XMB-PREREG.md; #2245). Started by bench/tc1/tc1_drive.sh as its\n"
     "# TC1_RUNNER (TC1_EXTRA_STAGE carries this file, xmb_box.py, xmb_reduce.py, bench/p140/p140_box.py and the data slice\n"
     "# data.json), so it speaks tc1_drive's contract: the nonce handshake (TC1_RUN_NONCE within 30 s), summary.txt one line per\n",
     "# bench/xmf/xmf_run.sh -- lane XMF, BOX side (bench/xmf/XMF-PREREG.md; #2277). XMB's runner (bench/xmb/xmb_run.sh) by\n"
     "# named substitution: the lane, the family table (from the run id), the guard fit, the staged files, the box script and its\n"
     "# reducer, the family's tripwire line, the premise's fourth file, the box's alarm and stop time from the deadline.\n"
     "# Started by bench/tc1/tc1_drive.sh as its TC1_RUNNER (TC1_EXTRA_STAGE carries this file, xmf_box.py, xmf_reduce.py,\n"
     "# bench/xmb/xmb_box.py, bench/p140/p140_box.py and the data slice data.json), so it speaks tc1_drive's contract: the\n"
     "# nonce handshake (TC1_RUN_NONCE within 30 s), summary.txt one line per\n"),
    ("# One process (xmb_box.py): one load of Qwen3-30B-A3B, the warm-up, the arms G1a G2a G4a G4b G2b G1b; then the reducer.\n",
     "# One process (xmf_box.py): one load of the family's model, XMB's warm-up, the interleaved speed run, the held-out rounds;\n"
     "# then the reducer.\n"),
    ("# data slice 19, a dud box or the fetch 10, self-tests 21, premise 25, reducer 22.",
     "# data slice 19, a dud box or the fetch 10, self-tests 21, premise 25, reducer 22, the guard fit 41, the deadline 40,\n"
     "# no hf token for Mixtral 27."),
    ('xmb: $*"', 'xmf: $*"'),
    ("SRC=/root/xmb-e4bsrc ", "SRC=/root/xmf-e4bsrc "),
    ('# ---- the registered pins (XMB-PREREG.md "The arms and the run")',
     '# ---- the registered pins (XMF-PREREG.md "The run"; XMB\'s stack)'),
    ("QWEN=Qwen/Qwen3-30B-A3B; QWEN_REV=ad44e777bcd18fa416d9da3bd8f70d33ebb85d39\n",
     "# The family comes from the run id; its model, revision, floors and time allowances from this table (xmf_reduce.py's\n"
     "# FAMILIES carries the same models and revisions; tests/test_xmf_kit.py checks that they agree and that the guard fits).\n"
     "RUN_ID=${TC1_RUN_ID:-}; DEADLINE=${TC1_DEADLINE_EPOCH:-}\n"
     "case \"$DEADLINE\" in ''|*[!0-9]*) echo \"DEADLINE REFUSED: TC1_DEADLINE_EPOCH='$DEADLINE'\" | tee -a summary.txt; finish 9;; esac\n"
     "case \"$RUN_ID\" in\n"
     "  xmf-olmoe-5090-[1-3]|xmf-olmoe-5090-r[1-8])\n"
     "    FAMILY=olmoe; MODEL=allenai/OLMoE-1B-7B-0924-Instruct; MODEL_REV=7f1c97f440f06ce36705e4f2b843edb5925f4498\n"
     "    MIN_DISK_GB=60; MIN_RAM_GB=64; INSTALL_TO_GATE_S=1500; NEED_RUN=4500; NEED_MIN=3200; FETCH_ALARM=3600;;\n"
     "  xmf-mixtral-5090-[1-3]|xmf-mixtral-5090-r[1-8])\n"
     "    FAMILY=mixtral; MODEL=mistralai/Mixtral-8x7B-Instruct-v0.1; MODEL_REV=eba92302a2861cdc0098cc54bc9f17cb2c47eb61\n"
     "    MIN_DISK_GB=150; MIN_RAM_GB=98; INSTALL_TO_GATE_S=3600; NEED_RUN=6600; NEED_MIN=5400; FETCH_ALARM=5400;;\n"
     "  *) echo \"RUN ID REFUSED: $RUN_ID is not a registered XMF run id\" | tee -a summary.txt; finish 9;;\n"
     "esac\n"
     "export XMF_FAMILY=$FAMILY\n"
     "unset CUBLAS_WORKSPACE_CONFIG                                         # XMB's environment: unset (the box records it)\n"),
    ("PREMISE_PASSED=72                                                     # test_layer_major_xmb 44 + test_layer_major 15 + "
     "test_offload_hold 13\n",
     "PREMISE_PASSED=82                                                     # test_layer_major_xmb 44 + test_layer_major 15 + "
     "test_offload_hold 13 + test_rpf_families 10\n"),
    ("MIN_DISK_GB=120; MIN_RAM_GB=64\n", ""),
    ("model=$QWEN@$QWEN_REV min_disk_gb", "run=$RUN_ID family=$FAMILY model=$MODEL@$MODEL_REV min_disk_gb"),
    ("for f in xmb_box.py xmb_reduce.py p140_box.py data.json; do",
     "for f in xmf_box.py xmf_reduce.py xmb_box.py p140_box.py data.json; do"),
    ('echo "XMB_DATA staged', 'echo "XMF_DATA staged'),
    ('nvidia-smi --query-gpu=name,memory.total,driver_version,pcie.link.gen.max,pcie.link.width.max --format=csv,noheader '
     '| tee forensics.txt\n',
     "# Mixtral's repository is gated: without the staged token its fetch would fail after the paid install (rc 27, before it)\n"
     "[ \"$FAMILY\" != mixtral ] || [ -s /root/.cache/huggingface/token ] || { echo \"refused: no hf token staged for the gated "
     "$MODEL\" | tee -a summary.txt > REFUSAL; finish 27; }\n"
     'nvidia-smi --query-gpu=name,memory.total,driver_version,pcie.link.gen.max,pcie.link.width.max --format=csv,noheader '
     '| tee forensics.txt\n'),
    ("# ---- install: the launch commit's e4b and the pinned kernel, torch held at the image's\n",
     "# ---- the guard fit (bench/common/README.md, \"Guard fit\"), before the first install: the install, the self-tests, the\n"
     "# premise and the fetch (INSTALL_TO_GATE_S), the run (NEED_RUN) and the 600 s reserve, with 25 % headroom.\n"
     "RESERVE=600\n"
     "FIT_HEADROOM_PCT=125   # the guard keeps 25 % headroom over the fit (cross-lane rule)\n"
     "FIT=$((INSTALL_TO_GATE_S + NEED_RUN + RESERVE)); FIT_NEED=$((FIT * FIT_HEADROOM_PCT / 100)); "
     "LEFT=$((DEADLINE - $(date +%s)))\n"
     "# rc 41: a refusal before the install, not a strike; two consecutive headroom refusals count as one strike\n"
     "[ \"$LEFT\" -ge \"$FIT_NEED\" ] || { echo \"REFUSED: needs ${FIT_NEED}s (fit ${FIT}s x ${FIT_HEADROOM_PCT}%), ${LEFT}s "
     "left\" | tee -a summary.txt > REFUSAL; finish 41; }\n"
     "echo \"GUARD_FIT fit=${FIT}s need=${FIT_NEED}s left=${LEFT}s\" | tee -a summary.txt\n"
     "can_run(){ local need=$1 now; now=$(date +%s); [ $((now + need + RESERVE)) -le \"$DEADLINE\" ] || { echo \"SKIPPED $2: "
     "needs ${need}s, $((DEADLINE - now))s left\" | tee -a summary.txt; return 1; }; }\n"
     "# ---- install: the launch commit's e4b and the pinned kernel, torch held at the image's\n"),
    ('assert hasattr(lm, "_XMB_VERIFIED") and set(lm.XMB_STATS) == {"guard", "dispatches", "micro_batches"}\n',
     'assert hasattr(lm, "_XMB_VERIFIED") and set(lm.XMB_STATS) == {"guard", "dispatches", "micro_batches"}\n'
     'FAM = {"olmoe": "OlmoeForCausalLM", "mixtral": "MixtralForCausalLM"}[os.environ["XMF_FAMILY"]]\n'
     "assert FAM in lm.XMB_SUPPORTED and FAM in lm.SUPPORTED, (FAM, lm.XMB_SUPPORTED, lm.SUPPORTED)\n"),
    ('print("xmb tripwire OK", md.version', 'print("xmf tripwire OK", FAM, md.version'),
    ("python xmb_reduce.py --self-test", "python xmf_reduce.py --self-test"),
    ("python xmb_box.py --self-test", "python xmf_box.py --self-test"),
    ("tests/test_layer_major_xmb.py tests/test_layer_major.py tests/test_offload_hold.py \\\n",
     "tests/test_layer_major_xmb.py tests/test_layer_major.py tests/test_offload_hold.py \\\n"
     "  tests/test_rpf_families.py "),
    ('say "fetch $QWEN @$QWEN_REV"', 'say "fetch $MODEL @$MODEL_REV"'),
    ("snap=$(perl -e 'alarm 3600; exec @ARGV' python -c \"", 'snap=$(perl -e "alarm $FETCH_ALARM; exec @ARGV" python -c "'),
    ("print(snapshot_download('$QWEN', revision='$QWEN_REV',", "print(snapshot_download('$MODEL', revision='$MODEL_REV',"),
    ('echo "FETCH $QWEN@$QWEN_REV', 'echo "FETCH $MODEL@$MODEL_REV'),
    ("# ---- one process: the load, the warm-up, the six arms\n"
     "say \"the warm-up and the arms, one process\"\n"
     "perl -e 'alarm 6000; exec @ARGV' python xmb_box.py --model \"$snap\" --revision \"$QWEN_REV\" --data data.json "
     "--outdir \"$W\" > logs/box.log 2>&1\n",
     "# ---- one process: the load, the warm-up, the speed run, the held-out rounds. The box needs at least NEED_MIN (the speed\n"
     "# run and 12 rounds at the registered pace); its alarm keeps the reserve, and no round starts that would end after STOP_AT.\n"
     "can_run $NEED_MIN \"the box\" || finish 40\n"
     "AL=$((DEADLINE - $(date +%s) - RESERVE)); STOP_AT=$((DEADLINE - RESERVE - 300))\n"
     "say \"the warm-up, the speed run and the held-out rounds, one process (alarm ${AL}s, stop at $STOP_AT)\"\n"
     "perl -e \"alarm $AL; exec @ARGV\" python xmf_box.py --family \"$FAMILY\" --model \"$snap\" --revision \"$MODEL_REV\" "
     "--data data.json --outdir \"$W\" --stop-at \"$STOP_AT\" > logs/box.log 2>&1\n"),
    ('grep -a "^XMB_LOAD"', 'grep -a "^XMF_LOAD"'),
    ('grep -a "^XMB_WARMUP\\|^XMB_STOP"', 'grep -a "^XMB_WARMUP\\|^XMF_STOP\\|^XMF_SPEED_STOP\\|^XMF_HELDOUT_STOP"'),
    ('grep -a "^XMB_ARM"', 'grep -a "^XMF_ARM"'),
    ('python xmb_reduce.py --dir "$W"', 'python xmf_reduce.py --family "$FAMILY" --dir "$W"'),
]


def test_the_runner_is_xmbs_by_named_substitution():
    src = _read("bench", "xmb", "xmb_run.sh")
    for old, new in RUN_SUBS:
        assert src.count(old) == 1, old
        src = src.replace(old, new)
    assert src == _read("bench", "xmf", "xmf_run.sh")
    assert "PREMISE_PASSED=82 " in src and "python xmf_box.py --family" in src


def _runner_table():
    run = _read("bench", "xmf", "xmf_run.sh")
    out = {}
    for f in FAMS:
        block = run[run.index(f"FAMILY={f};"):]
        block = block[:block.index(";;")]
        out[f] = {k: int(v) for k, v in re.findall(r"(MIN_DISK_GB|MIN_RAM_GB|INSTALL_TO_GATE_S|NEED_RUN|NEED_MIN|FETCH_ALARM)=(\d+)",
                                                   block)}
    return out


def test_the_guard_fits_each_box_with_boot_slack():
    """Cross-lane rules 5 and Guard fit: (540 s + INSTALL_TO_GATE_S + NEED_RUN + 600 s) x 1.25 <= the box's guard."""
    tab = _runner_table()
    for f in FAMS:
        m = json.loads(_read("bench", "xmf", f"xmf_manifest_template_{f}.json"))
        t = tab[f]
        fit = t["INSTALL_TO_GATE_S"] + t["NEED_RUN"] + 600
        assert (540 + fit) * 1.25 <= m["wallclock_h"] * 3600, f
        assert t["NEED_MIN"] < t["NEED_RUN"] and f"{t['FETCH_ALARM']:,} s" in PREREG
        assert f"| {fit:,} s | {int((540 + fit) * 1.25):,} s |" in PREREG, f


def test_manifest_templates():
    tab = _runner_table()
    run = _read("bench", "xmf", "xmf_run.sh")
    total = 0.0
    for f in FAMS:
        m = json.loads(_read("bench", "xmf", f"xmf_manifest_template_{f}.json"))
        assert m["preregistration"] == "experts4bit-qlora bench/xmf/XMF-PREREG.md, at the launch commit"
        assert m["work_id"] == "experts4bit-qlora#2277" and m["gpu"] == "RTX 5090" and m["run_id"] == "__XMF_RUN_ID__"
        assert "heads" not in m and m["lane_record"]["family"] == f
        assert re.fullmatch(r"[0-9a-f]{40}", m["lane_record"]["launcher_head"])
        assert m["usd_per_hour"] <= 1.0 and m["est_usd"] <= m["usd_per_hour"] * m["wallclock_h"]
        worst = m["usd_per_hour"] * m["wallclock_h"] + m["download_gb"] * m["max_download_usd_per_gb"]
        assert abs(worst - m["lane_record"]["worst_usd"]) < 1e-9 and worst <= 6.0
        assert f"**{worst:.2f} USD**" in PREREG
        total += worst
        assert m["lane_record"]["min_disk_gb"] == tab[f]["MIN_DISK_GB"] and m["ram"] > tab[f]["MIN_RAM_GB"]
        assert m["storage"] > tab[f]["MIN_DISK_GB"] and m["lane_record"]["started_box_cap"] == 2
        assert [x["machine_id"] for x in m["exclude_vast_machines"]] == ["56838", "34917"]
        for g in m["guards"]:
            assert g["repo"] == "e4b" and holds(g["pattern"], _read(g["path"])), g
        staged = re.search(r'TC1_EXTRA_STAGE=\\?"([^"\\]+)', m["command"]).group(1).split()
        for p in staged:
            if not p.startswith("$HOME"):
                assert os.path.exists(os.path.join(ROOT, p)), p
        names = {os.path.basename(p) for p in staged}
        for p in re.search(r"^for f in (.+?); do", run, re.M).group(1).split():
            assert p in names, p
        assert "TC1_RUNNER=xmf_run.sh" in m["command"] and "GNF4_SHA=" + xmf_reduce.PINS["gnf4_commit"] in m["command"]
        for rid in m["lane_record"]["run_ids"]:
            assert re.match(rf"xmf-{f}-5090-[1-3]$", rid)
    assert total <= 10.0 and "8.85 USD" in PREREG
    assert "**56838**" in PREREG and "**34917**" in PREREG


# ------------------------------------------------------------------------------------------------- the rehearsal --

def _tiny(family, d):
    """A tiny family checkpoint in its released on-disk layout (tests/test_rpf_families.py's writer) with a character
    tokenizer, long enough for the alpaca rows."""
    torch = pytest.importorskip("torch")
    tr = pytest.importorskip("transformers")
    tokenizers = pytest.importorskip("tokenizers")
    from safetensors.torch import save_file
    from test_rpf_families import CLASSES, _on_disk

    chars = [chr(c) for c in range(32, 127)] + ["\n"]
    vocab = {"<unk>": 0, "</s>": 1, **{c: i + 2 for i, c in enumerate(chars)}}
    tk = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="<unk>"))
    tk.pre_tokenizer = tokenizers.pre_tokenizers.Split(pattern="", behavior="isolated")
    tr.PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="</s>", unk_token="<unk>").save_pretrained(d)
    common = dict(hidden_size=128, intermediate_size=128, num_hidden_layers=3, num_attention_heads=4,
                  vocab_size=len(vocab), max_position_embeddings=4096)
    if family == "olmoe":
        cfg = tr.OlmoeConfig(**common, num_key_value_heads=4, num_experts=8, num_experts_per_tok=4, pad_token_id=0,
                             eos_token_id=1, bos_token_id=None)
    else:
        cfg = tr.MixtralConfig(**common, num_key_value_heads=2, num_local_experts=8, num_experts_per_tok=2,
                               router_jitter_noise=0.0)
    torch.manual_seed(0)
    model = getattr(tr, CLASSES[family])(cfg)
    new = {}
    for key, v in model.state_dict().items():
        new.update(_on_disk(family, key, v))
    save_file({k: v.to(torch.bfloat16).contiguous().clone() for k, v in new.items()}, os.path.join(d, "model.safetensors"))
    with open(os.path.join(d, "model.safetensors.index.json"), "w") as f:
        json.dump({"weight_map": {k: "model.safetensors" for k in new}}, f)
    model.config.save_pretrained(d)


@pytest.mark.parametrize("family", FAMS)
def test_cpu_rehearsal_of_the_box_and_the_reducer(tmp_path, family):
    """The real box script on CPU (``--smoke``: fp32, nothing pinned, no fused path; one held-out round), then the real
    reducer. The warm-up, six steps of the interleaved speed run and one round of six-step arms run; the change's counters show the grouping per
    presentation and per arm; the reducer VOIDs the rehearsal and names why."""
    pytest.importorskip("bitsandbytes")
    model_dir = tmp_path / "tiny"
    model_dir.mkdir()
    _tiny(family, str(model_dir))
    rows = [{"instruction": f"say {i % 7} things", "input": "", "output": f"ok {i}"} for i in range(400)]
    (tmp_path / "data.json").write_text(json.dumps(rows))
    out = tmp_path / "out"
    out.mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith(("E4B_", "GNF4_", "NF4_QLORA_"))}
    env.pop("CUBLAS_WORKSPACE_CONFIG", None)
    env["PYTHONPATH"] = ROOT + os.pathsep + env.get("PYTHONPATH", "")
    env["CUDA_VISIBLE_DEVICES"] = ""
    steps = 6                                   # a rehearsal: six steps a phase (the order's blocks of four, and more)
    r = subprocess.run([sys.executable, os.path.join(XMF, "xmf_box.py"), "--family", family, "--smoke", "--smoke-rounds",
                        "1", "--smoke-steps", str(steps), "--model", str(model_dir), "--data", str(tmp_path / "data.json"), "--outdir", str(out),
                        "--revision", "tiny"], capture_output=True, text=True, timeout=2400, env=env)
    assert r.returncode == 0, (r.stdout[-3000:], r.stderr[-3000:])
    layers = 3
    warm = json.loads((out / "warmup.json").read_text())
    assert warm["error"] is None and [c["moe_group"] for c in warm["calls"]] == [1, 2, 4]
    assert warm["recipe"] == xmf_reduce.recipe(family) and warm["model_class"] == xmf_reduce.FAMILIES[family]["cls"]
    assert warm["cublas_workspace_config"] is None
    speed = json.loads((out / "speed.json").read_text())
    assert speed["error"] is None and len(speed["steps"]) == steps
    assert speed["adapter_sha_at_start"] == warm["adapter_sha_snapshot"]
    for s, st in enumerate(speed["steps"]):
        assert [(p["arm"], p["draw"]) for p in st["presentations"]] == xmf_reduce.order(s)
        for p in st["presentations"]:
            want = xmf_reduce.expected_xmb(int(p["arm"][1]), layers)
            assert p["xmb"] == want, (s, p["arm"], p["xmb"])
    p0 = speed["steps"][0]["presentations"]
    assert all(p["grads_vs_ref"]["n_tensors"] > 0 for p in p0)
    assert len({json.dumps(p["losses_hex"]) for p in p0 if p["arm"] == "G1"}) == 1
    groups = xmf_reduce.FAMILIES[family]["groups"]
    for g in groups:
        a = json.loads((out / f"arm_G{g}-01.json").read_text())
        assert a["adapter_sha_at_start"] == a["adapter_sha_snapshot"] == warm["adapter_sha_snapshot"]
        assert len(a["steps"]) == steps and "oom" not in a and "error" not in a, (g, a.get("error"))
        assert a["heldout_hex"] == float(a["heldout"]).hex() and a["moe_group"] == g and a["t_start"] > 0
        assert all(s["xmb"] == xmf_reduce.expected_xmb(g, layers) for s in a["steps"])
    assert not (out / "arm_G1-02.json").exists()
    stop = json.loads((out / "heldout_stop.json").read_text())
    assert stop["rounds_done"] == 1 and stop["stopped"] is False
    v = subprocess.run([sys.executable, os.path.join(XMF, "xmf_reduce.py"), "--family", family, "--dir", str(out), "--out",
                        str(out / "verdict.json")], capture_output=True, text=True, timeout=300)
    assert v.returncode == 0, v.stderr
    verdict = json.loads((out / "verdict.json").read_text())
    assert verdict["verdict"] == "VOID" and verdict["lane"] == "VOID"
    rs = verdict["reasons"]
    assert any(f"patched 0, not {xmf_reduce.FAMILIES[family]['n']}" in x for x in rs) and any("off-pin" in x for x in rs)
    assert verdict["speed"] is None                 # the whole run is VOID before any reading
