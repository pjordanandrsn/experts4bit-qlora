"""Lane XFF's kit (bench/xff/, XFF-PREREG.md, #2275): the reducer's and the box's self-tests; the family table against
lane RFM's table and the registration; the staged family files; the manifest templates against the registration and the
runner; and a CPU rehearsal of the real box script (both routers) and the real reducer, each as a real process, on tiny
OLMoE and Mixtral checkpoints in their released on-disk layouts with an offline character tokenizer (never a reading: the
reducer must VOID it, and say why). tests/test_xfr_kit.py's rehearsal, by named substitution (the family, its checkpoint
writer from tests/test_rpf_families.py, ``xff_box.py`` with ``--family``).
"""
import json
import os
import re
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
XFF = os.path.join(ROOT, "bench", "xff")
for _p in (XFF, os.path.join(ROOT, "bench", "rfm")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import rfm_family  # noqa: E402
import xff_family  # noqa: E402
import xff_reduce  # noqa: E402
from manifest_guard import holds  # noqa: E402

FAMILIES = ("olmoe", "mixtral")


def _read(*p):
    with open(os.path.join(ROOT, *p)) as f:
        return f.read()


def test_reducer_self_test():
    assert xff_reduce.self_test() == 0


def test_box_self_test():
    r = subprocess.run([sys.executable, os.path.join(XFF, "xff_box.py"), "--self-test"], capture_output=True, text=True,
                       timeout=300)
    assert r.returncode == 0 and "self-test OK" in r.stdout, (r.stdout, r.stderr)


def test_the_family_table_is_rfms_and_the_registrations():
    prereg = _read("bench", "xff", "XFF-PREREG.md")
    assert sorted(xff_family.FAMILIES) == sorted(FAMILIES)
    for fam, row in xff_family.FAMILIES.items():
        rfm = rfm_family.FAMILIES[fam]
        for key in ("model", "revision", "layers", "experts", "top_k", "hidden", "router", "router_lines"):
            assert row[key] == rfm[key], (fam, key)
        assert f"`{row['model']}` @ `{row['revision']}`" in prereg and f"`{row['cls']}`" in prereg
        assert [2 * w for w in row["widths"]] == xff_family.positions(fam)
        assert all(max(pair) == w for pair, w in zip(row["lengths"], row["widths"]))
        assert sum(map(sum, row["lengths"])) == row["real_tokens"]
        pos = xff_family.positions(fam)
        lens = ", ".join(f"({a}, {b})" for a, b in row["lengths"])
        line = (f"| `{fam}` | {', '.join(str(p) for p in pos)} ({sum(pos):,}) | {lens} | **{row['real_tokens']}** | "
                f"{row['layers']} x {row['real_tokens']} = **{xff_family.decisions(fam):,}** | "
                f"{pos[0] + pos[1]}, {pos[2] + pos[3]} | {sum(pos):,} |")
        assert line in prereg, line
    assert xff_family.FAMILIES["olmoe"]["weights_dtype"] == "torch.bfloat16"
    assert xff_family.FAMILIES["mixtral"]["weights_dtype"] == "torch.float32"
    assert "the fetch 1,800 s on OLMoE and 3,000 s\n  on Mixtral, each process 1,200 s on OLMoE and 1,800 s on Mixtral" in prereg
    a1 = _read("bench", "xff", "XFF-PREREG-AMENDMENT-1.md")                 # Amendment 1: Mixtral's fetch alarm, the token
    assert "**The Mixtral fetch\nalarm is 3,600 s**" in a1 and "OLMoE's stays 1,800 s" in a1
    assert [(r["fetch_alarm_s"], r["process_alarm_s"], r["gated"]) for r in xff_family.FAMILIES.values()] == [
        (1800, 1200, 0), (3600, 1800, 1)]
    assert 'if [ "$GATED" = 1 ] && [ ! -s /root/.cache/huggingface/token ]; then' in _read("bench", "xff", "xff_run.sh")
    assert (xff_reduce.P4_FACTOR, xff_reduce.P4_FLOOR, xff_reduce.EXACT_BF16_BAR) == (0.8, 1e-4, 0.01)
    assert xff_reduce.FRL.P1_FLOOR == 200 and float(xff_reduce.FRL.P1_BAR) == 0.5          # XFR's rule, imported unchanged
    for text in ("`gap_f,4 <= 0.8 x gap_b,4`", "`gap_b,4 < 1e-4`", "`A_b,4 < 200`", "below 0.5", "fewer than 1%",
                 "(OLMoE: 64, 32, 128; Mixtral: 128, 64, 256)", "72 passed, none skipped"):
        assert text in prereg, text
    run = _read("bench", "xff", "xff_run.sh")
    assert f"GNF4_PIN={xff_reduce.PINS['gnf4_commit']}" in run and "PREMISE_PASSED=72" in run
    assert "DATA_SHA=68e3d31c194ebd8fee4330808a46642f443aecf4e16b78e5eb39fd21b16079c5" in run
    assert "alarm 1200; exec @ARGV' python -m pip install" in run and "the install 1,200 s" in prereg


def test_the_staged_family_files(tmp_path):
    for fam in FAMILIES:
        path = os.path.join(XFF, f"family-{fam}", "xff_family.env")
        assert xff_family.parse(xff_family.read(path)) == fam
        r = subprocess.run([sys.executable, os.path.join(XFF, "xff_family.py"), path], capture_output=True, text=True)
        assert r.returncode == 0 and r.stdout.split("\n")[0] == fam and len(r.stdout.strip().split("\n")) == 9
    for bad in ("XFF_FAMILY=qwen36\n", "XFF_FAMILY=olmoe\nXFF_FAMILY=mixtral\n", "XFF_FAMILY=olmoe\r\n", "RFM_FAMILY=olmoe\n"):
        (tmp_path / "xff_family.env").write_bytes(bad.encode())
        with pytest.raises(ValueError):
            xff_family.staged(tmp_path)
        r = subprocess.run([sys.executable, os.path.join(XFF, "xff_family.py"), str(tmp_path / "xff_family.env")],
                           capture_output=True, text=True)
        assert r.returncode == 2 and r.stdout == ""


@pytest.mark.parametrize("fam", FAMILIES)
def test_manifest(fam):
    m = json.loads(_read("bench", "xff", f"family-{fam}", "xff_manifest.json"))
    run = _read("bench", "xff", "xff_run.sh")
    prereg = _read("bench", "xff", "XFF-PREREG.md")
    row = xff_family.FAMILIES[fam]
    assert m["preregistration"].startswith("experts4bit-qlora bench/xff/XFF-PREREG.md with Amendment 1")
    assert m["work_id"] == "experts4bit-qlora#2275" and m["gpu"] == "RTX 5090" and m["run_id"] == "__XFF_RUN_ID__"
    assert "heads" not in m and "heads" in m["lane_record"]["filled_at_launch"]
    assert re.fullmatch(r"[0-9a-f]{40}", m["lane_record"]["launcher_head"])
    assert m["lane_record"]["family"] == fam and m["lane_record"]["run_ids"] == [f"xff-{fam}-5090-{i}" for i in (1, 2, 3)]
    assert m["est_usd"] <= m["usd_per_hour"] * m["wallclock_h"] and m["usd_per_hour"] <= 1.0 and m["wallclock_h"] == 2.0
    worst = m["usd_per_hour"] * m["wallclock_h"] + m["download_gb"] * m["max_download_usd_per_gb"]
    assert abs(worst - m["lane_record"]["worst_usd"]) < 1e-9 and worst <= 4.0
    assert f"**2.0 x 1.00 + {m['download_gb']} x 0.02 = {worst:.2f} USD**" in prereg
    assert m["lane_record"]["min_disk_gb"] == row["min_disk_gb"] and m["ram"] >= row["min_ram_gb"]
    assert f"| `{fam}` | {row['min_disk_gb']} GB / {m['storage']} GB | {row['min_ram_gb']} GiB ({m['ram']} GB) |" in prereg
    assert [x["machine_id"] for x in m["exclude_vast_machines"]] == ["56838", "34917"]
    for g in m["guards"]:
        assert g["repo"] == "e4b" and holds(g["pattern"], _read(g["path"])), g
    staged = re.search(r'TC1_EXTRA_STAGE=\\?"([^"\\]+)', m["command"]).group(1).split()
    for f in staged:
        if not f.startswith("$HOME"):
            assert os.path.exists(os.path.join(ROOT, f)), f
    assert f"bench/xff/family-{fam}/xff_family.env" in staged
    names = {os.path.basename(f) for f in staged}
    assert len(names) == len(staged)
    for line in re.findall(r"^for f in (.*?); do", run, re.M):
        for f in line.split():
            assert f in names, f                                             # everything the runner requires is staged
    assert "TC1_RUNNER=xff_run.sh" in m["command"] and "GNF4_SHA=" + xff_reduce.PINS["gnf4_commit"] in m["command"]
    assert ("no Hugging Face token" in m["failure_criteria"]) == bool(row["gated"])
    assert "XFF-PREREG-AMENDMENT-1.md" in m["preregistration"]


@pytest.mark.parametrize("fam", FAMILIES)
def test_the_box_refuses_another_staged_family(tmp_path, fam):
    """Staged as on the box (every file in one directory), a process asked for one family beside an xff_family.env naming
    the other refuses (rc 3) before it loads anything."""
    pytest.importorskip("torch")
    for p in ("bench/xff/xff_box.py", "bench/xff/xff_family.py", "bench/xfr/xfr_box.py", "bench/p140/p140_box.py",
              "bench/frl/frl_router.py"):
        (tmp_path / os.path.basename(p)).write_text(_read(*p.split("/")))
    other = "mixtral" if fam == "olmoe" else "olmoe"
    (tmp_path / "xff_family.env").write_text(f"XFF_FAMILY={other}\n")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("E4B_", "GNF4_", "NF4_QLORA_", "FRL_"))}
    env["PYTHONPATH"] = os.pathsep.join([ROOT, env.get("PYTHONPATH", "")])
    r = subprocess.run([sys.executable, str(tmp_path / "xff_box.py"), "--family", fam, "--router", "bf16", "--model",
                        str(tmp_path / "no-model"), "--data", str(tmp_path / "no-data.json"), "--outdir", str(tmp_path),
                        "--revision", "0" * 40], capture_output=True, text=True, timeout=300, env=env)
    assert r.returncode == 3 and "XFF_REFUSED the staged xff_family.env names " + other in r.stdout, (r.stdout, r.stderr)
    (tmp_path / "xff_family.env").write_text(f"XFF_FAMILY={fam}\n")         # the right family, a model dir not the revision
    r = subprocess.run([sys.executable, str(tmp_path / "xff_box.py"), "--family", fam, "--router", "bf16", "--model",
                        str(tmp_path / "no-model"), "--data", str(tmp_path / "no-data.json"), "--outdir", str(tmp_path),
                        "--revision", "0" * 40], capture_output=True, text=True, timeout=300, env=env)
    assert r.returncode == 3 and "is not the snapshot of revision" in r.stdout, (r.stdout, r.stderr)


# ------------------------------------------------------------------------------------------------- the rehearsal --

TINY_LAYERS, TINY_E = 3, 8
TINY_K = {"olmoe": 4, "mixtral": 2}


def _on_disk(family, key, v):
    """tests/test_rpf_families.py's writer: OLMoE's per-expert ``mlp.experts.{e}.{gate,up,down}_proj``; Mixtral's
    ``block_sparse_moe.experts.{e}.{w1,w3,w2}`` and its router at ``block_sparse_moe.gate``."""
    if key.endswith("mlp.experts.gate_up_proj"):
        base = key[: -len("mlp.experts.gate_up_proj")]
        names = (("block_sparse_moe.experts.{e}.w1.weight", "block_sparse_moe.experts.{e}.w3.weight") if family == "mixtral"
                 else ("mlp.experts.{e}.gate_proj.weight", "mlp.experts.{e}.up_proj.weight"))
        out = {}
        for e in range(v.shape[0]):
            g, u = v[e].chunk(2, dim=0)
            out[base + names[0].format(e=e)], out[base + names[1].format(e=e)] = g, u
        return out
    if key.endswith("mlp.experts.down_proj"):
        base = key[: -len("mlp.experts.down_proj")]
        name = "block_sparse_moe.experts.{e}.w2.weight" if family == "mixtral" else "mlp.experts.{e}.down_proj.weight"
        return {base + name.format(e=e): v[e] for e in range(v.shape[0])}
    if family == "mixtral" and key.endswith("mlp.gate.weight"):
        return {key[: -len("mlp.gate.weight")] + "block_sparse_moe.gate.weight": v}
    return {key: v}


def _tiny_checkpoint(family, d):
    torch = pytest.importorskip("torch")
    tr = pytest.importorskip("transformers")
    tokenizers = pytest.importorskip("tokenizers")
    from safetensors.torch import save_file

    chars = [chr(c) for c in range(32, 127)] + ["\n"]
    vocab = {"<unk>": 0, "</s>": 1, **{c: i + 2 for i, c in enumerate(chars)}}
    tk = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="<unk>"))
    tk.pre_tokenizer = tokenizers.pre_tokenizers.Split(pattern="", behavior="isolated")
    tok = tr.PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="</s>", unk_token="<unk>")
    tok.save_pretrained(d)
    torch.manual_seed(0)
    if family == "olmoe":
        cfg = tr.OlmoeConfig(hidden_size=128, intermediate_size=128, num_hidden_layers=TINY_LAYERS, num_attention_heads=4,
                             num_key_value_heads=4, num_experts=TINY_E, num_experts_per_tok=TINY_K[family],
                             vocab_size=len(vocab), max_position_embeddings=4096, pad_token_id=0, eos_token_id=1,
                             bos_token_id=None)
        model = tr.OlmoeForCausalLM(cfg)
    else:
        cfg = tr.MixtralConfig(hidden_size=128, intermediate_size=128, num_hidden_layers=TINY_LAYERS, num_attention_heads=4,
                               num_key_value_heads=2, num_local_experts=TINY_E, num_experts_per_tok=TINY_K[family],
                               vocab_size=len(vocab), max_position_embeddings=4096, router_jitter_noise=0.0)
        model = tr.MixtralForCausalLM(cfg)
    new = {}
    for key, v in model.state_dict().items():
        new.update(_on_disk(family, key, v))
    save_file({k: v.to(torch.bfloat16).contiguous().clone() for k, v in new.items()}, os.path.join(d, "model.safetensors"))
    with open(os.path.join(d, "model.safetensors.index.json"), "w") as f:
        json.dump({"weight_map": {k: "model.safetensors" for k in new}}, f)
    model.config.save_pretrained(d)


@pytest.mark.parametrize("fam", FAMILIES)
def test_cpu_rehearsal_of_the_box_and_the_reducer(tmp_path, fam):
    """The real box script on CPU (``--smoke``: fp32, nothing pinned, no fused path) under each router, then the real
    reducer. Both processes run the warm-up, the four passes and the replay; the gate calls split into kept and recomputed
    as registered; the passes repeat where they must; the fp32 switch takes; the reducer VOIDs the rehearsal and names why.
    A process asked for the other family refuses before it measures."""
    pytest.importorskip("bitsandbytes")
    model_dir = tmp_path / "tiny"
    model_dir.mkdir()
    _tiny_checkpoint(fam, str(model_dir))
    rows = [{"instruction": f"say {i % 7} things" + " more" * (i % 5), "input": "", "output": f"ok {i}"} for i in range(400)]
    (tmp_path / "data.json").write_text(json.dumps(rows))
    out = tmp_path / "out"
    out.mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith(("E4B_", "GNF4_", "NF4_QLORA_", "FRL_"))}
    nok = tmp_path / "nokernels"                         # the box installs no kernels package (FRL's switch refuses one)
    nok.mkdir()
    (nok / "sitecustomize.py").write_text('import sys\nsys.modules["kernels"] = None\n')
    env["PYTHONPATH"] = os.pathsep.join([str(nok), ROOT, env.get("PYTHONPATH", "")])
    env["CUDA_VISIBLE_DEVICES"] = ""
    other = "mixtral" if fam == "olmoe" else "olmoe"

    def box(family, router):
        return subprocess.run([sys.executable, os.path.join(XFF, "xff_box.py"), "--smoke", "--family", family, "--router",
                               router, "--model", str(model_dir), "--data", str(tmp_path / "data.json"), "--outdir",
                               str(out), "--revision", "tiny"], capture_output=True, text=True, timeout=1800, env=env)

    r = box(other, "bf16")
    assert r.returncode == 3 and "XFF_REFUSED" in r.stdout and not (out / "xff_bf16.json").exists(), r.stdout[-2000:]
    layers = TINY_LAYERS
    for router in ("bf16", "fp32"):
        r = box(fam, router)
        assert r.returncode == 0, (router, r.stdout[-3000:], r.stderr[-3000:])
        rec = json.loads((out / f"xff_{router}.json").read_text())
        assert rec["router"] == router and rec["family"] == fam and rec["warmup"]["error"] is None
        assert "error" not in rec, rec.get("error")
        blk = rec["family_block"]
        assert (blk["cls"], blk["layers"], blk["experts"], blk["top_k"]) == (xff_family.FAMILIES[fam]["cls"], layers,
                                                                             TINY_E, TINY_K[fam])
        assert blk["router"] == xff_family.FAMILIES[fam]["router"]
        assert rec["top_k"] == TINY_K[fam]
        assert set(rec["receipt"]["copies"]) == {"xff_box.py", "xff_family.py", "xfr_box.py", "frl_router.py", "p140_box.py"}
        assert [c["moe_group"] for c in rec["warmup"]["calls"]] == [1, 2, 4]
        assert rec["warmup"]["calls"][0]["guard"] is None
        assert [c["guard"]["moe_group"] for c in rec["warmup"]["calls"][1:]] == [2, 4]
        n_rows = sum(rec["fixture"]["positions"])
        for name, g in xff_reduce.PASSES.items():
            p = rec["passes"][name]
            n = xff_reduce.calls_per_layer(g)
            assert p["counts"]["kept_calls"] == [n] * layers and p["counts"]["recompute_calls"] == [n] * layers, (name, p)
            assert p["counts"]["rows"] == [n_rows] * layers
            want = {1: 0, 2: 2 * layers * 2, 4: 2 * layers * 1}[g]
            assert p["xmb"] == {"dispatches": want, "micro_batches": 0 if g == 1 else 2 * layers * 4}, (name, p["xmb"])
            assert p["adapter_sha_at_start"] == rec["adapter_sha_snapshot"]
        ps = rec["passes"]
        assert ps["G1a"]["losses_hex"] == rec["warmup"]["calls"][0]["losses_hex"] == ps["G1b"]["losses_hex"]
        assert ps["G2"]["losses_hex"] == rec["warmup"]["calls"][1]["guard"]["grouped_hex"]
        assert ps["G4"]["losses_hex"] == rec["warmup"]["calls"][2]["guard"]["grouped_hex"]
        assert all(not d[k] for d in ps["G1b"]["diff_vs_G1a"] for k in d)
        for name in ("G2", "G4", "G1b"):
            assert ps[name]["diff_vs_G1a"][0]["input"] == []                 # layer 0 reads the same input in every pass
        # each G1a boundary row holds the k-th and (k+1)-th logits: 2 float32 per row
        assert all(len(bytes.fromhex(h)) == 8 * n_rows for h in ps["G1a"]["boundary_hex"])
        rp = rec["replay"]
        assert all(not d[k] for d in rp["R1"]["diff_vs_G1a"] for k in d)
        assert rp["R2"]["hashes"][0] == ps["G2"]["hashes"][0] and rp["R4"]["hashes"][0] == ps["G4"]["hashes"][0]
        ev = rec["receipt"]["evidence"]
        assert len(ev) == layers and all(e["rebound"] == (router == "fp32") for e in ev)
        if router == "fp32":
            assert all(e["calls"] > 0 and e["weight_bits_equal"] for e in ev)
    v = subprocess.run([sys.executable, os.path.join(XFF, "xff_reduce.py"), "--family", fam, "--dir", str(out), "--out",
                        str(out / "verdict.json")], capture_output=True, text=True, timeout=300)
    assert v.returncode == 0, v.stderr
    verdict = json.loads((out / "verdict.json").read_text())
    assert verdict["verdicts"]["P2"] == "VOID" and verdict["verdicts"]["P5"] == "VOID"
    reasons = verdict["binding"]["fp32"]["void"]
    assert any("smoke" in x for x in reasons) and any("off-pin" in x for x in reasons), reasons
    assert any("family block" in x for x in reasons), reasons                 # 3 tiny layers are not the family's
    # a run directory whose staged family is the other one VOIDs every verdict
    (out / "xff_family.env").write_text(f"XFF_FAMILY={other}\n")
    v = subprocess.run([sys.executable, os.path.join(XFF, "xff_reduce.py"), "--family", fam, "--dir", str(out), "--out",
                        str(out / "verdict2.json")], capture_output=True, text=True, timeout=300)
    assert v.returncode == 0 and set(json.loads((out / "verdict2.json").read_text())["verdicts"].values()) == {"VOID"}
