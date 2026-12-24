# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane RPA's committed reading (bench/rpa/RESULTS-rpa.md): the box's verdict re-derives from its committed receipts with
the committed reducer, as the runner invokes it, byte for byte on any platform (the reducer takes medians, ratios and
counts, and no quantile); the licence rows and every quotation in RESULTS are the registration's text; and the kit, and
the box's staged copies of it and of the code it imports, are this tree's files at registration/rpa's 0fd9fd7c."""
import contextlib
import hashlib
import importlib.util
import io
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RPA = REPO / "bench" / "rpa"
RUN = "rpa-5090-1"
BOX = RPA / "receipts" / RUN
LAUNCH = "0fd9fd7c5bd786f0d4752a107adeddf641619b60"
PACKAGE_TREE = "c21188d671c957f6619012384234d92f5826b0fb"  # the launch commit's: main's since the 0.59.0 release
VERDICT_SHA256 = "2d2851d1b059c7c65af84f476868149e150090ab7d0d303b495095122dc83fd7"
# files in SHA256SUMS, store-only, committed besides README.md, SHA256SUMS and STORE-ONLY.sha256
COUNTS = (35, 19, 16)
# registration/rpa at 0fd9fd7c: the registration (alone at 476d75ae), Amendment 1 (alone at 9e8a8eee) and the kit
KIT_SHA256 = {
    "bench/rpa/RPA-PREREG.md": "d0f3011dee2530dfcfec142678868af0fa83e5d17e2b1e6e7d77f2494f71bf2c",
    "bench/rpa/RPA-PREREG-AMENDMENT-1.md": "7e0ec9cd169c35b34fff07e6024b1c69ecb93a62c7a4010ea70bb9c62f6ad6b6",
    "bench/rpa/rpa_box.py": "3339c2201cc988b18f4f724167e8347173203c305b7e65d987a845f293388acf",
    "bench/rpa/rpa_cpu_standin.py": "eb0a08407a6cf79c46f2f72f25a7e9d5f8525ccb1a0d4b8826aa7e5bc581dcf6",
    "bench/rpa/rpa_manifest_template.json": "9e077e3eeba96fce71e8355bc1324221ea7311f43fcc07c8bb596a853fb50851",
    "bench/rpa/rpa_reduce.py": "9dc6d947544d4fc76c5c1a589c0670b2bf9e748aa2ff3f42bf409661862c092b",
    "bench/rpa/rpa_run.sh": "0fb3d66a26a172f1d4a91e733a328443094e30b785696823681a90bae9b20d19",
    "tests/test_rpa_kit.py": "db5a11e1a8492d30c21ef070231af94b385e4f803aa4d841781c70e4da41c662",
    # "changelog.d/rpa-registered-2271.md" was folded into CHANGELOG.md by release 0.60.0 (no longer a file).
}
# staged copies of committed code, by the tree path whose bytes they hold
STAGED_CODE = {
    "n9_datasets.py": "bench/flagship-matrix/drivers/n9_datasets.py",
    "p140_box.py": "bench/p140/p140_box.py",
    "rpa_box.py": "bench/rpa/rpa_box.py",
    "rpa_reduce.py": "bench/rpa/rpa_reduce.py",
    "rpa_run.sh": "bench/rpa/rpa_run.sh",
    "tc1_arm.py": "bench/tc1/tc1_arm.py",
    "tc1_reduce.py": "bench/tc1/tc1_reduce.py",
    "tc1_run.sh": "bench/tc1/tc1_run.sh",
    "tp4_alpaca.py": "bench/tp4/tp4_alpaca.py",
}
# bench/tc1's reducer and box script are shared, and TC1 amendment 84 changed both after this lane had been read. Its boxes' copies are held to
# the bytes they were launched with (4d58d3ee's, bench/common/README.md rule 6), never to the tree's later ones.
AT_LAUNCH = {"tc1_reduce.py": "81d4f25c117016a8f205f52718bc34fd249559b95c7724bd6ebc216d517259ea",
             "tc1_run.sh": "7f00c93dbc74953fa7ae105945705947efaa77ba782943d9f4f3c486f4de86ba"}
RECORDS = ("warmup.json", "census.json", "speed.json", "micro.json", "probe.json")
PROBE_TAGS = ("P_off_1", "P_read_only_1", "P_build_only_1", "P_on_1", "P_off_2", "P_read_only_2", "P_build_only_2",
              "P_on_2")
# the rows of the registration's licence table this reading meets, verbatim
LICENCE_ROWS = (
    "| reading VALID | the speed rules (self-pairs, gate, resolution) and P2, P3, P4 may be read | anything by itself |",
    "| P1 HELD | each variant, and reuse itself, leaves P140's losses and adapter gradients unchanged byte for byte under "
    "the deterministic mode, on this card and stack | identity without the deterministic mode |",
    "| P2 FALSIFIED | removing the argsort and the division alone recovers at most a quarter: H_build fails here in P2's "
    "form | that the device-side build as a whole is not the cost (the count kernel is in no single removal: P4's "
    "residual and P7); a mechanism for the rest |",
    "| P3 FALSIFIED | removing the read alone recovers at least half of RPR's saving | that the read's own latency is the "
    "mechanism (P7); if the census's `read_only - on` is not 0, the RESULTS file says the device-side build "
    "synchronised on its own |",
    "| P4 HELD | the two shares are read as parts of one gain that add | |",
    "| P5 HELD | no recompute in these presentations routed differently from its forward | that none ever does |",
    "| P6, P7 (REPORTING) | the numbers as measured | any verdict |",
)


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sums(name):
    out = {}
    for line in (BOX / name).read_text().splitlines():
        if line and not line.startswith("#"):
            digest, path = line.split("  ", 1)
            out[path] = digest
    return out


def _reducer():
    spec = importlib.util.spec_from_file_location("rpa_reduce_results", RPA / "rpa_reduce.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _verdict():
    return json.loads((BOX / "verdict.json").read_text())


def _ws(text):
    return " ".join(text.split())


def _results():
    return (RPA / "RESULTS-rpa.md").read_text()


def test_the_runner_invokes_the_reducer_as_the_re_derivation_does():
    assert 'python rpa_reduce.py --dir "$W" --out "$W/verdict.json"' in (RPA / "rpa_run.sh").read_text()


def test_the_committed_files_are_the_stores_and_every_file_is_accounted_for():
    sums, store_only = _sums("SHA256SUMS"), _sums("STORE-ONLY.sha256")
    committed = {p.relative_to(BOX).as_posix() for p in BOX.rglob("*") if p.is_file()}
    committed -= {"README.md", "SHA256SUMS", "STORE-ONLY.sha256"}
    assert (len(sums), len(store_only), len(committed)) == COUNTS
    assert not committed & store_only.keys()
    assert committed | store_only.keys() == sums.keys()
    for path in committed:
        assert _sha(BOX / path) == sums[path], path
    for path, digest in store_only.items():
        assert sums[path] == digest, path
    assert sums["verdict.json"] == VERDICT_SHA256 == _sha(BOX / "verdict.json")
    assert {*RECORDS, "verdict.json", "summary.txt", "registration.json"} <= committed
    for kept in ("versions.txt", "logs/fetch.log", "data.json", "ds_manifest.json", *STAGED_CODE):
        assert kept in store_only, kept
    assert sum(p.startswith("__pycache__/") for p in store_only) == 2
    for path in committed:  # no carriage return in a committed file
        assert b"\r" not in (BOX / path).read_bytes(), path


def test_the_verdict_re_derives_byte_for_byte(tmp_path):
    out = tmp_path / "verdict.json"
    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout):
        assert _reducer().main(["--dir", str(BOX), "--out", str(out)]) == 0
    assert hashlib.sha256(out.read_bytes()).hexdigest() == VERDICT_SHA256
    lines = [ln for ln in (BOX / "summary.txt").read_text().splitlines() if ln.startswith("RPA_VERDICT ")]
    assert stdout.getvalue().splitlines() == lines and len(lines) == 1


def test_the_reading_is_the_one_results_states():
    v = _verdict()
    assert (v["verdict"], v["reasons"]) == ("VALID", [])
    assert [v[p]["verdict"] for p in ("P1", "P2", "P3", "P4", "P5")] == ["HELD", "FALSIFIED", "FALSIFIED", "HELD", "HELD"]
    assert v["P2"]["sigma_B"] == {"a": -0.0102, "b": -0.001}
    assert v["P3"]["sigma_R"] == {"a": 0.9675, "b": 0.9569}
    assert v["P4"]["A"] == {"a": 0.9573, "b": 0.956}
    assert v["P5"]["where"] == []
    sp = v["speed"]
    assert all(0.98 <= x <= 1.02 for x in sp["self_pairs"].values())
    assert [round(sp["self_pairs"][a], 4) for a in ("off", "read_only", "build_only", "on")] == [
        0.9971, 0.9953, 0.9978, 0.9969]
    for x, want in (("a", (0.6621, 0.6406, -0.0068, 1.2343, 3.5055, 2.8748, 3.5084, 2.8414)),
                    ("b", (0.6643, 0.6357, -0.0007, 1.2348, 3.4993, 2.8611, 3.5117, 2.8299))):
        d = sp["per_draw"][x]
        m = d["medians"]
        got = (d["D"], d["D_R"], d["D_B"], d["S"], m["off"], m["read_only"], m["build_only"], m["on"])
        assert tuple(round(g, 4) for g in got) == want, x
        assert sp["resolution"][x] <= 0.10 * d["D"], x
    assert min(sp["per_draw"][x]["S"] for x in "ab") >= 1.05
    g = v["gross"]["G"]
    assert g["held"] and round(g["min_cosine"], 6) == 0.999919
    p6 = v["P6"]
    assert p6["measured"] == {"off-on": 192, "build_only-on": 192, "read_only-on": 0}
    assert [p6["census"][a]["flagged_syncs"] for a in ("off", "read_only", "build_only", "on")] == [409, 217, 409, 217]
    pp = v["P7"]["per_pass_ms"]
    assert [round(pp[x]["D_R"], 3) for x in "ab"] == [3.336, 3.311]
    assert set(v["reporting"]["timed_peaks"].values()) == {7962888192}
    text = _results()
    for number in ("0.9675", "0.9569", "-0.0102", "-0.0010", "0.9573", "0.9560", "1.2343", "1.2348", "0.6621", "0.6643",
                   "0.6406", "0.6357", "3.5055", "2.8748", "3.5084", "2.8414", "3.4993", "2.8611", "3.5117", "2.8299",
                   "0.9971", "0.9953", "0.9978", "0.9969", "0.999919", "3.336", "3.311", "7,962,888,192", "1.334",
                   "34351", "#2287", VERDICT_SHA256):
        assert number in text, number


def test_the_probe_arms_are_byte_identical_to_p_off_1():
    arms = json.loads((BOX / "probe.json").read_text())["arms"]
    assert tuple(arms) == PROBE_TAGS

    def sig(a):
        return [(s["losses_hex"], s["grad_sha"]) for s in a["steps"]], a["adapter_sha_end"]

    for tag in PROBE_TAGS:
        assert arms[tag].get("error") is None and len(arms[tag]["steps"]) == 3, tag
        assert sig(arms[tag]) == sig(arms["P_off_1"]), tag
    assert arms["P_off_1"]["adapter_sha_end"].startswith("8145a24d")


def test_every_licence_quote_is_the_registrations_text():
    text, prereg = _results(), (RPA / "RPA-PREREG.md").read_text()
    source = _ws(prereg)
    table = prereg.split("## Predictions", 1)[1].split("\n## ", 1)[0]
    licenses = text.split("## What it licenses", 1)[1].split("\n## ", 1)[0]
    for row in LICENCE_ROWS:
        assert row in table.splitlines(), row
        assert row in licenses.splitlines(), row
    quotes = re.findall(r'"([^"]+)"', _ws(text))
    assert len(quotes) >= 8
    for q in quotes:
        assert q in source, q


def test_no_claim_row_and_no_status_clause_from_rpa():
    claims = json.loads((REPO / "docs" / "claims.json").read_text())["claims"]
    assert not [c for c in claims if ".rpa." in c["id"] or "RPA" in json.dumps(c)]
    assert "RPA" not in (REPO / "docs" / "STATUS.md").read_text()
    assert "No claim row." in _results()


def test_the_kit_is_registration_branchs_bytes():
    for path, digest in KIT_SHA256.items():
        assert _sha(REPO / path) == digest, path


def test_the_staged_copies_are_this_trees_files():
    store_only = _sums("STORE-ONLY.sha256")
    for name, path in STAGED_CODE.items():
        assert (AT_LAUNCH.get(name) or _sha(REPO / path)) == store_only[name], name


def test_the_registration_is_the_bytes_the_box_read_and_mains_package():
    reg = json.loads((BOX / "registration.json").read_text())
    assert reg["path"] == "bench/rpa/RPA-PREREG.md" and reg["state"] == "pushed"
    assert reg["commit"] == LAUNCH and reg["ref"] == "refs/heads/registration/rpa"
    assert reg["package_tree"] == PACKAGE_TREE
    assert _sha(RPA / "RPA-PREREG.md") == reg["blob_sha256"]


def test_each_record_names_the_launch_commit_and_the_registered_stack():
    for name in RECORDS:
        rec = json.loads((BOX / name).read_text())
        ver = rec["versions"]
        assert ver["e4b_commit"] == ver["e4b_sha_env"] == LAUNCH, name
        assert (ver["torch"], ver["transformers"], ver["bitsandbytes"], ver["gnf4_commit"], ver["model_revision"]) == (
            "2.8.0+cu128", "5.18.0", "0.50.2", "30adb1bfa76f95f9ce4a4c29734b8f36de907eca",
            "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39"), name
        assert (ver["gpu"], ver["cc"]) == ("NVIDIA GeForce RTX 5090", [12, 0]), name
        assert rec["smoke"] is False and (rec["n_fast"], rec["n_offloaded"]) == (48, 48), name
