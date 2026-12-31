# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""The order and the clock of LGC's box script (bench/lgc/lgc_run.sh): the real script, with a clock that only its own steps move.

Every step is a stand-in that takes the seconds it is given and says what it was asked to do, so a box of five hours is one second here.
``tests/test_lgc_box.py`` rehearses the steps themselves."""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parents[1] / "bench" / "lgc"
sys.path.insert(0, str(HERE))
import lgc_plan as P  # noqa: E402

#: what the two images of this lane set by themselves, as earlier boxes recorded it
IMAGE = {"PYTORCH_VERSION": "2.8.0", "CUDA_VERSION": "12.8.1", "NVIDIA_VISIBLE_DEVICES": "all", "NVIDIA_DRIVER_CAPABILITIES": "compute,utility",
         "NVIDIA_PRODUCT_NAME": "CUDA", "NV_CUDA_LIB_VERSION": "12.8.1-1", "NV_LIBNCCL_PACKAGE_VERSION": "2.25.1-1"}
HANG = '[ "%s" = "${STUCK:-}" ] && mkdir -p "runs/%s" && echo "{}" > "runs/%s/stuck.json"'
TOOLS = {"nvidia-smi": f"{HANG.replace('%s', 'driver')}\necho ${{DRIVER:-580.95.05}}", "df": "echo; echo 500G", "apt-get": '[ "$1" != install ] || echo compiler >> "$SAID.installs"',
         "date": 'case "$*" in *%s*) cat "$CLOCK";; *) echo 00:00:00;; esac'}
#: the environment the reader's script makes: its python takes the step's seconds from the clock's file and writes the step down
FIRST_RUN = r'''mkdir -p "$1/venv/bin"; echo "${1##*/}" >> "$SAID.installs"
[ "${1##*/}" = "${STUCK:-}" ] && mkdir -p "runs/$STUCK" && echo '{}' > "runs/$STUCK/stuck.json" && exit 124
echo '{}' > "$1/first_run.json"
[ "${NO_COMPILER:-}" = 1 ] && [[ "$1" == *refused ]] && exit 4
echo $(($(cat "$CLOCK") + INSTALL_S)) > "$CLOCK"
cat > "$1/venv/bin/python" <<'STEP'
#!/bin/bash
name=$2; case "$2" in screen|timed|score|calls) name="$2 $3";; esac
limit=$(sed -n 's/.*--seconds \([0-9]*\).*/\1/p' <<< "$*")
echo "$name${limit:+ within $limit}" >> "$SAID"
spent=$(python3 -c "import json, sys; print(json.loads(sys.argv[1]).get(sys.argv[2], 0))" "$SPENT" "$name")
[ -n "$limit" ] && [ "$spent" -gt "$limit" ] && spent=$limit
echo $(($(cat "$CLOCK") + spent + OVERHEAD_S)) > "$CLOCK"                # starting, stopping and writing down take time that no step counts as its own
[ "$name" = "${STUCK:-}" ] && mkdir -p "runs/${name// /-}" && echo '{}' > "runs/${name// /-}/stuck.json"
case "$name" in needs) echo "$FULL_RUN";; finalist) [ "${NO_FINALIST:-}" = 1 ] && exit 29; echo '{}' > finalist.json;; pins) exit "${PINS_RC:-0}";; esac
exit 0
STEP
chmod +x "$1/venv/bin/python"'''
#: seconds as an earlier lane's run on the 12 GB card gives them, 33 s an update and 90 to load, on the slowest network that is accepted; the tool
#: calls are an estimate. With 900 s for the reader's install before them
USUAL = {"pins": 30, "optimizer": 120, "rows": 60, "fetch": 1700, "screen host": 1700, "timed automatic": 3900, "score automatic": 400, "timed finalist": 3700,
         "calls automatic": 3200, "screen attention": 800}
NEEDS = 4300
#: the two looks at the host that come before any install
BOX = '''import os
from pathlib import Path
system_kills = lambda: {"none": None}.get(os.environ.get("COUNT"), 0)
assert os.environ.get("COUNT") != "broken"
def unseen():
    assert os.environ.get("SEEN") != "broken"
    if os.environ.get("STUCK") == "shown":
        Path("runs/shown").mkdir(parents=True)
        Path("runs/shown/stuck.json").write_text("{}")
    return {"no": "hidden"}.get(os.environ.get("SEEN"), "")
'''


@pytest.fixture
def box(tmp_path):
    def go(run_id="lgc4-3060-1", hours=5.6, spent=None, env=None, **more):
        w, tools = tmp_path / "tc1", tmp_path / "bin"
        w.mkdir()
        tools.mkdir()
        for name, text in TOOLS.items():
            (tools / name).write_text(f"#!/bin/bash\n{text}\n")
            (tools / name).chmod(0o755)
        for name in ("lgc_run.sh", "lgc_within.py"):
            shutil.copy(HERE / name, w)
        (w / "lgc_plan.py").write_text((HERE / "lgc_plan.py").read_text() + "\nCANDIDATES = {'loggetta': {'version': '0'}}\n")
        (w / "lgc_reduce.py").write_text("import os\nprint(os.environ.get('VERDICT') or '{\"verdict\": \"READ\", \"bars\": {}}')\n")
        (w / "lgc_box.py").write_text(BOX)
        (w / "first_run.sh").write_text(FIRST_RUN)
        for name in "abc":
            (w / f"{name}.whl").write_text("")
        (tmp_path / "clock").write_text("1000000\n")
        kept = {k: v for k, v in os.environ.items() if not k.startswith(("PYTORCH_", "CUDA_", "PIP_", "E4B_", "GNF4_", "TC1_"))}
        full = {**kept, **IMAGE, "PATH": f"{tools}:{os.environ['PATH']}", "CLOCK": str(tmp_path / "clock"), "INSTALL_S": "900", "OVERHEAD_S": "5", "SAID": str(tmp_path / "said"), "SPENT": json.dumps(USUAL | (spent or {})),
                "FULL_RUN": str(NEEDS), "LGC_ROOT": str(tmp_path), "TC1_RUN_NONCE": "n0", "TC1_RUN_ID": run_id, "TC1_DEADLINE_EPOCH": str(1000000 + int(hours * 3600)), **(env or {}), **more}
        done = subprocess.run(["bash", "lgc_run.sh"], cwd=w, env=full, capture_output=True, text=True)
        said = (tmp_path / "said").read_text().splitlines() if (tmp_path / "said").exists() else []
        spare = 1000000 + int(hours * 3600) - int((tmp_path / "clock").read_text())
        return done.returncode, [s for s in said if s != "needs"], (w / "summary.txt").read_text(), spare
    return go


def names(said) -> list:
    return [s.split(" within ")[0] for s in said if s.startswith(("screen", "timed", "score", "calls", "crowded", "squeezed"))]


def within(said, name) -> int:
    return next(int(s.split(" within ")[1]) for s in said if s.startswith(name + " within"))


@pytest.mark.parametrize("host,order", [
    (1, ["screen host", "timed automatic", "score automatic", "timed finalist", "calls automatic", "screen attention"]),
    (2, ["screen host", "timed finalist", "timed automatic", "score automatic", "calls automatic", "screen attention"])])
def test_a_24_gb_box_screens_both_places_and_starts_over_before_the_tool_calls(box, host, order):
    fast = {"screen host": 700, "screen card": 200, "timed automatic": 700, "timed finalist": 700, "calls automatic": 1500, "crowded": 300, "squeezed": 10 ** 6}
    rc, said, summary, spare = box(f"lgc4-4090-{host}", hours=3, spent=fast, NO_COMPILER="1" if host == 2 else "", FULL_RUN="900")
    order = ["screen host", "screen card", *order[1:-1]]
    assert rc == 0 and names(said) == order[:-1] + ["crowded", "squeezed"] + order[-1:], (said, summary)
    assert within(said, "crowded") == within(said, "squeezed") == 1800 and "not started" not in summary and spare > 0


@pytest.mark.parametrize("host,order", [
    (1, ["screen host", "timed automatic", "score automatic", "timed finalist", "calls automatic", "screen attention"]),
    (2, ["screen host", "timed finalist", "timed automatic", "score automatic", "calls automatic", "screen attention"])])
def test_a_usual_12_gb_box_does_everything_in_its_hosts_order_with_time_left(box, host, order):
    rc, said, summary, spare = box(f"lgc4-3060-{host}", NO_COMPILER="1" if host == 2 else "")
    assert rc == 0 and names(said) == order and said.index("rows") < said.index("fetch"), summary
    assert spare > 1800 and "not started" not in summary, spare


@pytest.mark.parametrize("verdict,says", [
    ({"verdict": "PART", "bars": {"choice": {"verdict": "PASS"}, "memory": {"verdict": "UNRESOLVED"}}, "looks_wrong": ["one", "two"]}, "PART  choice=PASS memory=UNRESOLVED looks_wrong=2"),
    ({"verdict": "PART", "bars": {}, "looks_wrong": []}, "PART  looks_wrong=0"), ({"verdict": "VOID", "why": "no pins"}, "VOID no pins")])
def test_the_verdicts_line_says_how_much_looks_wrong(box, verdict, says):
    rc, _, summary, _ = box(VERDICT=json.dumps(verdict))
    assert rc == 29 and any(x.endswith(f"VERDICT {says}") for x in summary.splitlines()), summary


def test_what_the_image_sets_by_itself_is_no_foreign_setting(box):
    assert "settings already in the environment" not in box()[2]


@pytest.mark.parametrize("name", ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF", "PYTORCH_NO_CUDA_MEMORY_CACHING", "E4B_CHUNKED_LM_LOSS", "CUDA_VISIBLE_DEVICES", "CC"))
def test_a_foreign_setting_is_refused(box, name):
    rc, said, summary, _ = box(env={name: "1"})
    assert rc == 9 and f"environment: {name}" in summary and not said


@pytest.mark.parametrize("version,ends", (("580.95.05", 0), ("620.85.02", 0), ("[N/A]", 18)))
@pytest.mark.parametrize("run_id", ("lgc4-3060-1", "lgc4-3060-x"))
def test_any_driver_is_taken_that_says_which_it_is(box, run_id, version, ends):
    rc, said, summary, _ = box(run_id, DRIVER=version)
    assert rc == ends and bool(said) == (ends == 0) and ("REFUSED: the driver's version cannot be read: '[N/A]'" in summary) == (ends == 18), summary


@pytest.mark.parametrize("count,says", (("none", "this host shows no count of the processes that the system ended for want of memory"), ("broken", "no look at the system's count")))
def test_a_host_that_does_not_count_what_it_ends_is_refused_before_anything_is_installed(box, tmp_path, count, says):
    rc, said, summary, _ = box(COUNT=count)
    assert rc == 18 and f"REFUSED: {says}" in summary and not said and not (tmp_path / "said.installs").exists(), summary


@pytest.mark.parametrize("seen,says", (("no", "hidden"), ("broken", "no look at what the driver shows of a process")))
def test_a_host_that_hides_what_a_process_holds_is_refused_before_anything_is_installed(box, tmp_path, seen, says):
    rc, said, summary, _ = box(SEEN=seen)
    assert rc == 18 and f"REFUSED: {says}" in summary and not said and not (tmp_path / "said.installs").exists(), summary


class Card:
    """The driver's library, as far as the look asks it."""
    def __init__(self, fails=None):
        self.said, self.fails = [], fails

    def __getattr__(self, name):
        return lambda *given: self.said.append(name) or (2 if name == self.fails else 0)


FOUR = ["cuInit", "cuDeviceGet", "cuDevicePrimaryCtxRetain", "cuCtxSetCurrent"]
#: what the driver lists before the block is taken, while it is held, and after it was given back
LISTS = {"under its own number": ("{me}, 104", "{me}, 298", "{me}, 104", 1), "beside another program": ("7, 900\n{me}, 104", "7, 900\n{me}, 298", "7, 900\n{me}, 104", 1),
         "under the host's number": ("2960789, 104", "2960789, 298", "2960789, 104", 1), "under the host's, beside another": ("7, 900\n88, 104", "7, 950\n88, 298", "7, 950\n88, 104", 1),
         "nothing": ("", "", "", 0), "no figure": ("{me}, [N/A]", "{me}, [N/A]", "{me}, [N/A]", 0), "another alone": ("7, 366", "7, 366", "7, 366", 0),
         "one that kept it": ("7, 104", "7, 298", "7, 298", 0), "two that moved alike": ("7, 104\n8, 10", "7, 298\n8, 204", "7, 104\n8, 10", 0)}


@pytest.mark.parametrize("name", LISTS)
def test_the_look_finds_its_own_process_as_the_candidate_does(monkeypatch, name):
    import lgc_box as B

    *lists, shown = LISTS[name]
    card, asked = Card(), []

    def run(command, **how):
        assert command[:2] == ["nvidia-smi", "--query-compute-apps=pid,used_memory"]
        asked.append(len(asked))
        return SimpleNamespace(stdout=lists[asked[-1] % 3].format(me=os.getpid()) + "\n")

    monkeypatch.setattr(B.subprocess, "run", run)
    monkeypatch.setattr(B.time, "sleep", lambda s: None)
    said, times = B.unseen(card), 1 if shown else B.ASKS
    assert (said == "") if shown else ("does not show here" in said)
    assert card.said == FOUR + ["cuMemAlloc_v2", "cuMemFree_v2"] * times and len(asked) == 3 * times


@pytest.mark.parametrize("fails", [*FOUR, "cuMemAlloc_v2", "cuMemFree_v2"])
def test_a_card_that_gives_a_process_no_memory_is_named(monkeypatch, fails):
    import lgc_box as B

    monkeypatch.setattr(B, "listed", dict)
    assert B.unseen(Card(fails)) == f"the card gives a process no memory: {fails} ended with 2"


def test_the_look_asks_for_as_much_as_the_candidate_takes():
    import lgc_box as B

    measure = pytest.importorskip("loggetta.measure")
    if not hasattr(measure, "BLOCK"):
        pytest.skip("a Loggetta before 0.8.0")
    assert B.LOOK == measure.BLOCK


@pytest.mark.parametrize("code,ends", ((9, 9), (12, 12), (18, 18), (1, 9), (124, 9)))
def test_an_install_a_card_or_a_host_that_is_refused_ends_the_box_before_anything_is_fetched(box, code, ends):
    """9 is also an install that cannot plan a way of the screen; any other end of that step is taken for one of the software."""
    rc, said, summary, _ = box(PINS_RC=str(code))
    assert rc == ends and said == ["pins"] and "REFUSED: the install, the card or the host" in summary, summary


@pytest.mark.parametrize("run_id,stuck,before", [
    ("lgc4-3060-1", "screen host", ["screen host"]), ("lgc4-3060-1", "score automatic", ["screen host", "timed automatic", "score automatic"]),
    ("lgc4-3060-1", "timed automatic", ["screen host", "timed automatic"]),
    ("lgc4-3060-1", "timed finalist", ["screen host", "timed automatic", "score automatic", "timed finalist"]),
    ("lgc4-3060-2", "timed finalist", ["screen host", "timed finalist"]), ("lgc4-3060-x", "killed", ["killed"]), ("lgc4-3060-x", "cut", ["killed", "score killed", "cut"])])
def test_after_a_run_that_could_not_be_ended_nothing_more_starts_on_the_card_and_the_verdict_comes(box, run_id, stuck, before):
    rc, said, summary, _ = box(run_id, STUCK=stuck)
    assert [s for s in (s.split(" within ")[0] for s in said[said.index("fetch") + 1:]) if s not in ("finalist",)] == before, said
    assert rc == 0 and "a step before it could not be ended" in summary and "VERDICT READ" in summary, summary


@pytest.mark.parametrize("host,stuck,said,installs", [
    (1, "driver", [], []), (2, "driver", [], []), (1, "shown", [], []), (2, "first-refused", [], ["first-refused"]), (2, "first", [], ["first-refused", "compiler", "first"]),
    (1, "first", [], ["first"]), (1, "pins", ["pins"], ["first"]), (1, "optimizer", ["pins", "optimizer"], ["first"])])
def test_a_step_that_may_still_hold_the_card_ends_the_box_before_anything_more_is_installed_or_fetched(box, tmp_path, host, stuck, said, installs):
    """Each step before the download by itself; the driver had answered before it hung."""
    rc, did, summary, _ = box(f"lgc4-3060-{host}", STUCK=stuck, NO_COMPILER="1" if host == 2 else "", PINS_RC="124" if stuck == "pins" else "0")
    done = tmp_path / "said.installs"
    assert rc == 18 and did == said and (done.read_text().split() if done.exists() else []) == installs, summary
    assert "REFUSED: the card may still be held" in summary and "a step before it could not be ended" in summary, summary


def test_the_refusal_without_a_compiler_is_a_reading_and_the_box_goes_on(box, tmp_path):
    rc, said, summary, _ = box("lgc4-3060-2", NO_COMPILER="1")
    assert rc == 0 and "first-refused: code 4" in summary and (tmp_path / "said.installs").read_text().split() == ["first-refused", "compiler", "first"], summary


def limited(tmp_path, seconds, command) -> tuple:
    began = time.monotonic()
    done = subprocess.run([sys.executable, str(HERE / "lgc_within.py"), str(seconds), "step", *command], cwd=tmp_path, capture_output=True, text=True)
    return done.returncode, done.stdout, time.monotonic() - began


@pytest.mark.parametrize("command,code", (("echo said; exit 3", 3), ("exit 0", 0), ("kill -9 $$", 137), ("kill -15 $$", 143)))
def test_a_step_that_ends_by_itself_keeps_its_own_code(tmp_path, command, code):
    rc, said, _ = limited(tmp_path, 30, ["bash", "-c", command])
    assert rc == code and said == ("said\n" if code == 3 else "") and not (tmp_path / "runs").exists()


def test_a_step_past_its_limit_ends_with_all_that_it_started(tmp_path):
    rc, _, took = limited(tmp_path, 1, ["bash", "-c", "trap '' TERM; (sleep 5; echo late > late) & wait"])
    assert rc == P.LATE and took < 5 and not (tmp_path / "runs").exists()
    time.sleep(max(0, 6 - took))
    assert not (tmp_path / "late").exists()


def test_a_step_that_no_kill_ends_is_left_behind_and_named(tmp_path, monkeypatch):
    import lgc_within

    waited, killed = [], []

    class Hung:
        pid = 7

        def __init__(self, command, **how):
            pass

        def wait(self, timeout=None):
            waited.append(timeout)
            raise subprocess.TimeoutExpired("step", timeout)
    monkeypatch.setattr(lgc_within.subprocess, "Popen", Hung)
    monkeypatch.setattr(lgc_within.os, "killpg", lambda *a: killed.append(a))
    monkeypatch.chdir(tmp_path)
    assert lgc_within.main("900", "screen-host", "x") == P.LATE and waited == [900.0, P.DIES_WITHIN_S] and killed == [(7, 9)]
    assert json.loads((tmp_path / "runs" / "screen-host" / "stuck.json").read_text()) == {"pid": 7, "waited_seconds": P.DIES_WITHIN_S}


def test_no_step_of_the_box_waits_without_limit():
    """Not the system's ``timeout``, which waits for a process that no kill ends; and every word to the card goes through the helper."""
    code = [x for x in (HERE / "lgc_run.sh").read_text().splitlines() if not x.startswith("#")]
    assert not [x for x in code if "timeout" in x] and all(x.startswith("within ") for x in code if "nvidia-smi" in x), code


def test_no_full_run_starts_that_the_time_left_cannot_hold(box):
    """More than 900 s are left, and not the time of a full run by the screen's own times."""
    rc, said, summary, _ = box(spent={"screen host": 14000})
    assert "timed automatic" not in names(said) and "timed finalist" not in names(said) and "automatic not started" in summary, summary


def test_the_second_run_of_the_first_host_starts_only_when_it_fits(box):
    rc, said, summary, _ = box(spent={"screen host": 9500})
    assert "timed automatic" in names(said) and "score automatic" in names(said) and "timed finalist" not in names(said), summary


def test_on_the_second_host_the_finalist_leaves_the_automatic_run_its_time(box):
    rc, said, summary, _ = box("lgc4-3060-2", spent={"screen host": 9500})
    assert names(said)[:3] == ["screen host", "timed automatic", "score automatic"] and "finalist not started" in summary, summary


@pytest.mark.parametrize("overhead", (1, 3, 30, 100))
def test_a_finalist_that_takes_too_long_is_stopped_in_time_for_the_automatic_run(box, overhead):
    rc, said, summary, _ = box("lgc4-3060-2", spent={"timed finalist": 10 ** 6}, OVERHEAD_S=str(overhead))
    assert "timed automatic" in names(said), summary
    assert within(said, "timed automatic") >= NEEDS and "score automatic" in names(said), said


def test_the_automatic_run_leaves_its_own_score_time(box):
    rc, said, summary, _ = box(spent={"timed automatic": 10 ** 6})
    assert "score automatic" in names(said), said


def test_without_a_finalist_the_automatic_run_still_goes(box):
    rc, said, summary, _ = box("lgc4-3060-2", NO_FINALIST="1")
    assert "timed automatic" in names(said) and "timed finalist" not in names(said) and "no finalist" in summary


@pytest.mark.parametrize("said", ("", "0"))
def test_a_screen_that_gives_no_time_for_a_full_run_is_said(box, said):
    assert "no time for a full run from the screen" in box(FULL_RUN=said)[2]


def test_what_a_full_run_needs_comes_from_the_screen():
    reading = {"status": "TIMED", "step_seconds": [99.0, 40.0, 42.0, 44.0], "micro_batch": 4, "loop": "stock"}
    slower = {**reading, "step_seconds": [99.0, 60.0, 62.0, 64.0], "micro_batch": 2}
    screens = {"host": {"load_seconds": 100.0, "first": [reading, slower, {"status": "DOES_NOT_FIT"}], "second": []}, "attention": {"load_seconds": 1.0, "first": [{**reading, "step_seconds": [1.0, 1.0]}], "second": []}}
    assert P.full_run_seconds(screens) == pytest.approx(P.UPDATES * 42.0 * P.CHOICE_AT_MOST + 100 + P.AROUND_S)
    fastest, other = P.name_of({**reading, "group": "host"}), P.name_of({**slower, "group": "host"})
    assert P.full_run_seconds(screens, [fastest]) == pytest.approx(P.UPDATES * 62.0 * P.CHOICE_AT_MOST + 100 + P.AROUND_S)      # by a way that can run
    assert P.full_run_seconds(screens, [fastest, other]) == P.full_run_seconds(screens)
    assert P.full_run_seconds({}) == 0 and P.full_run_seconds({"host": {"load_seconds": 9.0, "first": [], "second": []}}) == 0
