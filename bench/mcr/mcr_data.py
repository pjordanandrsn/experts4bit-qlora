# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""MCR's four tasks beside SAPI's two: the prompts, the early stop and the scorers. Standard library only.

A math answer is read from the last line of the form ``Answer: ...``. A code answer is one fenced block. It is run with the
task's own tests in a process of its own, with limits, in an empty directory and with an empty environment. That process
can still reach the network and read files, so nothing secret may be within its reach: ``secrets_visible`` names what is,
and the code scorers refuse to run while it names anything.
"""

import os
import re
import signal
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

from bench.sapi import sapi_data as S

# A reading's new tests: the plan's four, and Amendment 2's two, which are code items that the first reading did not have.
# ``TASKS`` is the reading this process speaks of (``mcr_reduce.use``).
READINGS = {"first": ("gsm8k", "math500", "humaneval", "mbpp"), "code": ("leetcode", "mbpp2")}
TASKS = READINGS["first"]
FAMILY = {"gsm8k": "math", "math500": "math", "humaneval": "code", "mbpp": "code", "leetcode": "code", "mbpp2": "code"}
# New tokens. MATH-500 had 1,024 at the registration: Amendment 1.
CAPS = {"gsm8k": 512, "math500": 2048, "humaneval": 768, "mbpp": 512, "leetcode": 1024, "mbpp2": 512, "sql": 320, "api": 320}
GOOD = {"gsm8k": "number", "math500": "form", "humaneval": "ran", "mbpp": "ran", "leetcode": "ran", "mbpp2": "ran", "sql": "rows",
        "api": "calls"}
WALL = 10.0                                                     # seconds one program may run
BARE = ("leetcode",)                                            # their programs see the standard library alone: Amendment 2

HEAD = {
    "gsm8k": ("Solve the problem. Reason in a few short steps, then end with one line of the form\nAnswer: <number>\n\n"
              "Problem:\n{question}"),
    "math500": ("Solve the problem. Reason in a few short steps, then end with one line of the form\nAnswer: <final answer>\n"
                "Give the final answer in simplest form, in LaTeX where it needs it, without units or words.\n\n"
                "Problem:\n{question}"),
    "humaneval": ("Complete the Python function. Answer with the whole function in one ```python code block and nothing "
                  "else.\n\n```python\n{code}\n```"),
    "mbpp": ("Write a Python function for the task. It has to pass the tests. Answer with one ```python code block and "
             "nothing else.\n\nTask:\n{question}\n\nTests:\n{tests}"),
    "leetcode": ("Solve the problem by completing the Python class. Answer with the whole class in one ```python code block "
                 "and nothing else.\n\nProblem:\n{question}\n\n```python\n{code}\n```"),
}
HEAD["mbpp2"] = HEAD["mbpp"]


def prompt(item):
    task = item["task"]
    if task in S.SCORE:
        return S.prompt(item)
    if task == "humaneval":
        return HEAD[task].format(code=item["prompt"].rstrip("\n"))
    if task in ("mbpp", "mbpp2"):
        return HEAD[task].format(question=item["question"], tests="\n".join(item["tests"]))
    if task == "leetcode":
        return HEAD[task].format(question=item["question"], code=item["starter"].rstrip())
    return HEAD[task].format(question=item["question"])


# ---- math -----------------------------------------------------------------------------------------------------------
LINE = re.compile(r"(?im)^[ \t>#*_\-]*(?:final[ \t]+)?answer[ \t*_]*[:=][ \t*_]*(\S.*?)[ \t*_]*$")
NUMBER = re.compile(r"-?(?:\d[\d,]*(?:\.\d+)?|\.\d+)(?:[ \t]*/[ \t]*\d+)?")


def answer_line(text):
    """What follows the last ``Answer:`` at the start of a line, or None."""
    found = LINE.findall(text)
    return found[-1] if found else None


def number(text):
    """The first number after the last ``=`` of the text, as a fraction. ``18 (in 2 days)`` is 18 and ``5 + 3 = 8`` is 8."""
    m = NUMBER.search(text.rsplit("=", 1)[-1].replace("$", "").replace("\\", ""))
    if not m:
        return None
    try:
        return Fraction(m.group(0).replace(",", "").replace(" ", "").replace("\t", ""))
    except (ValueError, ZeroDivisionError):
        return None


def score_gsm8k(item, text):
    line = answer_line(text)
    if line is None:
        return 0, "no answer line"
    got = number(line)
    if got is None:
        return 0, "no number"
    return int(got == number(item["reference"])), GOOD["gsm8k"]


def _braced(s, i):
    """What stands inside the braces that open at ``s[i]``."""
    depth = 0
    for j in range(i, len(s)):
        depth += (s[j] == "{") - (s[j] == "}")
        if depth == 0:
            return s[i + 1:j]
    return None


def unboxed(s):
    """The content of the last ``\\boxed{...}``, or None."""
    i = max(s.rfind("\\boxed"), s.rfind("\\fbox"))
    if i < 0:
        return None
    j = s.find("{", i)
    return _braced(s, j) if j >= 0 and s[i:j].strip() in ("\\boxed", "\\fbox") else None


def _fracs(s):
    """``\\frac12`` and ``\\frac1{2}`` as ``\\frac{1}{2}``."""
    first, *rest = s.split("\\frac")
    out = first
    for p in rest:
        out += "\\frac"
        if p[:1] == "{" or len(p) < 2:
            out += p
        elif p[1] == "{":
            out += "{" + p[0] + "}" + p[1:]
        else:
            out += "{" + p[0] + "}{" + p[1] + "}" + p[2:]
    return out


def norm_math(s):
    """One spelling for answers that differ only in how they are written. Not a computer algebra system: answers that are
    equal but written differently beyond this count as different, for every model alike."""
    s = s.strip()
    inner = unboxed(s)
    s = s if inner is None else inner
    for gone in ("\n", "\\!", "\\,", "\\;", "\\ ", "\\$", "$", "\\left", "\\right", "^{\\circ}", "^\\circ", "\\%", "%"):
        s = s.replace(gone, "")
    s = s.replace("tfrac", "frac").replace("dfrac", "frac")
    if "\\text{ " in s:                                         # units after the answer
        s = s.split("\\text{ ")[0]
    s = re.sub(r"\\(?:text|mathrm|textbf|mathbf)\{([^{}]*)\}", r"\1", s)
    s = s.strip().rstrip(".")
    if s.count("=") == 1 and len(s.split("=")[0].strip()) <= 2:  # ``x = 5``
        s = s.split("=")[1]
    s = s.replace(" ", "")
    s = _fracs(re.sub(r"\\sqrt(\w)", r"\\sqrt{\1}", s)).replace("{.", "{0.")
    if s.startswith("."):
        s = "0" + s
    if s.startswith("-."):
        s = "-0" + s[1:]
    m = re.fullmatch(r"(-?\d+)/(\d+)", s)
    if m:
        s = "\\frac{%s}{%s}" % m.groups()
    return "\\frac{1}{2}" if s == "0.5" else s


def _value(s):
    m = re.fullmatch(r"(-?)\\frac\{(-?\d+)\}\{(\d+)\}", s)
    try:
        if m:
            return Fraction(int(m.group(2)), int(m.group(3))) * (-1 if m.group(1) else 1)
        return Fraction(s.replace(",", "")) if re.fullmatch(r"-?(?:\d[\d,]*)?\.?\d+", s) else None
    except (ValueError, ZeroDivisionError):
        return None


def score_math500(item, text):
    line = answer_line(text)
    if line is None:
        line = unboxed(text)
    if line is None:
        return 0, "no answer line"
    got, want = norm_math(line), norm_math(item["reference"])
    same = got == want or (_value(got) is not None and _value(got) == _value(want))
    return int(same), GOOD["math500"]


# ---- code -----------------------------------------------------------------------------------------------------------
FENCE = re.compile(r"```[ \t]*(?:python|py)?[ \t]*\n(.*?)```", re.S | re.I)


def code_of(text):
    """The first fenced block; failing that what follows an opened fence; failing that the whole answer."""
    m = FENCE.search(text)
    if m:
        return m.group(1)
    i = text.find("```")
    if i < 0:
        return text
    return text[i + 3:].partition("\n")[2]


def program(item, code):
    """The answer with the task's own tests after it."""
    if item["task"] in ("mbpp", "mbpp2"):
        return "\n".join([code, "", item["setup"], *item["tests"], ""])
    if item["task"] == "leetcode":                              # the data set's own imports and helpers, the class, its tests
        return f"{item['head']}\n\n{code}\n\n{item['test']}\n\ncheck({item['entry']})\n"
    whole = re.search(r"(?m)^def[ \t]+%s\b" % re.escape(item["entry"]), code)
    body = item["head"] + "\n" + code if whole else item["prompt"] + code
    return f"{body}\n\n{item['test']}\n\ncheck({item['entry']})\n"


# HF_TOKEN and OPENAI_API_KEY, but not the trainer's TOKEN_BUDGET or TOKENIZERS_PARALLELISM.
SECRET = re.compile(r"(?:^|_)(?:TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIALS)$|API_?KEY|SECRET_(?:ACCESS_)?KEY", re.I)


def secrets_visible(env=None, home=None):
    """Names of what a program started here could read and should not: variables that look like keys, and key files."""
    env = os.environ if env is None else env
    home = Path(home) if home else Path.home()
    names = [k for k in env if SECRET.search(k)]
    cache = Path(env.get("HF_HOME") or home / ".cache" / "huggingface")
    files = [home / ".huggingface" / "token", cache / "token", cache / "stored_tokens", home / ".netrc", home / ".git-credentials"]
    if (home / ".ssh").is_dir():
        files += [p for p in (home / ".ssh").iterdir() if p.name.startswith("id_") and p.suffix != ".pub"]
    return sorted(set(names) | {str(p) for p in files if p.exists()})


def _limits():
    import resource

    for what, n in ((resource.RLIMIT_CPU, int(WALL) + 1), (resource.RLIMIT_FSIZE, 1 << 24), (resource.RLIMIT_CORE, 0)):
        resource.setrlimit(what, (n, n))
    try:
        resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))
    except (ValueError, OSError):                               # not every system lets a process lower it
        pass


def run_python(source, wall=WALL, bare=False):
    """(1, 'ran') when the program ends with exit code 0 inside the limits; otherwise 0 and the kind of failure. ``bare``:
    without the interpreter's installed packages, so that the same answer scores the same on every machine."""
    with tempfile.TemporaryDirectory(prefix="mcr-") as d:
        Path(d, "p.py").write_text(source, encoding="utf-8")
        with open(Path(d, "err"), "wb") as err:
            p = subprocess.Popen([sys.executable, "-I", "-B", *(["-S"] if bare else []), "p.py"], cwd=d, stdin=subprocess.DEVNULL,
                                 stdout=subprocess.DEVNULL,
                                 stderr=err, env={"PATH": "/usr/bin:/bin", "HOME": d, "TMPDIR": d, "PYTHONHASHSEED": "0"},
                                 preexec_fn=_limits, start_new_session=True)
            try:
                code = p.wait(timeout=wall + 2)
            except subprocess.TimeoutExpired:
                code = None
            finally:
                try:                                            # whatever it started goes with it
                    os.killpg(p.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
                p.wait()
        if code == 0:
            return 1, GOOD["humaneval"]
        if code is None or code in (-signal.SIGXCPU, -signal.SIGKILL):
            return 0, "timeout"
        said = Path(d, "err").read_bytes()[-2000:].decode("utf-8", "replace").strip().splitlines()[-1:]
        m = re.match(r"([A-Za-z_][\w.]*)(?::|$)", said[0]) if said else None
        return 0, m.group(1)[:60] if m else f"exit {code}"


def score_code(item, text):
    seen = secrets_visible()
    if seen:
        raise RuntimeError("will not run a model's code within reach of: " + ", ".join(seen)[:300])
    code = code_of(text)
    if not code.strip():
        return 0, "no code"
    return run_python(program(item, code), bare=item["task"] in BARE)


SCORE = {**S.SCORE, "gsm8k": score_gsm8k, "math500": score_math500, "humaneval": score_code, "mbpp": score_code,
         "leetcode": score_code, "mbpp2": score_code}


def finished(task, text):
    """True once more tokens cannot change the scored answer: the generation loop's early stop."""
    if task in S.SCORE:
        return S.finished(task, text)
    if FAMILY[task] == "code":
        return text.count("```") >= 2
    last = None
    for last in LINE.finditer(text):
        pass
    return last is not None and "\n" in text[last.end():]


# What SAPI's generation loop needs of a data module, for all six tasks.
BOTH = SimpleNamespace(prompt=prompt, finished=finished, SCORE=SCORE)


# ---- items ----------------------------------------------------------------------------------------------------------
def gsm8k_item(i, row):
    return {"id": f"gsm8k-{i}", "task": "gsm8k", "question": row["question"].strip(),
            "reference": row["answer"].split("####")[-1].strip().replace(",", "")}


def math500_item(i, row):
    return {"id": f"math500-{i}", "task": "math500", "question": row["problem"].strip(), "reference": row["answer"].strip(),
            "subject": row.get("subject"), "level": row.get("level")}


def humaneval_item(i, row):
    entry, head = row["entry_point"], row["prompt"]
    at = head.rfind(f"def {entry}(")
    return {"id": f"humaneval-{i}", "task": "humaneval", "prompt": head, "head": head[:max(at, 0)], "entry": entry,
            "test": row["test"], "reference": row["canonical_solution"]}


def mbpp_item(i, row, task="mbpp"):
    return {"id": f"mbpp-{row['task_id']}", "task": task, "question": row["text"].strip(), "tests": list(row["test_list"]),
            "setup": row.get("test_setup_code") or "", "reference": row["code"]}


def mbpp2_item(i, row):
    """A row of one of MBPP's other splits. Its number is MBPP's own, which no row of the test split has."""
    return mbpp_item(i, row, "mbpp2")


def leetcode_item(i, row):
    return {"id": f"leetcode-{row['question_id']}", "task": "leetcode", "question": row["problem_description"].strip(),
            "starter": row["starter_code"], "head": row["prompt"], "entry": row["entry_point"], "test": row["test"],
            "reference": row["completion"], "level": row["difficulty"]}


ITEM = {"gsm8k": gsm8k_item, "math500": math500_item, "humaneval": humaneval_item, "mbpp": mbpp_item, "leetcode": leetcode_item,
        "mbpp2": mbpp2_item}


def telling(item, wall=WALL):
    """Whether the task's own reference is scored as right: an item that fails this cannot tell a right answer from a wrong one."""
    task = item["task"]
    if task == "gsm8k":
        return score_gsm8k(item, "Answer: " + item["reference"])[0] == 1
    if task == "math500":
        return score_math500(item, "Answer: " + item["reference"])[0] == 1
    whole = item["prompt"] + item["reference"] if task == "humaneval" else item["reference"]
    return run_python(program(item, whole), wall, item["task"] in BARE)[0] == 1     # the task authors' code, not a model's
