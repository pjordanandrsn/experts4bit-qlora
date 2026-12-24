# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""SAPI's two tasks: item selection, prompts and scorers. Pure Python; nothing here needs torch.

SQL is scored by EXECUTION: each item carries its own schema and rows, so the reference and the answer run in a fresh
in-memory SQLite database and their results are compared. API is scored by exact match of the parsed calls: the same
multiset of (function, arguments) after JSON-style value normalisation. Neither scorer reads a model or the network."""

import ast
import hashlib
import json
import math
import re
import sqlite3
import time

STEP_LIMIT, ROW_LIMIT = 5_000_000, 10_000
SQL_HEAD = ("You write SQLite. Answer with one SQL query and nothing else.\n\n### Schema:\n{context}\n\n### Question:\n{question}\n\n"
            "### SQL:\n")
API_HEAD = ("You call functions. Answer only with a list of calls in the form [name(arg=value, ...), ...], using Python literals "
            "for the values. Leave out optional arguments the request does not give.\n\n### Functions:\n{tools}\n\n### Request:\n"
            "{question}\n\n### Calls:\n")


def digest(items):
    h = hashlib.sha256()
    for it in items:
        h.update(json.dumps(it, sort_keys=True, ensure_ascii=False).encode())
        h.update(b"\n")
    return h.hexdigest()


# ---- SQL ------------------------------------------------------------------------------------------------------------
def _cell(v):
    if isinstance(v, float) and abs(v) < 1e15:              # also false for inf
        return int(v) if v == int(v) else round(v, 6)
    return v


def _authorizer(action, *_):
    # An answer may only read. ATTACH, PRAGMA, writes and extension loading are refused by SQLite itself.
    ok = (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE)
    return sqlite3.SQLITE_OK if action in ok else sqlite3.SQLITE_DENY


def _context_authorizer(action, *_):
    return sqlite3.SQLITE_DENY if action in (sqlite3.SQLITE_ATTACH, sqlite3.SQLITE_DETACH) else sqlite3.SQLITE_OK


class _Median:
    """For a build of SQLite without median(), which needs ENABLE_PERCENTILE: NULL is left out, anything else has to be a finite number.
    A plain aggregate: Python's window functions crash the process when a frame is read before a row has entered it."""
    def __init__(self):
        self.seen = []

    def step(self, x):
        if x is not None:
            if not isinstance(x, (int, float)) or math.isinf(x):
                raise ValueError("not a finite number")
            self.seen.append(float(x))

    def finalize(self):
        x, n = sorted(self.seen), len(self.seen)
        return x[(n - 1) // 2] + (x[n // 2] - x[(n - 1) // 2]) * 0.5 if n else None


def _has_median():
    try:
        return bool(sqlite3.connect(":memory:").execute("SELECT median(1)").fetchall())
    except sqlite3.OperationalError:
        return False


HAS_MEDIAN = _has_median()


def run_sql(context, query, wall=2.0):
    """(rows, None) or (None, reason). A fresh database per call; read-only, step-bounded and wall-bounded."""
    con = sqlite3.connect(":memory:")
    if not HAS_MEDIAN:
        con.create_aggregate("median", 1, _Median)
    end = time.monotonic() + wall
    ticks = [0]

    def tick():
        ticks[0] += 1
        return 1 if ticks[0] * 1000 > STEP_LIMIT or time.monotonic() > end else 0

    con.set_progress_handler(tick, 1000)
    con.set_authorizer(_context_authorizer)
    try:
        try:
            con.executescript(context)
        except (sqlite3.Error, sqlite3.Warning, ValueError) as e:
            return None, f"context: {type(e).__name__}"
        con.set_authorizer(_authorizer)
        try:
            cur = con.execute(query)
            rows = cur.fetchmany(ROW_LIMIT + 1)
        except (sqlite3.Error, sqlite3.Warning, ValueError, OverflowError) as e:
            return None, f"query: {type(e).__name__}"
        if len(rows) > ROW_LIMIT:
            return None, "query: too many rows"
        return [tuple(_cell(v) for v in r) for r in rows], None
    finally:
        con.close()


SQL_STARTS = r"\s*(--[^\n]*\n\s*)*(select\b|with\s+(recursive\s+)?[\w\"`]+\s*(\([^)]*\)\s*)?as\b|\()"
API_STARTS = r"\s*\["


def _body(text, starts):
    """(the part of a completion that holds the answer, 'direct' | 'fenced' | None). An answer that starts at once runs to
    the next section header. Otherwise it is the first fenced block, wherever that is."""
    if re.match(starts, text, re.I):
        before = text.split("```")[0]
        if "```" not in text or ";" in before or not re.search(r"[:.]\s*$", before):    # "Select the rows like this:" is prose
            return text.split("\n###")[0], "direct"
    m = re.search(r"```[ \t]*(?:(?:sqlite|sql|python|json)\b|(?!select\b|with\b)[a-z0-9_+-]+(?=\n))?(.*)", text, re.I | re.S)
    return (m.group(1), "fenced") if m else (text.split("\n###")[0], None)


def _statement(t):
    """(the first statement, whether its end was seen)."""
    quote = None
    for i, ch in enumerate(t):
        if quote:
            quote = None if ch == quote else quote
        elif ch in "'\"":
            quote = ch
        elif ch == ";" and t[:i].strip():
            return t[:i].strip(), True
    return t.strip(), False


def sql_answer(text):
    """The first statement of a completion."""
    return _statement(_body(text, SQL_STARTS)[0].split("```")[0])[0].lstrip("; \n")


def ordered(query):
    """True when the reference fixes an order at the top level (outside every parenthesis)."""
    depth, flat = 0, []
    for ch in re.sub(r"'[^']*'", "''", query):
        depth += (ch == "(") - (ch == ")")
        flat.append(ch if depth == 0 and ch != ")" else " ")
    return bool(re.search(r"\border\s+by\b", "".join(flat), re.I))


def score_sql(item, text):
    want, err = run_sql(item["context"], item["reference"])
    if err:
        raise ValueError(f"reference does not run: {err}")
    got, err = run_sql(item["context"], sql_answer(text))
    if err:
        return 0, err
    if ordered(item["reference"]):
        return int(got == want), "rows"
    return int(sorted(map(repr, got)) == sorted(map(repr, want))), "rows"


SWAP = {"sum": "avg", "avg": "sum", "min": "max", "max": "min", ">": "<", "<": ">", ">=": "<", "<=": ">", "desc": "asc"}
ENDS = {"group", "order", "having", "limit", "union", "intersect", "except", "window"}


def mutants(query):
    """The query with one mistake each: a WHERE, HAVING, ORDER BY, LIMIT or DISTINCT left out, one AND/OR term left out, an
    aggregate, comparison (= in a WHERE included) or sort direction swapped."""
    tok = re.findall(r"'(?:[^']|'')*'|\"[^\"]*\"|`[^`]*`|\w+|\s+|<=|>=|<>|!=|.", query, re.S)
    low = [t.lower() for t in tok]
    depth, d = [], 0
    for t in tok:
        d -= t == ")"
        depth.append(d)
        d += t == "("
    out = set()

    def cut(i, j, put=" "):
        out.add("".join(tok[:i]) + put + "".join(tok[j:]))

    def end(i, stops):
        return next((j for j in range(i + 1, len(tok)) if depth[j] < depth[i] or (depth[j] == depth[i] and low[j] in stops)),
                    len(tok))
    for i, t in enumerate(low):
        if t in SWAP and (not t.isalpha() or t == "desc" or "".join(tok[i + 1:]).lstrip().startswith("(")):
            cut(i, i + 1, SWAP[t])
        elif t == "distinct":
            cut(i, i + 1)
        elif t in ("having", "limit", "order"):
            cut(i, end(i, ENDS - {t}))
        elif t == "where":
            stop = end(i, ENDS)
            cut(i, stop)
            for j in range(i, stop):
                if low[j] in ("=", "!=", "<>") and depth[j] == depth[i]:
                    cut(j, j + 1, "!=" if low[j] == "=" else "=")
        if t in ("where", "having", "on"):
            stop = end(i, ENDS | {"where", "join", "left", "inner", "right", "cross", "full"})
            marks, between = [i], False
            for j in range(i + 1, stop):
                if depth[j] == depth[i]:
                    between |= low[j] == "between"
                    if low[j] == "and" and between:
                        between = False
                    elif low[j] in ("and", "or"):
                        marks.append(j)
            marks.append(stop)
            if len(marks) > 2:
                cut(marks[0] + 1, marks[1] + 1)                     # the first term and the AND/OR after it
                for x, y in zip(marks[1:], marks[2:]):
                    cut(x, y)
    return sorted(out - {query})


def telling(item):
    """True when at least one such mistake runs, every one that runs changes the scored result, and no constant is right."""
    made = [score_sql(item, m) for m in mutants(item["reference"])]
    return (any(why == "rows" for _, why in made) and not any(ok for ok, _ in made)
            and not any(score_sql(item, f"SELECT {k}")[0] for k in (0, 1)))


# ---- API ------------------------------------------------------------------------------------------------------------
def _split(text):
    """Top-level calls of '[a(x=1), b c(y=2)]' as (name, argument text). Raises ValueError on anything else."""
    t = text.strip()
    if not t.startswith("["):
        raise ValueError("no list")
    calls, depth, quote, esc, name, args = [], 0, None, False, "", None
    for i, ch in enumerate(t[1:], 1):
        if quote:
            esc, quote = (not esc if ch == "\\" else False), (None if ch == quote and not esc else quote)
            if depth:
                args += ch
            else:
                raise ValueError("quoted name")
            continue
        if depth == 0:
            if ch == "]":
                if name.strip():
                    raise ValueError("trailing name")
                return calls
            if ch == "(":
                depth, args = 1, ""
            elif ch == ",":
                if name.strip():
                    raise ValueError("name without call")
            elif ch in "'\"":
                raise ValueError("quoted name")
            else:
                name += ch
            continue
        if ch in "'\"":
            quote = ch
        elif ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
            if depth == 0:
                calls.append((name.strip(), args))
                name, args = "", None
                continue
        args += ch
    raise ValueError("unclosed list")


_CONST = {"true": True, "false": False, "null": None, "none": None}


def _value(node):
    if isinstance(node, ast.Name) and node.id.lower() in _CONST:
        return _CONST[node.id.lower()]
    if isinstance(node, ast.Dict):
        return {str(_value(k)): _value(v) for k, v in zip(node.keys, node.values)}
    if isinstance(node, (ast.List, ast.Tuple)):
        return [_value(v) for v in node.elts]
    v = ast.literal_eval(node)
    if isinstance(v, float) and abs(v) < 1e15 and v == int(v):
        return int(v)
    if not isinstance(v, (str, int, float, bool, type(None))):
        raise ValueError("unsupported literal")
    return v.strip() if isinstance(v, str) else v


def parse_calls(text):
    """Sorted canonical calls. Positional arguments, duplicate keywords and non-literals are refused."""
    out = []
    for name, args in _split(text):
        try:
            node = ast.parse(f"f({args})", mode="eval").body
        except (SyntaxError, ValueError, RecursionError, MemoryError) as e:
            raise ValueError("arguments") from e
        keys = [k.arg for k in node.keywords]
        if not name or node.args or None in keys or len(set(keys)) != len(keys):
            raise ValueError("argument form")
        out.append([name, {k.arg: _value(k.value) for k in node.keywords}])
    return sorted(out, key=lambda c: json.dumps(c, sort_keys=True))


def api_answer(text):
    return _body(text, API_STARTS)[0].split("```")[0].strip()


def score_api(item, text):
    try:
        got = parse_calls(api_answer(text))
    except ValueError as e:
        return 0, f"parse: {e}"
    want = parse_calls(item["reference"])
    enc = lambda c: json.dumps(c, sort_keys=True)  # noqa: E731
    return int(list(map(enc, got)) == list(map(enc, want))), "calls"


SCORE = {"sql": score_sql, "api": score_api}


def finished(task, text):
    """True once more tokens cannot change the scored answer: the generation loop's early stop."""
    body, how = _body(text, SQL_STARTS if task == "sql" else API_STARTS)
    if how is None:
        return False                                                # prose so far: a fenced answer may still come
    if "```" in body or (how == "direct" and "\n###" in text):
        return True
    if task == "sql":
        return _statement(body)[1]
    try:
        return bool(_split(body))
    except ValueError:
        return False


def prompt(item):
    if item["task"] == "sql":
        return SQL_HEAD.format(context=item["context"], question=item["question"])
    return API_HEAD.format(tools=item["tools"], question=item["question"])


# ---- selection ------------------------------------------------------------------------------------------------------
def sql_item(row):
    """An item, or the reason it is left out. Kept: SELECTs whose reference runs in SQLite and returns a non-null row."""
    ref = sql_answer(row["sql"])
    if not re.match(r"\s*(select|with)\b", ref, re.I):
        return None, "not a SELECT"
    rows, err = run_sql(row["sql_context"], ref)
    if err:
        return None, err.split(":")[0] + " fails"
    if not rows or all(v is None for r in rows for v in r):
        return None, "empty result"
    return dict(task="sql", id=f"sql-{row['id']}", context=row["sql_context"].strip(), question=row["sql_prompt"].strip(),
                reference=ref), None


def api_item(i, row):
    """Kept: first turns answered by calls that parse, naming only offered functions and known arguments."""
    turns = row["conversations"]
    if len(turns) < 2 or turns[0]["from"] != "user" or turns[1]["from"] != "assistant":
        return None, "shape"
    start = row["system"].find("[{")
    if start < 0:
        return None, "no functions"
    try:
        tools, _ = json.JSONDecoder().raw_decode(row["system"][start:])
    except ValueError:
        return None, "functions do not parse"
    ref = turns[1]["value"].strip()
    if not ref.startswith("["):
        return None, "answer is prose"
    try:
        calls = parse_calls(ref)
    except ValueError:
        return None, "answer does not parse"
    offered = {t.get("name"): set(((t.get("parameters") or {}).get("properties") or {})) for t in tools}
    if not calls or any(n not in offered or not set(a) <= offered[n] for n, a in calls):
        return None, "unknown function or argument"
    slim = [{k: t[k] for k in ("name", "description", "parameters") if k in t} for t in tools]
    return dict(task="api", id=f"api-{i}", tools=json.dumps(slim, ensure_ascii=False), question=turns[0]["value"].strip(),
                reference=ref), None


# ---- the frozen split -----------------------------------------------------------------------------------------------
SIZES = {"sql": {"test": 800, "val": 64, "train": 8000}, "api": {"test": 800, "val": 64, "train": 3000}}


def _norm(text):
    return re.sub(r"\W+", " ", text).strip().lower()


def keys(item):
    """What a training item may not share with a test or validation item."""
    if item["task"] == "sql":
        tables = re.findall(r"create\s+table[^;]*", item["context"], re.I)
        return {("q", _norm(item["question"])), ("c", _norm(" ".join(tables)))}
    names = [t["name"] for t in json.loads(item["tools"])]
    return {("q", _norm(item["question"]))} | {("f", re.sub(r"[\W_]+", "", n).lower()) for n in names}


def _grams(text):
    t = _norm(text)
    return frozenset(t[i:i + 3] for i in range(len(t) - 2))


def alike(a, others, bar=0.6):
    """True when a question shares at least ``bar`` of its character trigrams (Jaccard) with one of ``others``."""
    return any(min(len(a), len(b)) >= bar * max(len(a), len(b)) and len(a & b) >= bar * len(a | b) for b in others)


def shuffled(items):
    return sorted(items, key=lambda it: hashlib.sha256(("sapi/1:" + it["id"]).encode()).digest())


def split(held, pool, sizes):
    """{'test', 'val', 'train'}: test and val from ``held``, train from ``pool`` items sharing no key with either and no
    near-copy of a held question; test and val share no key with each other. Questions inside one part are distinct."""
    out, seen = {}, set()
    items = iter(shuffled(held))
    for part in ("test", "val"):
        rows, mine, qs = [], set(), set()
        for it in items:
            k = keys(it)
            q = _norm(it["question"])
            if k & seen or q in qs:
                continue
            rows.append(it)
            mine |= k
            qs.add(q)
            if len(rows) == sizes[part]:
                break
        out[part], seen = rows, seen | mine
    rows, qs, near = [], set(), [_grams(it["question"]) for it in out["test"] + out["val"]]
    for it in shuffled(pool):
        q = _norm(it["question"])
        if q in qs or keys(it) & seen or alike(_grams(q), near):
            continue
        rows.append(it)
        qs.add(q)
        if len(rows) == sizes["train"]:
            break
    out["train"] = rows
    for part, n in sizes.items():
        if len(out[part]) != n:
            raise ValueError(f"{part}: {len(out[part])} of {n}")
    return out
