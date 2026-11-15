
"""Math tool agent: the writer model never does arithmetic.

1. A planner call (Qwen3-VL in text mode) proposes calculations as typed operands
   (entity, metric, year, value, unit, source) plus an expression over operand names.
   Formulas stated in the documents are written as stated, with their constants as operands.
2. Code checks every operand: document values are re-read from the structured fact registry
   when entity/metric/year identify a fact, otherwise they must appear in the evidence text;
   "user assumption" operands must match a value the user supplied in THIS conversation.
3. Code evaluates the expression (safe AST evaluation) and returns the result with a one-line working
   that the answer must show.
"""
from __future__ import annotations

import ast
import json
import operator
import re
from typing import Optional

from .ingest import find_entity
from .resolve import _best, question_keys

TRIGGER = re.compile(
    r"\b(law|formula|rule of thumb|predict\w*|impl(?:y|ies|ied)|forecast error|minus|ratio|percent(?:age)? change|"
    r"by how (?:much|many)|how much (?:larger|bigger|worse|better|higher|lower|more|less)|gap|exceed\w*|"
    r"difference|differ|(?:larger|bigger|higher|greater|smaller|lower|worse|better) than|which (?:was|is|were) "
    r"(?:larger|bigger|higher|greater|smaller|lower)|compare\w*|change in|sum|total|average of)\b", re.I)
YEAR = re.compile(r"\b(19[5-9]\d|20[0-4]\d)\b")

PLAN_SYSTEM = ("You plan calculations for questions about three economics documents. You never compute results: "
               "you only choose operands from the evidence and write the expression. Output one JSON object only.")
PLAN = """Decide whether answering the QUESTION needs arithmetic (a difference, change, gap, ratio, forecast error,
or applying a formula/law stated in the documents). If it does, list each calculation with typed operands.

Rules:
- Copy every document value exactly as printed in the EVIDENCE, FIGURE READINGS or NOTES, with its source
  ("DOC2:Table A-2", "DOC1:p29", "DOC3:Figure B-4").
- A value the user supplied for this conversation has source "user assumption"; it replaces only that quantity.
- A formula or law stated in a document must be written as the document states it, keeping its constants
  (for example a slope and a threshold) as operands with the page that states them.
- "that year", "the same year", "then" refer to {year_context}.
- An actual (outturn) replaces a forecast unless the question asks for the forecast or the forecast error.
- Signs: a fall or deficit is a negative value. A change is later minus earlier; a forecast error is outturn minus forecast.
- Units: differences of rates are "percentage points".
- In a table, a value in brackets after another value is the forecast; the value before the brackets is the outturn.
- Each operand is a different quantity; never reuse one value for two different quantities.
- A law or formula "as stated in Document N" takes its constants only from Document N. Apply its full stated form:
  when a document gives a slope and the level of growth needed to keep a rate constant, the predicted change is
  slope * (growth - that level).

Return {{"needed": true|false, "calculations": [{{"description": "...", "operands": [{{"name": "a", "entity": "...",
"metric": "...", "year": "2012", "value": -0.7, "unit": "%", "source": "DOC2:Table A-2"}}], "expression": "a - b",
"result_unit": "percentage points"}}]}}
Write the JSON compactly on one line, without indentation. A question with two parts ("what would you predict, and what
actually happened?") needs one calculation per part.

{context}

QUESTION: {question}
JSON:"""

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.USub: operator.neg, ast.UAdd: operator.pos}


def safe_eval(expr: str, env: dict) -> float:
    """Evaluate + - * / and parentheses over numbers and operand names; anything else is rejected."""
    expr = expr.replace("\u2212", "-").replace("\u00d7", "*").replace("%", "")

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return float(n.value)
        if isinstance(n, ast.Name):
            if n.id not in env:
                raise ValueError(f"unknown operand {n.id}")
            return float(env[n.id])
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.operand))
        raise ValueError("unsupported expression")

    return ev(ast.parse(expr, mode="eval"))


def year_context(memory) -> str:
    """The year a follow-up refers to: the latest year named in the most recent turn of this conversation."""
    turns = getattr(memory, "turns", []) or []
    for t in reversed(turns):
        for text in (t.question, (t.answer or {}).get("answer", "") if isinstance(t.answer, dict) else ""):
            ys = YEAR.findall(text or "")
            if ys:
                return ys[-1]
    return "the year named in the question"


def _num(x) -> Optional[float]:
    try:
        return float(str(x).replace("\u2212", "-").replace("%", "").replace(",", "").strip())
    except (TypeError, ValueError):
        return None


def _appears(v: float, texts: list[str]) -> bool:
    for t in texts:
        for m in re.finditer(r"(?<![\w.])([-\u2212]?)(\d+(?:\.\d+)?)(?![\d])", t or ""):
            x = float(m.group(2)) * (-1 if m.group(1) else 1)
            if abs(abs(x) - abs(v)) < 1e-9:
                return True
    return False


def _fact_kind_wanted(metric: str) -> Optional[str]:
    m = (metric or "").lower()
    if "forecast" in m or "projected" in m or "projection" in m:
        return "forecast"
    return None


CONSTANT = re.compile(r"slope|intercept|threshold|coefficient|constant|needed to keep|normal|elasticit", re.I)
NAMED_DOC = re.compile(r"(?:as stated in|according to|stated in|from|in|using)\s+(?:Document\s*|DOC)([123])\b", re.I)


def check_operand(op: dict, facts: list, texts: list[str], overrides: list, year_ctx: str,
                  question: str = "", doc_texts: Optional[list] = None) -> tuple[Optional[float], str]:
    """Returns (value, provenance note) or (None, reason) when the operand cannot be verified."""
    src = str(op.get("source", "")).strip()
    v = _num(op.get("value"))
    year = str(op.get("year") or "")
    if not YEAR.search(year) and YEAR.search(year_ctx or ""):
        year = YEAR.search(year_ctx).group(1)
    if "user" in src.lower() or "assum" in src.lower():
        nums = [abs(_num(n)) for o in overrides for n in o.get("numbers", []) if _num(n) is not None]
        if v is not None and any(abs(abs(v) - n) < 1e-9 for n in nums):
            return v, "user assumption (this conversation only)"
        return None, "user value not supplied in this conversation"
    m_doc = NAMED_DOC.search(question or "")
    if m_doc and CONSTANT.search(f"{op.get('metric', '')} {op.get('entity', '')} {op.get('name', '')}") \
            and not src.upper().startswith(f"DOC{m_doc.group(1)}"):
        # a constant of a law "as stated in Document N" must be printed in Document N itself
        want = f"DOC{m_doc.group(1)}"
        hit = next((cit for cit, txt in (doc_texts or []) if cit.startswith(want) and v is not None and _appears(v, [txt])), None)
        if hit is None:
            return None, f"constant {op.get('name')} must come from Document {m_doc.group(1)}"
        return v, f"{op.get('metric') or op.get('name')} = {v:g} ({hit})"
    ent = find_entity(str(op.get("entity", ""))) or ""
    _, meas, _ = question_keys(f"{op.get('metric', '')}")
    if not meas:  # models often put the measure in the entity field ("U.S. output growth outturn")
        _, meas, _ = question_keys(f"{op.get('entity', '')} {op.get('metric', '')}")
    if ent and len(meas) == 1 and YEAR.search(year):
        mea = next(iter(meas))
        yr = int(YEAR.search(year).group(1))
        want = _fact_kind_wanted(str(op.get("metric", "")))
        cand = [f for f in facts if f["entity"] == ent and f["measure"] == mea and f["year"] == yr]
        if want:
            cand = [f for f in cand if f["kind"].startswith("forecast")]
            best = next((f for f in cand if f["kind"] == "forecast"), cand[0] if cand else None)
        else:
            best = _best(facts, ent, mea, yr)
        if best is not None and v is not None and abs(float(best["value"]) - v) > max(0.011 * abs(v), 1e-6):
            same_key = [f for f in facts if f["entity"] == ent and f["measure"] == mea and f["year"] == yr]
            if not any(abs(float(f["value"]) - v) <= max(0.011 * abs(v), 1e-6) for f in same_key) and _appears(v, texts):
                # the model copied a real evidence value that is no vintage of this quantity:
                # the metric mapping is unreliable, so keep the model's evidence value instead of the registry's
                best = None
        if best is not None:
            where = f"{best['doc_id']}:{best['label']}" if best.get("label") else f"{best['doc_id']}:p{best['page']}"
            return float(best["value"]), f"{ent} {mea} {yr} = {best['value']:g} ({where}, {best['kind']})"
    if v is not None and _appears(v, texts):
        return v, f"{op.get('entity', '')} {op.get('metric', '')} {year} = {v:g} ({src or 'evidence'})".strip()
    return None, f"operand {op.get('name')} = {op.get('value')} not found in the evidence"


ZERO_AT = re.compile(r"crosses the horizontal axis at the point where[^.]{0,80}?(?:roughly |about |approximately )?equal to "
                     r"(-?\d+(?:\.\d+)?)\s?%|(?:rate|growth) of (?:about |roughly |approximately )?(-?\d+(?:\.\d+)?)\s?% "
                     r"to keep[^.]{0,60}?constant", re.I)
PRODUCT = re.compile(r"\s*\(?\s*([A-Za-z_]\w*)\s*\)?\s*\*\s*\(?\s*([A-Za-z_]\w*)\s*\)?\s*")


def stated_zero_level(doc_texts: Optional[list], want_doc: str, slope: float):
    """A document that states a fitted line by its slope usually also states where the line crosses the horizontal
    axis (the level at which the change is zero, "it takes growth of about 3% to keep unemployment constant").
    Returns (level, citation) from the passage of `want_doc` that states this slope, or None."""
    for cit, txt in doc_texts or []:
        if cit.startswith(want_doc) and _appears(slope, [txt]):
            m = ZERO_AT.search(" ".join((txt or "").split()))
            if m:
                return float(m.group(1) or m.group(2)), cit
    return None


def fmt(x: float) -> str:
    r = round(x, 2)
    s = f"{r:.2f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def run_calculations(plan: dict, facts: list, texts: list[str], overrides: list, year_ctx: str,
                     question: str = "", doc_texts: Optional[list] = None) -> list[dict]:
    """Verify operands and compute every planned calculation; unverifiable calculations are dropped."""
    out = []
    for c in (plan or {}).get("calculations", [])[:3]:
        if not isinstance(c, dict):
            continue
        env, notes, ok = {}, [], True
        for op in c.get("operands", [])[:6]:
            if not isinstance(op, dict) or not re.fullmatch(r"[A-Za-z_]\w*", str(op.get("name", ""))):
                ok = False
                break
            v, why = check_operand(op, facts, texts, overrides, year_ctx, question, doc_texts)
            if v is None:
                ok = False
                break
            env[op["name"]] = v
            notes.append(f"{op['name']} = {fmt(v)}: {why}")
        if not ok or not env:
            continue
        if len(env) < 2 or not re.search(r"[-+*/]", str(c.get("expression", "")).lstrip("-")):
            continue  # a single value is not a calculation
        if len(env) > 1 and len({round(x, 9) for x in env.values()}) == 1:
            continue  # the same value used for two different quantities: the plan is wrong
        expr = str(c.get("expression", ""))
        # a law "as stated in Document N" applied as slope * x, although Document N states the line by its slope AND by
        # the level where the change is zero: the stated form is slope * (x - level). The level comes from the document.
        m_doc, m_prod = NAMED_DOC.search(question or ""), PRODUCT.fullmatch(expr)
        if m_doc and m_prod and set(m_prod.groups()) <= set(env) and len(set(m_prod.groups())) == 2:
            by_name = {str(o.get("name")): o for o in c.get("operands", []) if isinstance(o, dict)}
            slopes = [n for n in m_prod.groups() if re.search(r"slope|coefficient", f"{n} {by_name.get(n, {}).get('metric', '')} "
                                                               f"{by_name.get(n, {}).get('entity', '')}", re.I)]
            if len(slopes) == 1:
                level = stated_zero_level(doc_texts, f"DOC{m_doc.group(1)}", env[slopes[0]])
                if level is not None:
                    other = next(n for n in m_prod.groups() if n != slopes[0])
                    env["level_for_no_change"] = level[0]
                    notes.append(f"level_for_no_change = {fmt(level[0])}: level at which the change is zero, stated with the slope ({level[1]})")
                    expr = f"{slopes[0]} * ({other} - level_for_no_change)"
        try:
            res = safe_eval(expr, env)
        except Exception:
            continue
        shown = re.sub(r"\b[A-Za-z_]\w*\b", lambda m: f"({fmt(env[m.group(0)])})" if m.group(0) in env else m.group(0), expr)
        unit = str(c.get("result_unit", "") or "")
        if unit.strip().lower() in ("%", "percent") and "-" in expr.lstrip("-") and "/" not in expr and "*" not in expr:
            unit = "percentage points"  # a difference of two rates is in points, not percent
        out.append({"description": str(c.get("description", ""))[:160], "expression": expr, "values": env,
                    "working": f"{shown} = {fmt(res)}", "result": res, "unit": unit,
                    "operands": notes})
    return out


CHANGE_IN = re.compile(r"\bchange in (?:the )?([A-Za-z.\u2019' -]{3,60}?)(?=\s+(?:would|will|should|could|do|did|does|was|is|for|in|"
                       r"between|from|during|and|that|you)\b|[?,.;]|$)", re.I)


def registry_changes(question: str, facts: list, year_ctx: str = "") -> list[dict]:
    """Year-over-year change of a rate that the question asks about ("what change in unemployment ... for 2012,
    and what actually happened?"), computed from the fact registry only: value(year) - value(year - 1), each the
    best vintage (revision > outturn > forecast). No model is involved. Output growth is itself a change, so
    "change in output" is not differenced."""
    m = CHANGE_IN.search(re.sub(r"\bU\.S\.", "US", question or ""))   # the dots of "U.S." do not end the phrase
    if not m:
        return []
    ents, _, years = question_keys(question)
    _, meas, _ = question_keys(m.group(1))
    if not years and YEAR.search(year_ctx or ""):
        years = {int(YEAR.search(year_ctx).group(1))}
    if len(ents) != 1 or len(meas) != 1 or len(years) != 1:
        return []
    ent, mea, yr = next(iter(ents)), next(iter(meas)), next(iter(years))
    if mea == "output growth" and "growth" not in m.group(1).lower():
        return []
    cur, prev = _best(facts, ent, mea, yr), _best(facts, ent, mea, yr - 1)
    if not cur or not prev:
        return []

    def where(f):
        return f"{f['doc_id']}:{f['label']}" if f.get("label") else f"{f['doc_id']}:p{f['page']}"

    a, b = float(cur["value"]), float(prev["value"])
    return [{"description": f"Actual change in {ent} {mea} from {yr - 1} to {yr}", "expression": "later - earlier",
             "values": {"later": a, "earlier": b}, "working": f"({fmt(a)}) - ({fmt(b)}) = {fmt(a - b)}", "result": a - b,
             "unit": "percentage points",
             "operands": [f"later = {fmt(a)}: {ent} {mea} {yr} = {cur['value']:g} ({where(cur)}, {cur['kind']})",
                          f"earlier = {fmt(b)}: {ent} {mea} {yr - 1} = {prev['value']:g} ({where(prev)}, {prev['kind']})"]}]


def needs_math(question: str, operation: str = "") -> bool:
    return operation in ("difference", "ratio") or bool(TRIGGER.search(question))


def calculator_note(calcs: list[dict]) -> list[str]:
    notes = []
    for c in calcs:
        notes.append(f"CALCULATOR (computed by code; use this result and show the working): {c['description']}: "
                     f"{c['working']} {c['unit']}. Operands: " + "; ".join(c["operands"]))
    return notes


def _objects(text: str, start: int) -> list[dict]:
    """Complete JSON objects that begin at or after `start`, at the same nesting level."""
    out, i = [], start
    while True:
        s = text.find("{", i)
        if s < 0:
            return out
        depth, end, in_str, esc = 0, -1, False, False
        for k in range(s, len(text)):
            ch = text[k]
            if in_str:
                esc = (ch == "\\") and not esc
                if ch == '"' and not esc:
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end = k
                    break
        if end < 0:
            return out
        try:
            obj = json.loads(text[s:end + 1])
            if isinstance(obj, dict):
                out.append(obj)
        except json.JSONDecodeError:
            pass
        i = end + 1


def plan_json(raw: str) -> dict:
    """The planner's JSON. If the output was cut off, the calculations that are complete are kept
    (previously a cut-off plan was read as "no calculation", and the writer did the arithmetic itself)."""
    raw = re.sub(r"^```(?:json)?|```$", "", (raw or "").strip(), flags=re.M)
    s = raw.find("{")
    if s < 0:
        return {}
    try:
        obj = json.loads(raw[s:raw.rfind("}") + 1])
        if isinstance(obj, dict) and ("calculations" in obj or "needed" in obj):
            return obj
    except json.JSONDecodeError:
        pass
    whole = _objects(raw, s)
    if whole and ("calculations" in whole[0] or "needed" in whole[0]):
        return whole[0]
    m = re.search(r'"calculations"\s*:\s*\[', raw)
    if not m:
        return {}
    calcs = [c for c in _objects(raw, m.end()) if isinstance(c.get("operands"), list) and c.get("expression")]
    return {"needed": bool(calcs), "calculations": calcs}
