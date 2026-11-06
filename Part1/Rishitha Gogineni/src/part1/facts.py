"""Numeric facts read from the document tables and trusted text.

Each fact is (entity, variable, year, value, source). Facts let the answer step see every
document's value for the same quantity, so revisions, outturns, conflicts and missing values
are decided from the data rather than left to the language model. Table layouts are document
metadata, like the crop regions in data/asset_regions.json; every value is parsed from the
extracted PDF text.
"""
import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build"
DATA = ROOT / "data"

NUM = r"[-−]?\d+(?:\.\d+)?"
YEAR = re.compile(r"\b(?:19|20)\d{2}\b")
PERIOD = re.compile(r"\b(19|20)(\d{2})\s*[-–]\s*(?:(?:19|20)(\d{2}))\b")
TRUST_RANK = {"high": 2, "medium": 1, "low": 0}

ENTITIES = {
    "United States": r"\bunited states\b|(?<![a-z])u\.\s?s\.?(?![a-z])|\bamerican?\b",
    "Euro area": r"\beuro[- ]?(?:area|zone)\b|\beurozone\b|\beurope\b",
    "China": r"\bchina\b|\bchinese\b",
    "World": r"\bworld\b|\bglobal\b",
    "Advanced economies": r"\badvanced(?:[- ]econom\w*| countries)?\b",
    "Emerging and developing economies": r"\bemerging\b|\bdeveloping (?:econom\w*|countries)\b",
}
# Places the tables do not cover. Naming one tells the answer step that no table value exists.
OTHER_PLACES = r"\b(?:india|japan|germany|france|italy|spain|greece|portugal|ireland|netherlands|austria|belgium|finland|united kingdom|britain|canada|brazil|russia|mexico|korea|australia|argentina|chile|poland|denmark|africa|latin america)\b"
VARIABLES = {
    "unemployment rate": r"\bunemploy\w*|\bjobless\w*|\bout of work\b",
    "labour force participation rate": r"\bparticipation\b",
    "inflation rate": r"\binflation\b|\bdeflation\b",
    "federal revenues": r"\brevenues?\b|\btax receipts\b",
    "federal spending": r"\bspending\b|\bexpenditures?\b|\boutlays\b",
    "budget balance": r"\bdeficits?\b|\bsurplus(?:es)?\b|\bbudget balance\b",
    "output growth": r"\boutput growth\b|\bgdp growth\b|\bgrowth\b|\bgr[eo]w\w*|\boutput\b|\bcontract\w*|\bshr[iau]nk\w*",
}
UNITS = {"federal revenues": "% of GDP", "federal spending": "% of GDP", "budget balance": "% of GDP"}
NOT_A_VARIABLE = re.compile(r"output per (?:person|worker)|per capita|growth needed|okun", re.I)
# Questions about how hard an economy was hit name no measure; output growth is the measure of activity.
ACTIVITY = re.compile(r"\brecession\b|\bdownturn\b|\bslump\b|\beconom(?:y|ies)\b.{0,40}\b(?:hit|suffer\w*|do|did|fare\w*|perform\w*)\b"
                      r"|\b(?:hit|hurt)\b.{0,40}\beconom(?:y|ies)\b", re.I)
# The world aggregate is reported together with its two country groups.
GROUPS = {"World": ["Advanced economies", "Emerging and developing economies"]}

# Layout of each numbered table. Values are read from the extracted text, never typed here.
TABLES = {
    "DOC1:Table 1-1": {"layout": "year_columns", "variable": "output growth"},
    "DOC1:Table 1-2": {"layout": "year_columns", "entity": "United States"},
    "DOC1:Table 1-3": {"layout": "year_columns", "entity": "Euro area"},
    "DOC1:Table 1-4": {"layout": "year_columns", "entity": "China"},
    "DOC2:Table A-1": {"layout": "kind_columns", "variable": "output growth",
                       "columns": [("2011", "forecast"), ("2011", "outturn"), ("2012", "forecast"),
                                   ("2012", "outturn"), ("2013", "outturn")]},
    "DOC2:Table A-2": {"layout": "bracketed", "entities": ["United States", "Euro area", "China"]},
    "DOC2:Table A-3": {"layout": "year_rows", "entity": "United States",
                       "variables": ["federal revenues", "federal spending", "budget balance"]},
    "DOC3:Table B-2": {"layout": "year_rows", "entity": "United States",
                       "variables": ["unemployment rate", "labour force participation rate"]},
}
# Document 1 was prepared in the fall of 2011; its 2011 and 2012 values are forecasts.
FORECAST_YEARS = {"DOC1": {"2011", "2012"}}


def clean(value):
    return value.replace("−", "-")


def find_all(patterns, text):
    text = re.sub(r"\bU\.?S\.?A?\b", " united states ", text)
    text = NOT_A_VARIABLE.sub(" ", text.lower())
    return [name for name, pattern in patterns.items() if re.search(pattern, text)]


VINTAGE = re.compile(r"\b(?:fall|autumn|spring|summer|winter|january|march|april|june|july|september|october|vintage|as of)[\s-]+((?:19|20)\d{2})\b", re.I)
BEFORE_CRISIS = re.compile(r"\bbefore (?:and (?:during|after) )?the (?:\w+ )?(?:crisis|recession)\b|\bpre-?crisis\b", re.I)
DURING_CRISIS = re.compile(r"\b(?:during|in|through) the (?:\w+ )?(?:crisis|recession|mess|downturn)\b|\band during\b", re.I)
# "After the 2008 crisis", "since 2009": the named year and the years that follow it. A question about what
# happened after a year asks for the path, not one step, so the span covers the peak and the years after it.
AFTER_YEAR = re.compile(r"\b(?:after|since|following|from)\b(?: the)?\s+((?:19|20)\d{2})\b", re.I)
AFTER_SPAN = int(os.environ.get("AFTER_SPAN", "3"))
# Document 1 dates the crisis from 2008 ("the crisis came ... from 2008 onward") with the recession in 2009.
CRISIS_YEARS = ("2008", "2009")


def years_in(text, periods=()):
    # Dates that only name a data vintage ("the fall-2011 forecast") are not years being asked about.
    text = VINTAGE.sub(" ", text)
    years = list(dict.fromkeys(YEAR.findall(text)))
    found_periods = [f"{a}{b}-{a if c else ''}{c}" for a, b, c in PERIOD.findall(text)]
    if BEFORE_CRISIS.search(text):
        # Use the latest multi-year period in the table headers that ends before the crisis.
        before = [period for period in periods if int(period.split("-")[1]) < int(CRISIS_YEARS[0])]
        found_periods.append(max(before, key=lambda period: int(period.split("-")[1])) if before else "2000-2007")
    if DURING_CRISIS.search(text) and not years:
        # "During the crisis" without a stated year means the crisis years.
        years += [year for year in CRISIS_YEARS if year not in years]
    after = AFTER_YEAR.search(text)
    if after and len(years) == 1 and not re.search(r"\b(?:19|20)\d{2}\s*(?:-|–|to|and)\s*(?:19|20)?\d{2}\b", text):
        start = int(after.group(1))
        years += [str(year) for year in range(start + 1, start + 1 + AFTER_SPAN) if str(year) not in years]
    periods = found_periods
    for period in periods:
        start, end = period.split("-")
        if len(end) == 2:
            period = f"{start}-{start[:2]}{end}"
        if period not in years:
            years.append(period)
    return years


def kind_for(doc_id, year, default="reported"):
    return "forecast" if year in FORECAST_YEARS.get(doc_id, set()) else default


def numbers(line):
    return re.findall(rf"(?<![\w.]){NUM}(?![\w.])", line)


def parse_year_columns(text, spec):
    lines = text.splitlines()[1:]
    header, start = [], 0
    for position, line in enumerate(lines):
        header += [clean(token).replace("–", "-").rstrip("*") for token in re.findall(r"\d{4}[–-]\d{4}|\b(?:19|20)\d{2}\*?", line)]
        if header and not numbers(re.sub(r"\d{4}[–-]\d{4}|\b(?:19|20)\d{2}\*?", "", line)):
            start = position + 1
            if any("-" not in column for column in header):
                break
    rows = []
    for line in lines[start:]:
        values = numbers(clean(line))
        label = re.split(rf"\s{NUM}", clean(line))[0].strip()
        if len(values) == len(header) and label:
            rows.append((label, [clean(value) for value in values]))
    facts = []
    for label, values in rows:
        if "entity" in spec:
            entity, variable = spec["entity"], (find_all(VARIABLES, label) or [None])[0]
        else:
            entity, variable = (find_all(ENTITIES, label) or [None])[0], spec["variable"]
        if not entity or not variable:
            continue
        for column, value in zip(header, values):
            facts.append((entity, variable, column, value, None))
    return facts


def parse_kind_columns(text, spec):
    facts, pending = [], ""
    for line in text.splitlines()[1:]:
        values = numbers(clean(line))
        label = re.split(rf"\s?{NUM}", clean(line))[0].strip()
        if len(values) == len(spec["columns"]):
            entity = (find_all(ENTITIES, f"{pending} {label}") or [None])[0]
            if entity:
                for (year, kind), value in zip(spec["columns"], values):
                    facts.append((entity, spec["variable"], year, clean(value), kind))
            pending = ""
        elif not values and not line.startswith("*"):
            pending = label
    return facts


def parse_bracketed(text, spec):
    lines = text.splitlines()
    years = []
    for line in lines[1:]:
        years = YEAR.findall(line)
        if len(years) >= 2 and not numbers(YEAR.sub("", line)):
            break
    facts, entity = [], None
    for line in lines:
        if line.lower().startswith(("source", "revision")):
            break
        groups = re.findall(rf"({NUM})(?:\s*\(({NUM})\))?", clean(line))
        label = re.split(rf"\s{NUM}", clean(line))[0]
        for candidate in spec["entities"]:
            if label.lower().startswith(candidate.lower()):
                entity, label = candidate, label[len(candidate):]
        variable = (find_all(VARIABLES, label) or [None])[0]
        if entity and variable and len(groups) == len(years):
            for year, (outturn, _forecast) in zip(years, groups):
                # Bracketed forecasts repeat Document 1, which is cited for them instead.
                facts.append((entity, variable, year, clean(outturn), "outturn"))
    return facts


def parse_year_rows(text, spec):
    facts = []
    for line in text.splitlines():
        match = re.match(rf"^((?:19|20)\d{{2}})\s+((?:{NUM}\s*)+)$", clean(line).strip())
        if not match:
            continue
        values = numbers(match.group(2))
        if len(values) == len(spec["variables"]):
            for variable, value in zip(spec["variables"], values):
                facts.append((spec["entity"], variable, match.group(1), clean(value), None))
    return facts


PARSERS = {"year_columns": parse_year_columns, "kind_columns": parse_kind_columns,
           "bracketed": parse_bracketed, "year_rows": parse_year_rows}
REVISION = re.compile(
    rf"([A-Z][\w.\s]{{2,60}}?) for ((?:19|20)\d{{2}}) has been revised from ({NUM})%.{{0,80}}?\bto ({NUM})%", re.S)
# Only exact decimal values tied to a year ("7.8% in 2012"); rounded prose such as "nearly 10%" is skipped.
TEXT_VALUE = re.compile(r"(?<![\d.])([-−]?\d+\.\d+)\s*%\s+in\s+((?:19|20)\d{2})")


class FactBase:
    def __init__(self, facts, trust, relations=(), estimates=()):
        self.facts = facts
        self.trust = trust
        self.relations = list(relations)
        self.estimates = list(estimates)
        self.periods = sorted({fact["year"] for fact in facts if "-" in fact["year"]})

    @classmethod
    def from_build(cls, build=BUILD, data=DATA):
        manifest = json.loads((data / "kb_manifest.json").read_text(encoding="utf-8"))
        trust = {item["doc_id"]: item["trust_level"] for item in manifest["documents"]}
        assets = [json.loads(line) for line in (build / "assets.jsonl").read_text(encoding="utf-8").splitlines() if line]
        chunks = [json.loads(line) for line in (build / "chunks.jsonl").read_text(encoding="utf-8").splitlines() if line]
        return cls(extract_facts(assets, chunks), trust, extract_relations(chunks), extract_estimates(assets))

    def latest_year(self, entity=None, variable=None):
        years = [int(fact["year"]) for fact in self.facts if fact["year"].isdigit()
                 and (entity is None or fact["entity"] == entity) and (variable is None or fact["variable"] == variable)]
        return max(years) if years else None

    def lookup(self, text):
        entities = find_all(ENTITIES, text)
        variables = find_all(VARIABLES, text)
        years = years_in(text, self.periods)
        if not variables and entities and ACTIVITY.search(text):
            variables = ["output growth"]
        for entity in list(entities):
            entities += [group for group in GROUPS.get(entity, []) if group not in entities]
        if not variables or not years:
            return [], entities, variables, years
        if not entities:
            owners = {fact["entity"] for fact in self.facts if fact["variable"] in variables}
            entities = sorted(owners) if len(owners) == 1 else []
        found = [fact for fact in self.facts
                 if fact["entity"] in entities and fact["variable"] in variables and fact["year"] in years]
        return found, entities, variables, years


def extract_facts(assets, chunks):
    facts = []

    def add(entity, variable, year, value, source, doc_id, page, label, kind):
        fact = {"entity": entity, "variable": variable, "year": year, "value": value, "source": source,
                "doc_id": doc_id, "page": page, "figure_id": label, "kind": kind}
        key = (entity, variable, year, value, doc_id, kind)
        if key not in {(f["entity"], f["variable"], f["year"], f["value"], f["doc_id"], f["kind"]) for f in facts}:
            facts.append(fact)

    by_id = {asset["item_id"]: asset for asset in assets if asset["trust_level"] != "low"}
    for item_id, spec in TABLES.items():
        asset = by_id.get(item_id)
        if not asset:
            continue
        for entity, variable, year, value, kind in PARSERS[spec["layout"]](asset["text"], spec):
            add(entity, variable, year, value, item_id, asset["doc_id"], asset["page"], asset["figure_id"],
                kind or kind_for(asset["doc_id"], year))

    for chunk in chunks:
        if chunk["trust_level"] == "low":
            continue
        text = " ".join(chunk["text"].split())
        source = f"{chunk['doc_id']}:p{chunk['page']}"
        for match in REVISION.finditer(text):
            entity = (find_all(ENTITIES, match.group(1)) or [None])[0]
            variable = (find_all(VARIABLES, match.group(1)) or [None])[0]
            if entity and variable:
                add(entity, variable, match.group(2), clean(match.group(4)), source, chunk["doc_id"],
                    chunk["page"], "", "revised")
        for match in TEXT_VALUE.finditer(text):
            # The quantity is named just before the number: take the nearest entity and variable.
            window = text[max(0, match.start() - 100):match.start()]
            window = re.split(r"(?<=[.!?])\s+", window)[-1]
            if "revised" in window:
                continue
            entity, variable = nearest(ENTITIES, window), nearest(VARIABLES, window)
            if entity and variable:
                add(entity, variable, match.group(2), clean(match.group(1)), source, chunk["doc_id"],
                    chunk["page"], "", kind_for(chunk["doc_id"], match.group(2)))
    return facts


def nearest(patterns, window):
    window = NOT_A_VARIABLE.sub(" ", window.lower())
    best, position = None, -1
    for name, pattern in patterns.items():
        for match in re.finditer(pattern, window):
            # Prefer the latest mention; on ties prefer the more specific (longer) match.
            if match.start() > position or (match.start() == position and best and len(name) > len(best)):
                best, position = name, match.start()
    return best


SLOPE = re.compile(rf"\bslope of (?:the line is|about)\s*({NUM})", re.I)
THRESHOLD = re.compile(rf"\bgrowth (?:rate )?of (?:about|roughly|around)?\s*({NUM})\s*%\s*(?:is needed )?to keep unemployment constant", re.I)


def extract_relations(chunks):
    """Linear relations a trusted text states in words: a slope and the growth that keeps a variable constant.

    Change in unemployment = slope x (growth - threshold). The first trusted source stating both is used.
    """
    relations = []
    by_doc = {}
    for chunk in chunks:
        if chunk["trust_level"] == "low":
            continue
        text = " ".join(chunk["text"].split())
        slot = by_doc.setdefault(chunk["doc_id"], {"pages": []})
        for pattern, key in ((SLOPE, "slope"), (THRESHOLD, "threshold")):
            match = pattern.search(text)
            if match and key not in slot:
                slot[key] = float(clean(match.group(1)))
                slot["pages"].append(chunk["page"])
    for doc_id, slot in by_doc.items():
        if "slope" in slot and "threshold" in slot:
            relations.append({
                "name": "Okun's law", "doc_id": doc_id, "slope": slot["slope"], "threshold": slot["threshold"],
                "sources": [f"{doc_id}:p{page}" for page in dict.fromkeys(slot["pages"])],
            })
    return relations


def extract_estimates(assets):
    """Rows of a trusted estimates table: sample, slope, intercept and the growth that keeps unemployment constant.

    Recognised by its column headers, not by label, so any table laid out this way is read.
    """
    estimates = []
    for asset in assets:
        if asset["trust_level"] == "low" or asset["content_type"] != "table":
            continue
        text = " ".join(asset["text"].split())
        if not re.search(r"\bslope\b", text, re.I) or not re.search(r"\bunemployment constant\b", text, re.I):
            continue
        for match in re.finditer(rf"([A-Z][A-Za-z ]+?),\s*((?:19|20)\d{{2}}\s*[-–]\s*(?:19|20)\d{{2}})\s+({NUM})\s+({NUM})\s+({NUM})",
                                 text):
            sample, years, slope, intercept, needed = match.groups()
            sample = re.sub(r"^.*\bconstant \(%\)\s*", "", sample)
            estimates.append({"sample": sample.strip(), "years": re.sub(r"\s*[-–]\s*", "-", years),
                              "slope": float(clean(slope)), "intercept": float(clean(intercept)),
                              "needed": float(clean(needed)), "source": asset["item_id"],
                              "doc_id": asset["doc_id"], "figure_id": asset["figure_id"], "page": asset["page"]})
    return estimates


GROWTH_WORDS = re.compile(r"\b(?:grow\w*|growth|expan\w*)\b", re.I)
JOB_WORDS = re.compile(r"\bunemploy\w*|\bout of work\b|\bjobless\w*|\bjobs?\b", re.I)


def estimate_answer(base, text):
    """A general question linking growth and unemployment (no year, no named figure) answered from the estimates."""
    if not base.estimates or not GROWTH_WORDS.search(text) or not JOB_WORDS.search(text):
        return None
    if YEAR.search(text) or re.search(r"\b(?:figure|fig\.?|table)\s", text, re.I):
        return None
    places = find_all(ENTITIES, text)
    rows = [row for row in base.estimates if not places or any(place.split()[0].lower() in row["sample"].lower() for place in places)]
    if not rows:
        return None
    first = rows[0]
    parts = [f"{row['sample']} {row['years']}: slope {row['slope']:g} pp per 1% growth, growth needed to keep "
             f"unemployment constant {row['needed']:g}%" for row in rows[:2]]
    opening = "Not always. " if re.search(r"\balways\b|\bnecessarily\b|\bguarantee\w*\b", text, re.I) else ""
    answer = (f"{opening}The Okun's law estimates show faster growth lowers unemployment only when growth exceeds a "
              f"threshold: {'; '.join(parts)} ({first['source']}). Each extra percentage point of growth lowers "
              f"unemployment by about {abs(first['slope']):g} points, but growth below about {first['needed']:g}% "
              f"still lets unemployment rise.")
    return {"answer": answer, "status": "answered", "citations": [first["source"]], "figure_references": [first["figure_id"]]}


RELATION_QUESTION = re.compile(r"\bokun\b|\bpredict\w*\b.{0,80}\bunemploy|\bunemploy\w*\b.{0,80}\bpredict", re.I)


def relation_lines(base, text, found):
    """Apply a stated relation in code when the question asks for a prediction from it."""
    if not base.relations or not RELATION_QUESTION.search(text):
        return [], []
    document = re.search(r"\bdoc(?:ument)?\s*([1-3])\b|\b(textbook)\b|\b(briefing)\b", text, re.I)
    preferred = None
    if document:
        preferred = f"DOC{document.group(1)}" if document.group(1) else ("DOC1" if document.group(2) else "DOC3")
    relation = next((item for item in base.relations if item["doc_id"] == preferred), base.relations[0])
    resolved = current_values(found, base.trust)
    lines, used = [], []
    for (entity, variable, year), info in resolved.items():
        if variable != "output growth" or not year.isdigit():
            continue
        growth = float(info["current"]["value"])
        predicted = relation["slope"] * (growth - relation["threshold"])
        lines.append(f"- {relation['name']} as stated in {relation['doc_id']} ({', '.join(relation['sources'])}): "
                     f"change in unemployment = {relation['slope']:g} x (growth - {relation['threshold']:g}). "
                     f"With {entity} growth of {growth:g}% in {year}: {relation['slope']:g} x ({growth:g} - {relation['threshold']:g}) "
                     f"= {fmt(predicted)} percentage points predicted.")
        used.append(info["current"])
        now = resolved.get((entity, "unemployment rate", year))
        before = [fact for fact in base.facts if fact["entity"] == entity and fact["variable"] == "unemployment rate"
                  and fact["year"] == str(int(year) - 1)]
        if now and before:
            previous = resolve(before, base.trust)["current"]
            actual = float(now["current"]["value"]) - float(previous["value"])
            lines.append(f"  Actual: {entity} unemployment went from {previous['value']} in {int(year) - 1} to "
                         f"{now['current']['value']} in {year}, a change of {fmt(actual)} percentage points "
                         f"({previous['source']}, {now['current']['source']}).")
            used += [previous, now["current"]]
    return lines, used


PROVENANCE = re.compile(r"\b(?:is|are|was|were) (?:that|this|it|these|those|the [\w-]+ (?:figure|value|number|rate|data point))\b.{0,40}"
                        r"\b(?:in|from|reported in|part of|found in) (?:your|the) (?:documents?|pdfs?|knowledge base|sources?)\b"
                        r"|\bwhere (?:did|does) (?:that|this|it|the [\w-]+ (?:figure|value|number)) come from\b"
                        r"|\b(?:do|does) (?:your|the) (?:documents?|pdfs?|sources?) (?:contain|include|report|mention|have)\b", re.I)


def provenance_note(base, text, user_values):
    """For 'is that value in your documents' questions, decide from the tables whether any document reports it."""
    if not PROVENANCE.search(text):
        return ""
    target = " ".join([*user_values, text])
    entities, variables = find_all(ENTITIES, target), find_all(VARIABLES, target)
    years = [year for year in years_in(target) if year.isdigit()]
    if not (entities and variables and years):
        return ""
    lines = []
    for entity in entities:
        for variable in variables:
            for year in years:
                reported = [fact for fact in base.facts if (fact["entity"], fact["variable"], fact["year"]) == (entity, variable, year)]
                if reported:
                    sources = ", ".join(dict.fromkeys(fact["source"] for fact in reported))
                    lines.append(f"- PROVENANCE: {entity} {variable} for {year} IS reported in the documents ({sources}).")
                else:
                    latest = base.latest_year(entity, variable)
                    lines.append(f"- PROVENANCE: no trusted document reports {entity} {variable} for {year}"
                                 f"{f'; the documents end in {latest}' if latest else ''}. A value for it can only have "
                                 f"come from the user in this conversation, so say the documents do not contain it.")
    return "\n".join(lines[:4])


def resolve(group, trust):
    """Decide the current value of one quantity and how the other values relate to it."""
    revised = [fact for fact in group if fact["kind"] == "revised"]
    actual = [fact for fact in group if fact["kind"] in {"reported", "outturn"}]
    forecasts = [fact for fact in group if fact["kind"] == "forecast"]
    if revised:
        current = revised[-1]
        replaced = unique_values([fact for fact in actual + forecasts if fact["value"] != current["value"]], current)
        return {"current": current, "replaced": replaced, "relation": "revised", "conflict": []}
    if actual:
        ranked = sorted(actual, key=lambda fact: (-TRUST_RANK[trust.get(fact["doc_id"], "low")], fact["kind"] != "outturn"))
        current = ranked[0]
        others = [fact for fact in actual if fact["doc_id"] != current["doc_id"]
                  and abs(float(fact["value"]) - float(current["value"])) > 0.05]
        replaced = unique_values([fact for fact in forecasts if fact["value"] != current["value"]], current)
        relation = "conflict" if others else ("outturn" if replaced else "single")
        return {"current": current, "replaced": replaced, "relation": relation, "conflict": others}
    return {"current": forecasts[0], "replaced": [], "relation": "forecast_only", "conflict": []}


def unique_values(facts, current):
    """One entry per replaced value, preferring the document that also holds the current value."""
    chosen = {}
    for fact in sorted(facts, key=lambda fact: fact["doc_id"] != current["doc_id"]):
        chosen.setdefault(fact["value"], fact)
    return list(chosen.values())


def describe(fact, trust):
    unit = UNITS.get(fact["variable"], "%")
    return f"{fact['value']}{'' if unit == '%' else ' '}{unit} ({fact['source']}, {trust.get(fact['doc_id'], 'unknown')} trust)"


def groups_of(found):
    groups = {}
    for fact in found:
        groups.setdefault((fact["entity"], fact["variable"], fact["year"]), []).append(fact)
    return groups


def explicit_years(text):
    """Years the question names itself, before any period or "after YEAR" expansion."""
    return set(YEAR.findall(VINTAGE.sub(" ", text or "")))


def fact_notes(found, trust, asked_years=None):
    lines = []
    for (entity, variable, year), group in groups_of(found).items():
        info = resolve(group, trust)
        current = info["current"]
        name = f"{entity}, {variable}, {year}"
        if info["relation"] == "conflict" and asked_years and year not in asked_years:
            # A year pulled in to show the path after a named year, not the quantity being asked about.
            # Telling the model "status conflict" here turns the whole answer into a dispute over a year
            # the question never mentioned, so report the preferred value and note the difference quietly.
            other = info["conflict"][0]
            lines.append(f"- {name}: {describe(current, trust)}; {other['source']} gives {other['value']}%, "
                         f"but this year is not what the question asks about, so keep the status of the asked year.")
            continue
        if info["relation"] == "revised":
            old = "; ".join(describe(fact, trust) for fact in info["replaced"])
            lines.append(f"- {name}: REVISED. Use {describe(current, trust)}. It replaces {old}; mention the replaced value. Status answered.")
        elif info["relation"] == "conflict":
            other = "; ".join(describe(fact, trust) for fact in info["conflict"])
            lines.append(f"- {name}: CONFLICT, no revision note. {describe(current, trust)} versus {other}. "
                         f"Give both values, prefer {current['value']} from the higher-trust source, status conflict.")
            if info["replaced"]:
                lines.append(f"  The fall-2011 forecast {describe(info['replaced'][0], trust)} is superseded.")
        elif info["relation"] == "outturn":
            old = "; ".join(describe(fact, trust) for fact in info["replaced"])
            lines.append(f"- {name}: outturn {describe(current, trust)} replaces the forecast {old}; mention the forecast.")
        elif info["relation"] == "forecast_only":
            lines.append(f"- {name}: only a forecast is reported, {describe(current, trust)}.")
        else:
            lines.append(f"- {name}: {describe(current, trust)}.")
    return lines


def absent_notes(found, entities, variables, years, text):
    present = {(fact["entity"], fact["variable"], fact["year"]) for fact in found}
    lines = []
    for entity in entities:
        for variable in variables:
            for year in years:
                if "-" not in year and (entity, variable, year) not in present:
                    lines.append(f"- No document table reports {entity} {variable} for {year}.")
    places = sorted(set(re.findall(OTHER_PLACES, text.lower())))
    for place in places:
        for variable in variables:
            lines.append(f"- No document table reports {place.title()} {variable}"
                         f"{' for ' + ', '.join(y for y in years if '-' not in y) if years else ''}.")
    if lines:
        lines.append("  Answer a missing value only if a figure or text states it explicitly for that place and year; "
                     "otherwise use status not_found and do not borrow a nearby value.")
    return lines[:8]


def fmt(value):
    return f"{value:+.1f}".replace("+-", "-") if value else "0.0"


def current_values(found, trust):
    return {key: resolve(group, trust) for key, group in groups_of(found).items()}


def fact_sentences(resolved, limit=3):
    """Plain sentences for resolved quantities: the value, what it replaces, and any conflicting source.

    Shared by the no-model fallback and by the enrichment of answers that state too few facts.
    """
    parts, used = [], []
    for (entity, variable, year), info in list(resolved.items())[:limit]:
        current = info["current"]
        unit = UNITS.get(variable, "%")
        text = (f"{entity} {variable} in {year} was "
                f"{current['value']}{'' if unit == '%' else ' '}{unit} ({current['source']})")
        if info["relation"] == "revised" and info["replaced"]:
            text += f", revised from {info['replaced'][0]['value']}%"
        elif info["relation"] == "outturn" and info["replaced"]:
            text += f", replacing the fall-2011 forecast of {info['replaced'][0]['value']}%"
        elif info["relation"] == "forecast_only":
            text += " (a fall-2011 forecast)"
        elif info["relation"] == "conflict" and info["conflict"]:
            other = info["conflict"][0]
            text += (f"; {other['source']} reports {other['value']}% instead, and the higher-trust "
                     f"value is preferred")
        parts.append(text)
        used += [current, *info["replaced"], *info["conflict"]]
    return parts, used


def absence_answer(base, text):
    """A not_found answer that names what was asked for and what the documents do cover instead.

    "Not found" on its own states none of the facts such an answer is expected to contain.
    """
    _, entities, variables, years = base.lookup(text)
    places = sorted({place.title() for place in re.findall(OTHER_PLACES, text.lower())})
    subjects = places or entities
    if not subjects or not variables:
        return ""
    variable = variables[0]
    plain_years = [year for year in years if "-" not in year]
    covered = sorted({fact["entity"] for fact in base.facts if fact["variable"] == variable})
    asked = f"the {variable} for {', '.join(subjects)}"
    if plain_years:
        asked += f" in {', '.join(plain_years)}"
    sentence = f"The three documents do not report {asked}."
    if covered:
        sentence += f" For the {variable} they cover only {', '.join(covered)}."
    latest = base.latest_year(variable=variable)
    if latest:
        sentence += f" Their figures for it end in {latest}."
    return sentence


def calculations(found, trust, text, user_values=()):
    """Differences the question is likely to need, computed in code so the model does not."""
    lines = []
    resolved = current_values(found, trust)
    series = {}
    for (entity, variable, year), info in resolved.items():
        if "-" not in year:
            series.setdefault((entity, variable), []).append((year, float(info["current"]["value"]), info))
    for (entity, variable), points in series.items():
        points.sort()
        for (y1, v1, _), (y2, v2, _) in zip(points, points[1:]):
            direction = "rose" if v2 > v1 else "fell" if v2 < v1 else "was unchanged"
            lines.append(f"- {entity} {variable} {direction} from {v1:g} in {y1} to {v2:g} in {y2}: "
                         f"change {fmt(v2 - v1)} percentage points.")
    for (entity, variable, year), info in resolved.items():
        for old in info["replaced"]:
            gap = float(info["current"]["value"]) - float(old["value"])
            label = "revision" if info["relation"] == "revised" else "forecast error (outturn minus forecast)"
            lines.append(f"- {entity} {variable} {year} {label}: {info['current']['value']} - {old['value']} = {fmt(gap)} percentage points.")
        for other in info["conflict"]:
            gap = float(other["value"]) - float(info["current"]["value"])
            lines.append(f"- {entity} {variable} {year} gap between sources: {other['value']} - {info['current']['value']} = {fmt(gap)} points.")
    same_period = {}
    for (entity, variable, year), info in resolved.items():
        same_period.setdefault((variable, year), []).append((entity, float(info["current"]["value"])))
    for (variable, year), members in same_period.items():
        for (e1, v1), (e2, v2) in zip(members, members[1:]):
            # State which side is larger. Without it the model has to infer the direction from a signed
            # difference and sometimes reverses it when the values are negative.
            relation = "higher than" if v1 > v2 else "lower than" if v1 < v2 else "equal to"
            lines.append(f"- {variable} {year}: {e1} {v1:g} vs {e2} {v2:g}; {e1} is {relation} {e2} "
                         f"by {abs(v1 - v2):.1f} percentage points.")
    if {"federal revenues", "federal spending"} <= variables_of(found):
        by_year = {}
        for (entity, variable, year), info in resolved.items():
            by_year.setdefault(year, {})[variable] = float(info["current"]["value"])
        for year, pair in by_year.items():
            if "federal revenues" in pair and "federal spending" in pair:
                gap = pair["federal spending"] - pair["federal revenues"]
                lines.append(f"- {year}: spending {pair['federal spending']:g} minus revenues {pair['federal revenues']:g} = {fmt(gap)} points of GDP.")
    user_lines = []
    for value_text in user_values:
        user_lines += user_value_lines(value_text, resolved, text)
    # The user-value comparison is what an override question asks, so it leads the list.
    return list(dict.fromkeys(user_lines + lines))[:14]


NEGATIVE_BEFORE = re.compile(r"\b(?:fell|fall(?:s|en)?|declin\w*|contract\w*|shr[iau]nk\w*|drop\w*|decreas\w*|down)\b(?:\s+by)?\s*$", re.I)


def parse_user_value(value_text):
    """(value, entity, variable, year) for the last percentage a user supplied, or None."""
    match = None
    for match in re.finditer(rf"({NUM})\s*%", value_text):
        pass
    if not match:
        return None
    before = value_text[:match.start()]
    assumed = float(clean(match.group(1)))
    if assumed > 0 and NEGATIVE_BEFORE.search(before):
        assumed = -assumed
    years = YEAR.findall(value_text[:match.end() + 20])
    return assumed, nearest(ENTITIES, before), nearest(VARIABLES, before), (years[-1] if years else None)


def user_comparisons(base, question, user_values):
    """The comparison a question about a user-supplied value asks for, computed in code.

    Returns one dict per user value: the assumption, the compared document quantity the question names
    (or every same-variable quantity when it names none), and what the documents report for the assumed
    quantity itself.
    """
    results = []
    for value_text in user_values:
        parsed = parse_user_value(value_text)
        if not parsed or not parsed[2]:
            continue
        assumed, entity, variable, year = parsed
        text = f"{question} {value_text}"
        found = base.lookup(text)[0]
        found += [fact for fact in base.facts if (fact["entity"], fact["variable"], fact["year"]) == (entity, variable, year)
                  and fact not in found]
        resolved = current_values(found, base.trust)
        asked = set(find_all(ENTITIES, question)) - {entity}
        own = resolved.get((entity, variable, year))
        compared = [((e, v, y), info) for (e, v, y), info in resolved.items()
                    if v == variable and (e, v, y) != (entity, variable, year) and (e in asked or not asked)]
        results.append({"assumed": assumed, "entity": entity, "variable": variable, "year": year,
                        "own": own, "compared": compared})
    return results


def comparison_sentence(comparison):
    """Plain sentence stating the computed comparison, the document value and the session-only scope."""
    assumed, entity, variable, year = (comparison[key] for key in ("assumed", "entity", "variable", "year"))
    parts = [f"Under your assumption for this conversation only ({entity or 'the'} {variable} {year or ''} = {assumed:g}%)"]
    facts_used = []
    for (e, v, y), info in comparison["compared"][:2]:
        document = float(info["current"]["value"])
        gap = assumed - document
        word = "higher than" if gap > 0 else "lower than" if gap < 0 else "equal to"
        parts.append(f"it is {abs(gap):.1f} percentage points {word} {e} {v} in {y} ({document:g}%)")
        facts_used.append(info["current"])
    sentence = ", ".join(parts) + "."
    if comparison["own"]:
        own = comparison["own"]["current"]
        sentence += f" The documents report {own['value']}% for {entity} {variable} in {year} ({own['source']})"
        if comparison["compared"]:
            (_, info) = comparison["compared"][0]
            gap = float(own["value"]) - float(info["current"]["value"])
            sentence += f", which is {abs(gap):.1f} points {'above' if gap > 0 else 'below' if gap < 0 else 'equal to'} that comparison"
        sentence += "."
        facts_used.append(own)
    elif year:
        sentence += f" The documents do not report {entity} {variable} for {year}."
    sentence += " The knowledge base is unchanged."
    return sentence, facts_used


def user_value_lines(value_text, resolved, question=""):
    """Place a user-supplied value next to the document values it should be compared with.

    The comparison the current question asks for (a group or place it names) comes first, then the
    document value for the user's own quantity; other comparisons are marked as background.
    """
    parsed = parse_user_value(value_text)
    if not parsed:
        return []
    assumed, entity, variable, year = parsed
    asked = set(find_all(ENTITIES, question)) - {entity}
    head = [f"- User-supplied value for this conversation: {entity or 'unspecified'} {variable or ''} {year or ''} = {assumed:g}."]
    primary, own, background = [], [], []
    for (e, v, y), info in resolved.items():
        document = float(info["current"]["value"])
        if (e, v, y) == (entity, variable, year):
            own.append(f"  The documents themselves report {document:g} for that quantity ({info['current']['source']}); "
                       f"user value minus document value = {fmt(assumed - document)} points.")
        elif v == variable:
            relation = "higher" if assumed > document else "lower" if assumed < document else "equal"
            line = (f"user value {assumed:g} vs {e} {v} {y} = {document:g} ({info['current']['source']}): "
                    f"difference {fmt(assumed - document)} points, so the user value is {relation}.")
            (primary if e in asked or not asked else background).append(line)
    lines = head + [f"  ANSWER THIS COMPARISON: {line}" for line in primary] + own
    lines += [f"  Background only: {line}" for line in background]
    return lines


def variables_of(found):
    return {fact["variable"] for fact in found}


RISE = re.compile(r"\b(?:ris(?:e|en|ing)|rose|increas\w*|(?:go|goes|went|gone) up|grew|jump\w*|soar\w*|climb\w*|high(?:er)?|surg\w*|spik\w*)\b", re.I)
FALL = re.compile(r"\b(?:fall(?:en|ing)?|fell|declin\w*|decreas\w*|(?:go|goes|went|gone) down|drop\w*|shr[iau]nk\w*|contract\w*|negative|lower|recession|deflation)\b", re.I)
WHY = re.compile(r"^\s*(?:why|how come|what caused|what made|explain why)\b", re.I)


def premise_note(found, trust, text, asked_years=None):
    """Check the direction a 'why' question takes for granted against the documents."""
    if not WHY.search(text) or re.search(r"\bthan\b", text, re.I):
        return []
    rising, falling = bool(RISE.search(text)), bool(FALL.search(text))
    if rising == falling:
        return []
    resolved = current_values(found, trust)
    notes = []
    for (entity, variable, year), info in resolved.items():
        if asked_years is not None and year not in asked_years:
            continue
        value = float(info["current"]["value"])
        previous = resolved.get((entity, variable, str(int(year) - 1))) if year.isdigit() else None
        if variable == "output growth" and falling and value > 0:
            notes.append(f"- PREMISE CHECK: the question assumes {entity} output fell in {year}, but the documents report "
                         f"growth of {value:g}% ({info['current']['source']}). Use status false_premise and correct it.")
        elif variable in {"inflation rate", "output growth"} and rising and value < 0:
            notes.append(f"- PREMISE CHECK: the question assumes a rise, but {entity} {variable} in {year} was {value:g}% "
                         f"({info['current']['source']}). Use status false_premise and correct it.")
        elif previous:
            change = value - float(previous["current"]["value"])
            if (rising and change < 0) or (falling and change > 0):
                notes.append(f"- PREMISE CHECK: the question assumes {entity} {variable} {'rose' if rising else 'fell'} in {year}, "
                             f"but it {'fell' if change < 0 else 'rose'} from {previous['current']['value']} to {value:g} "
                             f"({info['current']['source']}). Use status false_premise and correct it.")
    return notes


CHANGE = re.compile(r"\b(?:chang\w*|ris(?:e|en)|rose|fell|fall|increas\w*|decreas\w*|(?:go|goes|went) (?:up|down)|predict\w*|actually happened)\b", re.I)


def needs_previous_year(found, text):
    """Year-on-year questions about a level (not a growth rate) need the year before as well."""
    return bool((WHY.search(text) and (RISE.search(text) or FALL.search(text))) or CHANGE.search(text))


def evidence_for(found):
    """Citations and table labels that support the matched facts."""
    citations, labels = [], []
    for fact in found:
        citations.append(fact["source"])
        if fact["figure_id"]:
            labels.append(fact["figure_id"])
    return list(dict.fromkeys(citations)), list(dict.fromkeys(labels))


DOC_NAMES = {
    "DOC1": r"(?:doc(?:ument)?\s*1|(?:the )?textbook|blanchard|the book)",
    "DOC2": r"(?:doc(?:ument)?\s*2|(?:the )?supplement(?: a)?)",
    "DOC3": r"(?:doc(?:ument)?\s*3|(?:the )?briefing(?: b)?)",
}


def named_document(text):
    """The single document a question asks about, if it asks what that document itself reports."""
    for doc_id, name in DOC_NAMES.items():
        if re.search(rf"\b{name}\s+itself\b|\bwhat (?:does|did) {name}\s+(?:report|say|give|show|state)"
                     rf"|^\s*according to {name}\b", text, re.I):
            return doc_id
    return None


def build_notes(base, text, user_values=(), only_labels=None):
    """Prompt notes for the quantities a question asks about.

    When the question names figures or tables, only facts from those named tables are used,
    so table values never compete with the chart the question points to. When it asks what one
    document itself reports, only that document's values are used.
    """
    found, entities, variables, years = base.lookup(text)
    if RELATION_QUESTION.search(text):
        # Applying Okun-type relations also needs unemployment for the same years.
        variables = list(dict.fromkeys([*variables, "output growth", "unemployment rate"]))
        found += [fact for fact in base.facts if fact["entity"] in entities and fact["variable"] in variables
                  and fact["year"] in years and fact not in found]
    if needs_previous_year(found, text):
        extra = [str(int(y) - 1) for y in years if y.isdigit() and str(int(y) - 1) not in years]
        found += [fact for fact in base.facts if fact["entity"] in entities and fact["variable"] in variables
                  and fact["variable"] != "output growth" and fact["year"] in extra and fact not in found]
    document = named_document(text)
    if document:
        found = [fact for fact in found if fact["doc_id"] == document]
        # The user asks what the document says, so temporary values are left out of the arithmetic.
        user_values = ()
    if only_labels is not None:
        found = [fact for fact in found if fact["figure_id"] in only_labels]
        if not found:
            return "", []
    sections = []
    provenance = provenance_note(base, text, user_values)
    if provenance:
        sections.append(provenance)
    relation, relation_facts = relation_lines(base, text, found)
    if relation:
        sections.append("Stated relation applied in code (use these numbers):\n" + "\n".join(relation))
        found = found + [fact for fact in relation_facts if fact not in found]
    values = fact_notes(found, base.trust, explicit_years(text))
    if values:
        sections.append("Values from the document tables (already checked for revisions, outturns and conflicts):\n" + "\n".join(values))
    missing = absent_notes(found, entities, variables, years, text)
    if missing:
        sections.append("Missing values:\n" + "\n".join(missing))
    maths = calculations(found, base.trust, text, user_values)
    if maths:
        sections.append("Computed with exact arithmetic (use these numbers, do not recompute):\n" + "\n".join(maths))
    premise = premise_note(found, base.trust, text, asked_years=set(years))
    if premise:
        sections.append("\n".join(premise))
    return "\n\n".join(sections), found
