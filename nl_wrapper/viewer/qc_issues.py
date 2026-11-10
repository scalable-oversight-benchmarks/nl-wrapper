# ruff: noqa: E501 — embedded CSS/JS and long table rows
"""The QC issues the viewer lists, from a run's qc_report.json (`issues`)
or an outsider's issues file (`issues_from_file`), and the beliefs panel."""
import json
import re

from .. import catalogue
from .. import issues as issues_file

#: every kind of issue the QC report's `final` section can list: (title, what
#: the check asks) — nl_wrapper.catalogue. Kinds missing here (older
#: reports) show under their key.
ISSUE_KINDS = catalogue.viewer_kinds()


#: an issue's status: (label, meaning) — the order the panel lists them in.
#: "unresolved" is the issues file's own status, worded as it is there
#: (`issues.STATUSES`); a confirmed flag of a check that never repairs is
#: unresolved too, its card saying why it is open (`issues.WHY_OPEN`). The
#: other two are this viewer's alone: the issues file lists neither.
ISSUE_STATUS = {
    "unresolved": ("unresolved", issues_file.STATUSES["unresolved"]),
    "unconfirmed": ("unconfirmed", "Flagged by one judgment and not confirmed by the next: "
                                   "not an issue. The issues file only counts it."),
    "error": ("judge error", "The judge call failed, so the item went unjudged: not an "
                             "issue. The run's report lists it."),
}


def _why_never_repaired(key, f):
    """Why a confirmed flag of a check that never repairs is open, in the
    issues file's words."""
    why = ("measure_only" if f.get("measure_only") else
           "premise_only" if key == "premise_gate" else "advisory_only")
    return issues_file.WHY_OPEN[why]


#: how a judged check confirms a flag (qc.majority), for the legend
CONFIRM_RULE = ("How a judged check confirms a flag: one judgment; if it flags, a second; "
                "if both flag, it is confirmed; if they split, a third decides. Confirmed "
                "means 2 of 2 or 2 of 3 judgments flagged it; unconfirmed, 1 of 3. "
                "The zero-call screens (duplicate claims, band words …) are rule-based: "
                "what they find is unresolved.")


# record fields that name graph items, at any depth
_ID_KEYS = ("node", "nodes", "source", "target", "gate", "whole", "part", "parts",
            "other", "pair", "offending", "weaker", "stronger", "beyond_claim",
            "same_as", "carrier_in")


_EVIDENCE_KINDS = catalogue.EVIDENCE_CHECKS


# record fields the card shows elsewhere (its head, tag and item links) or
# that carry no information for a reader
_SKIP = {"check", "confirmed", "advisory", "measure_only", "note", "kind", "level",
         "node", "nodes", "source", "target", "gate", "whole", "strands"}


_LABELS = {"texts": "claims", "offending_texts": "claims", "offending": "coupled causes",
           "screen_carrier": "the screen's carrier", "held": "causes held known",
           "unknown": "left unknown", "carrier_in": "carrier lies in"}


# zero-call checks that only ever warn: never listed as clean
_WARNINGS_ONLY = {"entity_names", "prose_warnings"}


def _measuring():
    """The judged checks that never repair, as report keys, and the
    pipeline's order of every check (nl_wrapper.catalogue)."""
    return catalogue.NEVER_REPAIRED, list(catalogue.ORDER)


def _ids_in(f):
    """Every id a record names under `_ID_KEYS`, at any depth, in order."""
    out = []

    def walk(x, key=None):
        if isinstance(x, dict):
            for k, v in x.items():
                walk(v, k)
        elif isinstance(x, list):
            for v in x:
                walk(v, key)
        elif isinstance(x, str) and key in _ID_KEYS and x not in out:
            out.append(x)
    walk(f)
    return out


def _fmt(v):
    return f"{v:.3g}" if isinstance(v, float) else str(v)


def _flat(x):
    if isinstance(x, dict):
        return "\n".join(f"{k.replace('_', ' ')}: {_flat(v)}" for k, v in x.items()
                         if v not in (None, "", [], {}) and v is not False)
    if isinstance(x, list):
        return ", ".join(_flat(v) for v in x)
    return _fmt(x)


def _rows(f):
    """[label, text] rows for a record's details: every field the card's
    head does not already show."""
    rows, nums = [], []
    for k, v in f.items():
        if k in _SKIP or v in (None, "", [], {}) or v is False:
            continue
        if k in ("links", "carriers") and f.get("note"):    # the note spells them out
            continue
        lab = _LABELS.get(k, k.replace("_", " "))
        if v is True:
            nums.append(lab)
        elif isinstance(v, (int, float)):
            nums.append(f"{lab} {_fmt(v)}")
        elif isinstance(v, str):
            rows.append([lab, v])
        elif isinstance(v, dict):
            rows.append([lab, _flat(v)])
        elif all(not isinstance(x, (dict, list)) for x in v):
            rows.append([lab, ", ".join(map(_fmt, v))])
        else:
            rows.append([lab, "\n\n".join(_flat(x) for x in v)])
    if nums:
        rows.append(["also", " · ".join(nums)])
    return rows


def _cap(s, ids):
    """Each line of `s` starting with a capital — unless it starts with an
    item id, which keeps its own case."""
    def one(line):
        tok = re.match(r"[^\s:,;()]+", line)
        if not line[:1].islower() or (tok and tok.group(0) in ids):
            return line
        return line[0].upper() + line[1:]
    return "\n".join(one(x) for x in str(s).split("\n"))


def _head(kind, f):
    """One line saying what was found."""
    if isinstance(f, str):
        return catalogue.bare_note(kind)
    if f.get("screen_carrier") and not f.get("confirmed"):
        # an unconfirmed screen flag: its note says only that it failed to
        # confirm; what the screen suspected is the substance
        return f"suspected shared fact (the screen's): {f['screen_carrier']}"
    if f.get("note"):
        return f["note"]
    if f.get("links"):
        return "; ".join(f"informs {x.get('other')}: {x.get('inference') or x.get('carrier') or ''}"
                         for x in f["links"])
    return f.get("carrier") or f.get("phrase") or f.get("error") or "flagged"


def issues(report, data):
    """The viewer's issue list from a QC report (`qc_report.json`): every
    record in its `final` section, grouped by kind in the pipeline's order
    of checks, each record with a status (ISSUE_STATUS), the viewer items it
    involves (`refs`: [viewer id, label], every claim it names included),
    a one-line head and its other fields as detail rows. None without a
    report."""
    # the pipeline's in-memory report may hold tuples and sets: read it as
    # qc_report.json does
    report = json.loads(json.dumps(report or {}, default=str))
    final = report.get("final")
    if not isinstance(final, dict):
        return None
    refs = _Refs(data)
    ids = {*data["nodes"], *data["edges"], *data["evidence"]}
    never, order = _measuring()
    coverage = final.get("coverage") or {}
    kinds = []
    for key in [*order, *(k for k in final if k not in order)]:
        cards = _cards(key, final.get(key), never, refs, ids)
        if cards is None:
            continue
        unjudged = _unjudged(key, coverage, cards, refs)
        if not cards and not unjudged and key in _WARNINGS_ONLY:
            continue
        title, desc = ISSUE_KINDS.get(key, (key.replace("_gate", "").replace("_", " ").capitalize(), ""))
        cards.sort(key=lambda c: list(ISSUE_STATUS).index(c["status"]))
        kinds.append({"key": key, "title": title, "desc": desc, "never_repaired": key in never,
                      "items": cards, "unjudged": unjudged})
    counts = {s: sum(c["status"] == s for k in kinds for c in k["items"]) for s in ISSUE_STATUS}
    return {"kinds": kinds, "counts": counts, "status": ISSUE_STATUS, "rule": CONFIRM_RULE}


class _Refs:
    """The viewer items one record involves: [viewer id, label] pairs."""

    def __init__(self, data):
        self.nodes = data["nodes"]
        self.edge_of = {(e["source"], e["target"]): k for k, e in data["edges"].items()}
        self.conj_of = {(c["source"], c["target"]): k for k, c in data["conj"].items()}
        self.gate_of = {(g["node"], g["source"], g["target"]): k
                        for k, g in data["gates"].items()}
        self.gate_on = {(g["node"], g["target"]): k for k, g in data["gates"].items()}
        self.ev_of = {nid: n["evidence"] for nid, n in self.nodes.items() if n.get("evidence")}

    def __call__(self, kind, f):
        out = []

        def add(vid, label):
            if vid and [vid, label] not in out:
                out.append([vid, label])

        def pair(s, t):
            if (s, t) in self.edge_of:
                add(f"edge:{self.edge_of[(s, t)]}", f"{s} → {t}")
            elif (s, t) in self.conj_of:
                add(f"conj:{self.conj_of[(s, t)]}", f"part {s} of {t}")
            elif (s, t) in self.gate_on:
                add(f"gate:{self.gate_on[(s, t)]}", f"gate {s} on → {t}")
        if isinstance(f, str):
            ids = f.split("->", 1)
            if len(ids) == 2:
                pair(*ids)
            ids_named = ids
        else:
            ids_named = self._record(kind, f, add, pair)
        for x in ids_named:
            if x.endswith("/evidence") and x[:-9] in self.ev_of:
                add(f"ev:{self.ev_of[x[:-9]]}", f"report on {x[:-9]}")
            elif x in self.nodes:
                add(f"node:{x}", x)
        return out

    def _record(self, kind, f, add, pair):
        """A record's own items (its link, gate, parts, report); returns
        every id it names."""
        s, t, g = f.get("source"), f.get("target"), f.get("gate")
        if g and (g, s, t) in self.gate_of:
            add(f"gate:{self.gate_of[(g, s, t)]}", f"gate {g} on {s} → {t}")
        elif s and t:
            pair(s, t)
        whole = f.get("whole")
        for p in [*(f.get("parts") or []), *(m.get("part") for m in f.get("misfits") or [])]:
            if isinstance(p, dict):
                p = p.get("part")
            if whole and p:
                pair(p, whole)
        if kind in _EVIDENCE_KINDS and f.get("node") in self.ev_of:
            add(f"ev:{self.ev_of[f['node']]}", f"report on {f['node']}")
        ids_named = _ids_in(f)
        if t and not s:          # an outcome's record: the links into it it names
            for x in ids_named:
                if (x, t) in self.edge_of:
                    pair(x, t)
        return ids_named


def _card(refs, ids, kind, f, status):
    """One record as the viewer shows it."""
    if not isinstance(f, dict):
        return {"status": status, "refs": refs(kind, f), "head": _cap(_head(kind, f), ids),
                "tag": None, "rows": []}
    tag, head = f.get("kind"), _head(kind, f)
    note = f.get("note")
    rows = _rows(f) + ([["verdict", note]] if note and note != head else [])
    return {"status": status, "refs": refs(kind, f), "head": _cap(head, ids),
            "tag": tag.replace("_", " ") if tag and tag != kind else None,
            "rows": [[k, _cap(v, ids)] for k, v in rows]}


def _cards(key, v, never, refs, ids):
    """The cards of one entry of `final`, or None when it lists no records."""
    if isinstance(v, list):
        return [_card(refs, ids, key, f, "unresolved") for f in v]
    if not (isinstance(v, dict) and key != "coverage" and any(
            s in v for s in ("remaining", "advisory", "gate_errors"))):
        return None
    cards = [_card(refs, ids, key, f, "unresolved") for f in v.get("remaining") or []]
    for f in v.get("advisory") or []:
        if f.get("measure_only") or (key in never and f.get("confirmed")):
            card = _card(refs, ids, key, f, "unresolved")
            card["rows"] = [*card["rows"], ["why open", _why_never_repaired(key, f)]]
            cards.append(card)
        else:
            cards.append(_card(refs, ids, key, f, "unconfirmed"))
    return cards + [_card(refs, ids, key, f, "error") for f in v.get("gate_errors") or []]


def _unjudged(key, coverage, cards, refs):
    """What carries no passing judgment on its final text (decoration's
    `uncovered`: a claim, a pair "a->b", or a strand pair "a->b->c/gate" —
    every claim named), less what an unresolved card already shows: the rest
    changed after its last judgment and went unchecked."""
    failing = [{r[0] for r in c["refs"]} for c in cards if c["status"] == "unresolved"]
    unjudged = []
    for u in (coverage.get(key) or {}).get("unjudged_final") or []:
        rs = refs(key, {"nodes": [x for x in re.split(r"->|/|\|", str(u)) if x in refs.nodes]})
        if not any({r[0] for r in rs} <= fl for fl in failing):
            unjudged.append({"key": str(u), "refs": rs})
    return unjudged


def issues_from_file(f, data):
    """The viewer's issue list from an outsider issues file (`nl_wrapper.
    issues`, final-issues.json) instead of the QC report: its kinds,
    statuses and issues as they stand, each item mapped to the viewer's
    click target."""
    edge_of = {(e["source"], e["target"]): k for k, e in data["edges"].items()}

    def ref(x):
        t, i = x.get("type"), x.get("id")
        if t == "claim":
            return [f"node:{i}", i]
        if t == "link":
            k = edge_of.get((x.get("source"), x.get("target")))
            return k and [f"edge:{k}", f"{x['source']} → {x['target']}"]
        if t == "gate":
            return [f"gate:{i}", f"gate {x.get('gate')} on {x.get('source')} → {x.get('target')}"]
        if t == "report":
            return [f"ev:{i}", f"report on {x.get('claim')}"]
        if t == "part":
            return [f"conj:{i}", f"part {x.get('part')} of {x.get('whole')}"]
        return None
    kinds = []
    # an issue's impact, by what it means (`issues.IMPACTS`)
    impact = {k: v.split(":")[0].lower() for k, v in (f.get("impacts") or {}).items()}
    for k, kd in f["kinds"].items():
        cards = [{"status": i["status"], "refs": [r for r in map(ref, i["items"]) if r],
                  "head": i["summary"], "tag": impact.get(i.get("impact")),
                  "rows": [[d["label"], d["text"]] for d in i.get("details") or []]
                  + ([["note", i["note"]]] if i.get("note") else [])}
                 for i in f["issues"] if i["kind"] == k]
        kinds.append({"key": k, "title": kd["title"], "desc": kd["description"],
                      "never_repaired": not kd.get("repaired", True), "items": cards,
                      "unjudged": []})
    return {"kinds": kinds,
            "counts": {s: f["counts"].get(s, 0) for s in f["statuses"]},
            "status": {s: (s.replace("_", " "), t) for s, t in f["statuses"].items()},
            "rule": "", "title": "Issues"}