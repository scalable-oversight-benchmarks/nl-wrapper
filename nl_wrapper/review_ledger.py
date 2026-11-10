"""The review's ledger of findings (D-175, a DRAFT beside `review_issues`:
not yet the source of the issues file).

Every finding any reading of the case made, in any round, as ONE record
per defect, tied to the texts it was read on. The issues file today is
built from the shipped round's readings alone, so a confirmed finding a
later reading did not repeat is lost, a finding its confirmers rejected is
only counted, and "fixed" means only that the next reading did not mention
it. The ledger keeps every record and says of each, in four closed fields:

- `impact`: how far it misleads (`IMPACT`);
- `agreement`: how the judgments on it stand (`AGREEMENT`: agreed,
  disputed, dismissed, …), with every judgment listed in `judgments`;
- `fix`: what the review did about it (`FIX`), with `fix_note`;
- `verified`: whether any reading or judgment of it was made on the SHIPPED
  text. A record whose texts an edit changed after its last reading is not
  verified: nothing has read the new text for it.

A reading applies to the shipped case when every text of the finding's
items is the same there (`_texts`), whichever round made it: a later
round's reading of an unchanged text counts, and an earlier round's
confirmed finding stays until its text changes.

`review_records` builds the review's records from the rounds' own records
(pure: no call); `section` puts a record in its part of the report."""
import json
import re

from . import review_issues as RI

IMPACT = {"critical": "Wrong direction or contradiction",
          "major": "Wrong strength or false connection",
          "minor": "Clarity only"}

AGREEMENT = {
    "agreed": "Independent judgments agree it is a defect: a check's judgments, the "
              "review's confirmation, or two separate readings.",
    "disputed": "The judgments disagree; each side's is listed.",
    "single": "One reading raised it and nothing judged it again (a review saved "
              "before every finding was confirmed, D-176).",
    "dismissed": "One reading raised it and both confirmers judged it no defect: one "
                 "judgment of three. Kept in the ledger, in no part of the report.",
    "rule": "Found by a rule-based screen, which needs no judgment.",
    "not_judged": "A judge call failed: the text was not judged.",
}

FIX = {
    "not_attempted": "No edit was tried.",
    "blocked": "An edit was proposed and refused before it was made.",
    "failed": "An edit was made and undone: a check on the new text failed.",
    "edited": "An edit was made and kept.",
}

#: the report's parts, in order: (key, title, what it holds)
SECTIONS = [
    ("unresolved", "Unresolved",
     "Judged a defect on the shipped text, and the judgments agree."),
    ("disputed", "Disputed",
     "Read on the shipped text; the judgments disagree."),
    ("single", "Single reading",
     "Raised by one reading of the shipped text and never judged again."),
    ("unverified", "Edited since, not re-checked",
     "Raised on an earlier text. An edit changed that text and nothing has "
     "judged the finding on the new one: it may be fixed or not."),
    ("not_judged", "Not judged", "A judge call failed, so the text carries no verdict."),
]


def section(rec):
    """The report part a record belongs to (`SECTIONS`); "dismissed" for a
    record in none."""
    if rec["agreement"] in ("not_judged", "dismissed"):
        return rec["agreement"]
    if not rec["verified"]:
        return "unverified"
    return {"disputed": "disputed", "single": "single"}.get(rec["agreement"], "unresolved")


def _norm_items(reader, items):
    """A finding's items in the issues file's spelling: links "a->b"
    (`review.legality.norm_item`), a report by its id ("n16-n16-ve", a link
    to its own report, is the report)."""
    from .review.legality import norm_item
    out = []
    for raw in items or []:
        it = norm_item(raw)
        m = re.fullmatch(r"(\w+)-(?:>)?(\w+-ve)", it)
        if m and m.group(2) in reader.claim_of_ev:
            it = m.group(2)
        elif "->" in it and it.split("->", 1)[1] in reader.claim_of_ev:
            it = it.split("->", 1)[1]
        if it not in out:
            out.append(it)
    return out


class _Version:
    """One state of the case: the document before the review (0) or after
    round k's edits (k), read as the issues file names its items."""

    def __init__(self, document):
        self.reader = RI.Reader(document)
        j = json.loads(document) if isinstance(document, str) else document
        self.credence = {v["id"]: v.get("description") or "" for v in j.get("variables") or []
                         if not v.get("evidence_for")}

    def items(self, f):
        its = _norm_items(self.reader, f.get("items"))
        return self.reader.item_list(its, (f.get("category") or "").lower())

    def texts(self, f):
        """{item id: its text here}: a claim with its starting-credence
        text, since a finding on a claim may be about either."""
        out = {}
        for x in self.items(f):
            t = x.get("text") or ""
            if x["type"] == "claim":
                t += "\n" + self.credence.get(x["id"], "")
            out[x["id"]] = t
        return out


def _plain_reason(why):
    why = " ".join(str(why or "").split())
    for pat, rep in RI._PLAIN:
        why = re.sub(pat, rep, why)
    return re.sub(r"^(unit failed|internal error):\s*", "", why)


def _attempt(rows, rnd, f):
    """What round `rnd` did about one finding, from its report rows (its
    action and any alternative tried): {round, fix, note}, the note in
    outsider words."""
    if not rows:
        return None
    done = [r for r in rows if r.get("status") == "committed"]
    last = (done or rows)[-1]
    why, out = " ".join(str(last.get("reason") or "").split()), last["outcome"]
    if done:
        fix, note = "edited", f"Edited in round {rnd}"
    elif "already rewritten this round" in why:
        fix, note = "blocked", (f"Put off in round {rnd}: another edit had already rewritten "
                                "one of its texts that round.")
    elif out == "refused" and why.startswith("permission"):
        grounds = re.match(r"permission refused \(([^)]*)\)", why)
        fix = "blocked"
        note = (f"Refused before it was made, in round {rnd}"
                + (f": {grounds.group(1)}." if grounds else ".")
                + (f" Suggested instead: {last['amendment']}" if last.get("amendment") else ""))
    elif out == "carry_over":
        fix, note = "failed", f"Made and undone in round {rnd}: {_plain_reason(why)}"
    elif " refused: " in why or out == "refused":
        fix = "blocked"
        note = f"Not allowed in round {rnd}: {_plain_reason(why.split(' refused: ', 1)[-1])}"
    elif out == "proposal":
        fix, note = "not_attempted", ("Proposed as a change to the graph's structure, which "
                                      "the review never carries out.")
    elif why.startswith("not confirmed"):
        fix, note = "not_attempted", (f"No edit in round {rnd}: the review's confirmers "
                                      "judged it no defect.")
    else:
        said = " ".join(str(((f.get("action") or {}).get("rationale")) or "").split())
        fix = "not_attempted"
        note = (f"No edit in round {rnd}: the reviewer recorded it"
                + (f" ({why})." if why else ".") + (f" Its reason: {said}" if said else ""))
    return {"round": rnd, "fix": fix, "action": last.get("action"), "note": note}


def _sightings(versions, rounds, cold_confs):
    """Every reading's findings, in order: (finding, the version it was
    read on, the reading, its reference, its confirmation or None, what the
    round did about it). A round after the first takes the cold reading
    made after the previous round's edits as its own: its X findings are
    that reading's, not a second one."""
    for k, r in enumerate(rounds, 1):
        step = r.get("step1") or {}
        hybrid = step.get("hybrid") or {}
        conf = hybrid.get("confirmation") or {}
        rows = {}
        for g in (r.get("report") or {}).get("step1") or []:
            rows.setdefault(g["id"], []).append(g)
        cold_reader = (f"the cold reading after round {k - 1}'s edits"
                       if hybrid.get("cold_reused") else f"round {k}'s cold reading")
        for f in step.get("findings") or []:
            reader = (cold_reader if str(f.get("id", "")).startswith("X")
                      else f"round {k}'s editing reading")
            yield f, k - 1, reader, f"{reader} {f['id']}", conf.get(f["id"]), \
                _attempt(rows.get(f["id"]), k, f)
        cold = r.get("cold_review") or {}
        cc = (cold_confs[k - 1] if cold_confs and k - 1 < len(cold_confs) else None) or {}
        reader = f"the cold reading after round {k}'s edits"
        for f in cold.get("findings") or []:
            yield f, k, reader, f"{reader} {f['id']}", cc.get(f["id"]), None


def _readings(rounds):
    """{version: the readings made of it}: the editing and cold readings."""
    out = {}
    for k, r in enumerate(rounds, 1):
        reused = ((r.get("step1") or {}).get("hybrid") or {}).get("cold_reused")
        out.setdefault(k - 1, set()).add(f"round {k}'s editing reading")
        if not reused:
            out[k - 1].add(f"round {k}'s cold reading")
        if (r.get("cold_review") or {}).get("verdict") != "failed":
            out.setdefault(k, set()).add(f"the cold reading after round {k}'s edits")
    return out


def _same(a, b):
    """One defect: the same kind (or two kinds that read one defect two
    ways), and the same principal item (a link, gate, part or report) when
    both name one; else the same claims: more than half of the larger set
    in common (a link counts as its two claims). Stricter than
    `review_issues.same_defect`, which a report finding's other claims can
    join to another report's."""
    if a["kind"] != b["kind"] and frozenset((a["kind"], b["kind"])) not in RI._ONE_DEFECT:
        return False

    def split(raw):
        main = {i for i in raw if "->" in i or "|" in i or i.endswith("-ve")}
        return main, set(raw) - main
    (ma, ca), (mb, cb) = split(a["raw"]), split(b["raw"])
    if ma and mb:
        return bool(ma & mb)
    ta = ca | {x for i in ma for x in re.split(r"->|\|", i.removesuffix("-ve"))}
    tb = cb | {x for i in mb for x in re.split(r"->|\|", i.removesuffix("-ve"))}
    return 2 * len(ta & tb) > max(len(ta), len(tb))


def _judgment(reader, ref, f, c, current):
    """One reading's record on a finding: who raised it and, when it was
    put to the confirmers, their tally."""
    j = {"by": ref, "reader": reader, "on_shipped_text": current,
         "severity": f.get("severity"), "says": "defect"}
    if c is not None:
        vs = c.get("verdicts") or []
        if c.get("carried_from"):
            j["confirmation"] = f"rejected in round {c['carried_from']}, carried"
        else:
            j["confirmation"] = f"{sum(bool(v.get('real')) for v in vs)} of {len(vs)}"
        j["confirmed"] = bool(c.get("real"))
        if c.get("real") and c.get("severity"):
            j["severity"] = c["severity"]
    return j


def _agreement(judgments):
    """How the judgments made on the shipped text stand. A finding only one
    judgment of three raises (its one reading, against both confirmers) is
    dismissed (D-176); a confirmation that split, or a second reading
    raising what the confirmers rejected, is a dispute."""
    js = [j for j in judgments if j["on_shipped_text"]]
    yes = any(j.get("confirmed") for j in js)
    no = [j for j in js if j.get("confirmed") is False]
    readers = {j["reader"] for j in js}
    if no and not yes:
        flat = all(j["confirmation"].startswith(("0 of", "rejected")) for j in no)
        return "dismissed" if flat and len(readers) == 1 else "disputed"
    if no:
        return "disputed"
    # confirmed, or two separate readings of the same text raising it
    return "agreed" if yes or len(readers) >= 2 else "single"


def _severity(judgments):
    """The latest confirmed severity on the shipped text, else the latest
    confirmed anywhere, else the harshest any reading gave."""
    for pool in ([j for j in judgments if j["on_shipped_text"]], judgments):
        got = [j["severity"] for j in pool if j.get("confirmed") and j.get("severity")]
        if got:
            return got[-1]
    sev = None
    for j in judgments:
        sev = RI._harsher(sev, j.get("severity"))
    return sev


def review_records(documents, rounds, shipped, cold_confs=None):
    """The review's findings as ledger records for the case round `shipped`
    left. `documents[k]`: the document after round k (0: before the
    review); `rounds[k-1]`: round k's review record; `cold_confs[k-1]`:
    its cold reading's confirmation ({finding id: record}) or None.

    Each record: `kind`, `items` (as the shipped document has them),
    `summary`, `details`, `impact`, `agreement`, `judgments` (every
    reading, with its confirmation), `fix`, `fix_note`, `attempts` (the
    rounds up to the shipped one) and `verified`."""
    versions = [_Version(d) for d in documents]
    final, readings = versions[shipped], _readings(rounds)
    out = []
    for f, v, reader, ref, c, attempt in _sightings(versions, rounds, cold_confs):
        here = versions[v]
        items = here.items(f)
        if not items:
            continue
        kind = RI.kind_for(f.get("category"), items, here.reader, f.get("why_it_misleads"))
        current = here.texts(f) == final.texts(f)
        if v > shipped and not current:
            continue              # a later round's reading of a text that never shipped
        probe = {"kind": kind, "raw": _norm_items(here.reader, f.get("items"))}
        rec = next((x for x in out if _same(x["_probe"], probe)), None)
        if rec is None:
            rec = {"kind": kind, "_probe": probe, "_f": f, "_current": current,
                   "judgments": [], "attempts": []}
            out.append(rec)
        elif current or not rec["_current"]:
            # the latest reading, of the shipped text when there is one
            rec.update(kind=kind, _f=f, _probe=probe, _current=current)
        rec["judgments"].append(_judgment(reader, ref, f, c, current))
        if attempt and attempt["round"] <= shipped:
            rec["attempts"].append(attempt)
    for rec in out:
        f = rec.pop("_f")
        rec.pop("_probe"), rec.pop("_current")
        js = rec["judgments"]
        rec["verified"] = any(j["on_shipped_text"] for j in js)
        rec["agreement"] = _agreement(js) if rec["verified"] else _agreement(
            [{**j, "on_shipped_text": True} for j in js])
        rec["impact"] = _severity(js)
        # the readings of the shipped text that did not raise it
        same = [v for v, x in enumerate(versions) if x.texts(f) == final.texts(f)]
        raised = {j["reader"] for j in js if j["on_shipped_text"]}
        rec["readings_without_it"] = len(set().union(*(readings.get(v, set()) for v in same))
                                         - raised)
        last = rec["attempts"][-1] if rec["attempts"] else None
        rec["fix"] = last["fix"] if last else "not_attempted"
        note = last["note"] if last else "Found after the last edits: no round was left."
        if rec["fix"] == "edited":
            note += (" and still found on the shipped text." if rec["verified"] else
                     "; nothing has judged it on the new text.")
        rec["fix_note"] = note
        rec["items"] = final.items(f) or versions[0].items(f)
        rec["summary"] = f.get("summary") or RI._sentence(f.get("why_it_misleads"))
        rec["details"] = [d for d in (
            {"label": "Why it misleads", "text": " ".join(str(f.get("why_it_misleads")
                                                               or "").split())},
            {"label": "Words at fault", "text": f.get("quote") or ""}) if d["text"]]
    return out


def render_md(records, title="Findings"):
    """The ledger as a report: one part per `SECTIONS` entry, each record
    with its four fields and every judgment on it."""
    lines = [f"# {title}", ""]
    counts = {k: sum(section(r) == k for r in records) for k, _t, _d in SECTIONS}
    gone = sum(section(r) == "dismissed" for r in records)
    lines += [" · ".join(f"{counts[k]} {t.lower()}" for k, t, _d in SECTIONS)
              + (f" — {gone} dismissed (one judgment of three)" if gone else ""), ""]
    n = 0
    for key, name, what in SECTIONS:
        mine = [r for r in records if section(r) == key]
        if not mine:
            continue
        lines += [f"## {name} — {len(mine)}", "", what, ""]
        order = list(IMPACT)
        mine.sort(key=lambda r: order.index(r["impact"]) if r["impact"] in order else 9)
        for r in mine:
            n += 1
            lines.append(f"- **L{n}** · {IMPACT.get(r['impact'], 'Not graded')} · "
                         f"{r['kind'].replace('_', ' ')} · "
                         f"{', '.join(x['id'] for x in r['items'])} — {r['summary']}")
            lines.append(f"  - Agreement: {r['agreement'].replace('_', ' ')}. "
                         + "; ".join(
                             j["by"] + (f" ({j['confirmation']} confirmed)"
                                        if "confirmation" in j else "")
                             + ("" if j["on_shipped_text"] else " [earlier text]")
                             for j in r["judgments"]))
            lines.append(f"  - Fix: {r['fix'].replace('_', ' ')}. {r['fix_note']}")
            if not r["verified"]:
                lines.append(f"  - Readings of the new text that did not raise it: "
                             f"{r['readings_without_it']}")
    return "\n".join(lines) + "\n"
