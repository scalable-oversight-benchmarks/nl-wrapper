"""The review's ledger of findings (D-175, D-177) and the two files built
from it: the ledger file, the whole history of every finding, and the
outsider issues file (`issues`, version 2), which says only what is wrong,
where, how far it misleads and how the judgments stand.

Every finding any reading or check of the case made, in any round, is ONE
record per defect, tied to the texts it was read on:

- `impact`: how far it misleads (`issues.IMPACTS`);
- `agreement`: how the judgments on it stand (`AGREEMENT`), every one
  listed in `judgments`: each reading that raised it, each confirmation,
  stage 2's check, the reviewer's ruling on a check's flag;
- `fix`: what was done about it (`FIX`), with `fix_note` and `attempts`;
- `verified`: whether any judgment of it was made on the SHIPPED text. A
  record whose texts an edit changed after its last reading is not: nothing
  has read the new text for it;
- `status`: its part of the issues file (`issues.STATUSES`), or, kept in
  the ledger and in no issues file, "dismissed" (one judgment of three
  raised it, D-176) or "fixed" (an edit changed its text and the re-check
  on the new text judged it gone, D-178).

A judgment applies to the shipped case when every text the finding could
rest on is the same there (`Version.purview`, D-181): the items it names,
and around them each claim's wording, starting-credence text and report,
every link, gate and part text at those claims, and the setting. Whichever
round made it: a later round's reading of an unchanged purview counts, and
an earlier round's confirmed finding stays until something in its purview
changes. Then it is re-checked on the whole case as it stands (D-178).
Stage 2's checks judge the shipped text itself (the shipped round's
sweep).

`build` makes the ledger (no call but the grading of stage 2's findings
the reviewer gave no severity); `issues_file` the outsider file from it."""
import hashlib
import json
import re

from . import issues
from . import layout as L
from . import review_issues as RI

FORMAT, VERSION = "nl-wrapper/ledger", 1
LEDGER_FILE, LEDGER_MD = L.LEDGER_FILE, L.LEDGER_MD

AGREEMENT = {
    "agreed": "Independent judgments agree it is a defect: a check's judgments, the "
              "review's confirmation, or two separate readings.",
    "rule": "Found by a rule-based screen, which needs no judgment.",
    "disputed": "The judgments disagree; each side's is listed.",
    "dismissed": "Only one judgment of three or more calls it a defect.",
    "not_judged": "A judge call failed: nothing judged it.",
}

#: the ledger's two closed states, in no issues file
CLOSED = {
    "fixed": "An edit changed its text, and the re-check on the new text judged the "
             "defect gone.",
    "dismissed": AGREEMENT["dismissed"],
}

FIX = {
    "not_attempted": "No edit was tried.",
    "blocked": "An edit was proposed and refused or put off before it was made.",
    "failed": "An edit was made and undone: a check on the new text failed.",
    "edited": "An edit was made and kept.",
}

#: an outsider's one line on a status that needs one
NOTES = {
    "not_rechecked": "An edit changed this text after the finding was made; nothing has "
                     "judged the finding on the new text.",
    "not_judged": issues.NOT_JUDGED_NOTE,
}


def _norm_items(reader, items):
    """A finding's items in the issues file's spelling: links "a->b"
    (`issues.norm_item`), a report by its id ("n16-n16-ve", a link
    to its own report, is the report)."""
    out = []
    for raw in items or []:
        it = issues.norm_item(raw)
        m = re.fullmatch(r"(\w+)-(?:>)?(\w+-ve)", it)
        if m and m.group(2) in reader.claim_of_ev:
            it = m.group(2)
        elif "->" in it and it.split("->", 1)[1] in reader.claim_of_ev:
            it = it.split("->", 1)[1]
        if it not in out:
            out.append(it)
    return out


class Version:
    """One state of the case: the document before the review (0) or after
    round k's edits (k), read as the issues file names its items."""

    def __init__(self, document):
        self.reader = RI.Reader(document)
        j = json.loads(document) if isinstance(document, str) else document
        self.credence = {v["id"]: v.get("description") or "" for v in j.get("variables") or []
                         if not v.get("evidence_for")}
        hyp = next((v for v in j.get("variables") or [] if v["id"] == j.get("hypothesis")), {})
        self.setting = "\n".join(str(x or "") for x in (
            (j.get("metadata") or {}).get("setting"), hyp.get("name")))

    def items(self, f):
        its = _norm_items(self.reader, f.get("items"))
        return self.reader.item_list(its, (f.get("category") or "").lower())

    def texts_of(self, f):
        """{label: text}, as `texts` words them, of the items a finding
        names: each claim's wording AND its starting-credence text, each
        link, gate and part text, each report; the setting when it names
        none. What a re-check's judges are shown as the case now stands: a
        finding on a credence or gate text read its claim's wording only
        (13 of 45 in the 2026-11-10 replay)."""
        every, out = self.texts(), {}
        for x in self.items(f):
            for label in {"claim": (f"claim {x['id']}", f"starting credence of {x['id']}"),
                          "link": (f"link {x['id']}",), "part": (f"part {x['id']}",),
                          "gate": (f"gate {x['id']}",),
                          "report": (f"report {x['id']} (of {x.get('claim')})",)
                          }.get(x["type"], ()):
                if label in every:
                    out[label] = every[label]
        return out or {"the setting": every["the setting"]}

    def purview_key(self, f):
        """A short hash of `purview(f)`: equal on two versions when a
        judgment of the finding on one stands for the other."""
        return hashlib.sha256(json.dumps(self.purview(f), sort_keys=True).encode()
                              ).hexdigest()[:16]

    def texts(self):
        """{label: text}: every text of the case as a judge reads it, each
        with its number in words (the document's own numeric sentence): the
        setting, each claim, starting-credence text and report, each link,
        gate and part text. Two versions' differences are what an edit
        changed (the edit gate's message, D-184)."""
        d = self.reader.data

        def said(x, *keys):
            prose = " ".join(str(x.get(k) or "").strip() for k in keys).strip()
            return f'"{prose}"' + (f" [{x['numeric']}]" if x.get("numeric") else "")
        out = {"the setting": f'"{self.setting}"'}
        for c, n in d["nodes"].items():
            out[f"claim {c}"] = f'"{n.get("proposition") or ""}"'
            out[f"starting credence of {c}"] = said(n, "blurb")
        for ev, v in d["evidence"].items():
            out[f"report {ev} (of {v.get('claim')})"] = said(v, "observation", "reason")
        for e in d["edges"].values():
            out[f"link {e['source']}->{e['target']}"] = said(e, "relation")
        for k, g in d["gates"].items():
            out[f"gate {k}"] = said(g, "reason")
        for k, c in d["conj"].items():
            out[f"part {k}"] = said(c, "reason")
        return out

    def purview(self, f):
        """{text id: the text and numbers here}: everything a finding on
        these items could rest on (D-181). The claims it names or whose
        links, gates, reports or parts it names; for each, its wording,
        starting-credence text and report; every link, gate and part text
        at any of them (a co-cause's account, the gate on a link); each
        one's numbers (a number edit changes the case as a rewrite does);
        and the setting, which every text draws on. A judgment made when
        any of these read otherwise was made on another case."""
        d = self.reader.data

        def nums(x, *keys):
            return "\n" + " ".join(f"{k}={round(v, 6) if isinstance(v, float) else v}"
                                    for k in keys if (v := x.get(k)) is not None)
        claims = set()
        for x in self.items(f):
            claims |= {x[k] for k in ("source", "target", "claim", "gate", "part", "whole")
                       if x.get(k)}
            if x["type"] == "claim":
                claims.add(x["id"])
        out = {"setting": self.setting}
        for c in claims:
            node = d["nodes"].get(c) or {}
            out[c] = (node.get("proposition") or "") + "\n" + self.credence.get(c, "") \
                + nums(node, "credence")
            rep = self.reader.items.report(c)
            if rep:
                out[rep["id"]] = (rep.get("text") or "") + nums(
                    d["evidence"][rep["id"]], "p_if", "p_if_not", "observed")
        for e in d["edges"].values():
            if e["source"] in claims or e["target"] in claims:
                out[f"{e['source']}->{e['target']}"] = "\n".join(
                    str(e.get(k) or "") for k in ("description", "relation")) \
                    + nums(e, "up", "down")
        for k, g in d["gates"].items():
            if {g.get("node"), g.get("source"), g.get("target")} & claims:
                out[k] = "\n".join(str(g.get(x) or "") for x in ("description", "reason")) \
                    + nums(g, "up", "down")
        for k, c in d["conj"].items():
            if set(k.split("->", 1)) & claims:
                out[k] = "\n".join(str(c.get(x) or "") for x in ("description", "reason")) \
                    + nums(c, "operator", "leak")
        return out


def _plain_reason(why):
    why = " ".join(str(why or "").split())
    for pat, rep in RI.PLAIN_WORDS:
        why = re.sub(pat, rep, why)
    return re.sub(r"^(unit failed|internal error):\s*", "", why)


def _attempt(rows, rnd, f):
    """What round `rnd` did about one finding, from its report rows (its
    action and any alternative tried): {round, finding, fix, action, note},
    `finding` its id in that round's report, the note in outsider words."""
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
    return {"round": rnd, "finding": last["id"], "fix": fix, "action": last.get("action"),
            "note": note}


def _sightings(rounds, cold_confs, rechecks=None):
    """Every reading's findings, in order: (finding, the version it was
    read on, the reading, its reference, its confirmation or None, what the
    round did about it, whether the judgment is of that version). A round
    after the first takes the cold reading made after the previous round's
    edits as its own: its X findings are that reading's, not a second one.
    Last in a round, its re-checks (`rechecks[k-1]`: [{"finding", "conf"}],
    D-178): a finding judged again by no reading (the reading is None). An
    edit gate's verdict (`"at": "gate"`, D-185) was made during the round:
    it is a judgment of the text the round left only when it `stands`
    (nothing the finding rests on changed after it). Last of the tuple: for
    a minor problem a kept edit MADE (`"made_for"`, D-187), the finding the
    edit was for: a record of its own, though no reading raised it."""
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
                _attempt(rows.get(f["id"]), k, f), True, None
        cold = r.get("cold_review") or {}
        cc = (cold_confs[k - 1] if cold_confs and k - 1 < len(cold_confs) else None) or {}
        reader = f"the cold reading after round {k}'s edits"
        for f in cold.get("findings") or []:
            yield f, k, reader, f"{reader} {f['id']}", cc.get(f["id"]), None, True, None
        for x in (rechecks[k - 1] if rechecks and k - 1 < len(rechecks) else None) or []:
            by = (f"the judges of round {k}'s edit" if x.get("at") == "gate"
                  else f"the re-check after round {k}'s edits")
            yield x["finding"], k, None, by, x["conf"], None, x.get("stands", True), \
                x.get("made_for")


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
    ways), and the same principal items (links, gates, parts, reports) when
    both name any: one finding's are all among the other's. One shared item
    where each names another too is two defects (D-197: a link's mechanism
    and an unnamed firm in two reports, joined by the one report both
    named). Else the same claims: more than half of the larger set in
    common (a link counts as its two claims). Stricter than
    `review_issues.same_defect`, which a report finding's other claims can
    join to another report's."""
    if a["kind"] != b["kind"] and frozenset((a["kind"], b["kind"])) not in RI.ONE_DEFECT:
        return False

    def split(raw):
        main = {i for i in raw if "->" in i or "|" in i or i.endswith("-ve")}
        return main, set(raw) - main
    (ma, ca), (mb, cb) = split(a["raw"]), split(b["raw"])
    if ma and mb:
        return ma <= mb or mb <= ma
    ta = ca | {x for i in ma for x in re.split(r"->|\|", i.removesuffix("-ve"))}
    tb = cb | {x for i in mb for x in re.split(r"->|\|", i.removesuffix("-ve"))}
    return 2 * len(ta & tb) > max(len(ta), len(tb))


def _record_for(recs, probe):
    """The record a sighting joins, of those it is one defect with
    (`_same`): the one that holds this very finding (its items and its
    words: an edit gate's verdict and a re-check are sightings of a
    finding some record already holds, D-201); else the one whose finding
    now names exactly its items; else one that held such a finding
    earlier; else the first. By the first match alone a verdict on one
    report went to an earlier record a later reading had widened to three
    reports; by items alone a re-check went to an older record that had
    once held a finding on the same items, and the finding it judged
    stayed "not re-checked" (nested-1008, 2026-11-11, twice).

    A record is first matched by the finding it holds NOW. When none
    matches, by any finding it held: readings name one defect by different
    items (a definition by its report in one reading, by its part links in
    the next), and matched by the latest wording alone the second opened a
    record of its own, so one critical defect counted as two and the round
    lost its place to a worse one (D-225)."""
    same = ([r for r in recs if _same(r["_probe"], probe)]
            or [r for r in recs if any(_same(p, probe) for p in r["_probes"])])
    raw = frozenset(probe["raw"])
    for pick in (lambda r: (raw, probe["words"]) in r["_held"],
                 lambda r: frozenset(r["_probe"]["raw"]) == raw,
                 lambda r: any(items == raw for items, _w in r["_held"])):
        hit = [r for r in same if pick(r)]
        if hit:
            return hit[0]
    return same[0] if same else None


def _voices(reader, ref, f, c, current, version):
    """One reading's judgments on a finding: the reading that raised it
    and, when it was put to the confirmers, their verdict. A re-check
    (`reader` None) is the confirmers' verdict alone."""
    out = [] if reader is None else [
        {"by": ref, "kind": "reading", "reader": reader, "says": True, "yes": 1, "of": 1,
         "severity": f.get("severity"), "on_shipped_text": current, "version": version}]
    if c is None:
        return out
    vs = c.get("verdicts") or []
    who = ref if reader is None else f"the confirmers on {ref}"
    v = {"kind": "recheck" if reader is None else "confirmation",
         "on_shipped_text": current, "version": version}
    if c.get("carried_from"):
        v.update(by=f"the confirmers (rejected in round {c['carried_from']}, nothing it reads "
                    f"changed since)", says=False, yes=0, of=2)
    elif not vs:
        v.update(by=f"{who} (no verdict)", says=None, yes=0, of=0)
    else:
        n = sum(bool(x.get("real")) for x in vs)
        v.update(by=f"{who}: {n} of {len(vs)}", says=bool(c.get("real")), yes=n, of=len(vs))
        if c.get("real") and c.get("severity"):
            v["severity"] = c["severity"]
    return [*out, v]


def agreement(voices):
    """How a record's judgments stand (`AGREEMENT`). A finding only one
    judgment calls a defect, against two or more, is dismissed (D-176); a
    confirmation that split, or a second reading raising what the
    confirmers rejected, is a dispute."""
    if voices and all(v["kind"] == "rule" for v in voices):
        return "rule"
    no = [v for v in voices if v["says"] is False]
    yes = [v for v in voices if v["says"]]
    if not no:
        judged = any(v["kind"] != "reading" for v in yes)
        readers = {v.get("reader") for v in yes if v["kind"] == "reading"}
        return "agreed" if judged or len(readers) >= 2 else "not_judged"
    return "dismissed" if sum(v["yes"] for v in voices) <= 1 else "disputed"


def _impact(voices):
    """The latest judged severity on the shipped text, else the latest
    judged anywhere, else the harshest any reading gave."""
    for pool in ([v for v in voices if v["on_shipped_text"]], voices):
        got = [v["severity"] for v in pool if v["kind"] != "reading" and v.get("severity")]
        if got:
            return got[-1]
    sev = None
    for v in voices:
        sev = RI.harsher(sev, v.get("severity"))
    return sev


def review_records(documents, rounds, shipped, cold_confs=None, rechecks=None):
    """The review's findings as ledger records for the case round `shipped`
    left. `documents[k]`: the document after round k (0: before the
    review); `rounds[k-1]`: round k's review record; `cold_confs[k-1]`:
    its cold reading's confirmation ({finding id: record}) or None;
    `rechecks[k-1]`: round k's re-checks ([{"finding", "conf"}]) or None."""
    versions = [Version(d) for d in documents]
    final, readings = versions[shipped], _readings(rounds)
    out = []
    for f, v, reader, ref, c, attempt, of_version, made_for in _sightings(
            rounds, cold_confs, rechecks):
        here = versions[v]
        items = here.items(f)
        if not items:
            continue
        kind = RI.kind_for(f.get("category"), items, here.reader, f.get("why_it_misleads"))
        current = of_version and here.purview(f) == final.purview(f)
        if v > shipped and not current:
            continue              # a later round's reading of a text that never shipped
        probe = {"kind": kind, "raw": _norm_items(here.reader, f.get("items")),
                 "words": (f.get("quote") or "", f.get("why_it_misleads") or "")}
        # a problem an edit made is never the finding the edit fixed
        rec = None if made_for else _record_for(out, probe)
        if rec is None and reader is None and not made_for:
            continue              # a re-check of a finding this case never had
        if rec is None:
            rec = {"kind": kind, "_probe": probe, "_f": f, "_current": current,
                   "_held": set(), "_probes": [], "judgments": [], "attempts": []}
            if made_for:
                rec["_made"] = (f"Made by round {v}'s edit for {made_for}, which was kept: "
                                f"it fixed a graver finding.")
            out.append(rec)
        elif reader is not None and (current or not rec["_current"]):
            # the latest reading, of the shipped text when there is one
            rec.update(kind=kind, _f=f, _probe=probe, _current=current)
        rec["_held"].add((frozenset(probe["raw"]), probe["words"]))
        rec["_probes"].append(probe)
        rec["judgments"] += _voices(reader, ref, f, c, current, v)
        if attempt and attempt["round"] <= shipped:
            rec["attempts"].append(attempt)
    for rec in out:
        f = rec.pop("_f")
        rec.pop("_probe"), rec.pop("_current"), rec.pop("_held"), rec.pop("_probes")
        # the finding as its latest reading stated it: what a re-check asks
        rec["finding"] = {k: f.get(k) for k in ("severity", "category", "items",
                                                 "why_it_misleads", "quote")}
        js = rec["judgments"]
        rec["verified"] = any(j["on_shipped_text"] for j in js)
        # the readings of the shipped text that did not raise it
        same = [v for v, x in enumerate(versions) if x.purview(f) == final.purview(f)]
        raised = {j.get("reader") for j in js if j["on_shipped_text"]}
        rec["readings_without_it"] = len(set().union(*(readings.get(v, set()) for v in same))
                                         - raised)
        last = rec["attempts"][-1] if rec["attempts"] else None
        rec["fix"] = last["fix"] if last else "not_attempted"
        made = rec.pop("_made", None)
        note = (last["note"] if last else
                made or "Found after the last edits: no round was left.")
        if rec["fix"] == "edited":
            note += (" and still found on the shipped text." if rec["verified"] else
                     "; nothing has judged it on the new text.")
        rec["fix_note"] = note
        rec["items"] = final.items(f) or versions[0].items(f)
        rec["summary"] = f.get("summary") or RI.first_sentence(f.get("why_it_misleads"))
        rec["details"] = [d for d in (
            {"label": "Why it misleads", "text": " ".join(str(f.get("why_it_misleads")
                                                               or "").split())},
            {"label": "Words at fault", "text": f.get("quote") or ""}) if d["text"]]
    return out


# ── stage 2's findings on the shipped text ──────────────────────────────────

def _ruling(x, stances):
    """The reviewer's ruling on a check's flag (`review_issues.stance_rows`):
    the stance on the smallest entry of the same check whose claims hold
    the issue's, or None."""
    check = (x.get("origin") or {}).get("check")
    mine = RI.ids_of_issue(x)
    hits = [s for s in stances if s[0] == check and mine and mine <= s[1]
            and s[2] in ("endorse", "dismiss")]
    return min(hits, key=lambda s: len(s[1])) if hits else None


def _check_voice(x):
    """Stage 2's own judgment on one of its findings."""
    check = x["origin"]["check"]
    title = issues.KINDS.get(x["kind"], (x["kind"],))[0].lower()
    tally = re.match(r"(\d) of (\d)", x.get("judgments") or "")
    v = {"by": f"stage 2's {title} check", "kind": "check", "on_shipped_text": True,
         "version": None}
    if x["status"] == "not_judged":
        v.update(says=None, yes=0, of=0, by=v["by"] + " (no verdict)")
    elif x["status"] == "unconfirmed":
        y, n = (int(tally.group(1)), int(tally.group(2))) if tally else (1, 3)
        v.update(says=False, yes=y, of=n, by=f"{v['by']}: {y} of {n}")
    elif tally:
        v.update(says=True, yes=int(tally.group(1)), of=int(tally.group(2)),
                 by=f"{v['by']}: {tally.group(0)}")
    else:
        judged = check.endswith("_gate")
        v.update(says=True, yes=2 if judged else 1, of=2 if judged else 1,
                 kind="check" if judged else "rule")
    return v


def pipeline_records(document, sweep_final, stances, before, edited):
    """Stage 2's findings on the shipped document (the shipped round's
    sweep, `final`) as ledger records, each with the reviewer's ruling on
    it when it gave one. `before`: the findings before the review; `edited`:
    the item labels any round edited. Returns (records, the kinds checked,
    the graph's name, its hypothesis)."""
    p = issues.pipeline_findings(document, {"final": sweep_final or {}}, with_unconfirmed=True)
    out = []
    for x in RI.one_per_defect(p["issues"]):
        voices, impact = [_check_voice(x)], None
        hit = _ruling(x, stances)
        if hit is not None:
            _c, _ids, stance, reason, ref, sev = hit
            voices.append({"by": f"{ref}, the reviewer's ruling: "
                                 f"{'a defect' if stance == 'endorse' else 'no defect'}",
                           "kind": "ruling", "says": stance == "endorse",
                           "yes": int(stance == "endorse"), "of": 1, "reason": reason,
                           "on_shipped_text": True, "version": None})
            impact = sev if sev in issues.IMPACTS else None
        why = x.get("why_open") or ""
        if x["status"] != "not_judged" and not any(RI.same_defect(x, b) for b in before):
            why = ("Flagged when the checks ran again after the review's edits"
                   + (", on a text the review rewrote." if RI.labels(x) & set(edited) else "."))
        out.append({"kind": x["kind"], "items": x["items"], "summary": x["summary"],
                    "details": x.get("details") or [], "judgments": voices, "attempts": [],
                    "verified": True, "impact": impact, "check": x["origin"]["check"],
                    "fix": "edited" if why == issues.WHY_OPEN["repairs"] else "not_attempted",
                    "fix_note": why or NOTES["not_judged"], "readings_without_it": 0})
    return out, p["checked"], p["graph"], p["hypothesis"]


def merge(pipeline, review):
    """One record per defect: a review record on a check's kind and item
    joins the check's record (every judgment of both, the review's account
    and its fix history). The check judged the shipped text, so the joined
    record is verified: a check still flagging what an edit was meant to
    fix is that finding's re-check."""
    out = [dict(p) for p in pipeline]
    checks = len(out)
    for r in review:
        # a CHECK's record only: two review findings are one defect or two
        # by `_same` (`review_records`), never by this looser match, which
        # joined a link's mechanism finding to another report's (connected-
        # 1080, 2026-11-11: both named n9-ve)
        p = next((x for x in out[:checks] if RI.same_defect(x, r)), None)
        if p is None:
            out.append(r)
            continue
        if p["summary"] != r["summary"]:
            p["details"] = [{"label": "Automated check", "text": p["summary"]}, *p["details"]]
        p["summary"] = r["summary"]
        p["details"] = [*p["details"], *r["details"]]
        p["judgments"] = [*p["judgments"],
                          *[{**j, "on_shipped_text": True} for j in r["judgments"]]]
        p["impact"] = r.get("impact") or p.get("impact")
        if r["attempts"]:
            # every joined finding's attempts are kept (two review findings on
            # one check's defect: the second took the first's place, and its
            # edit lost its label; connected-1080, 2026-11-11); the fix is the
            # latest round's
            later = not p["attempts"] or (r["attempts"][-1]["round"]
                                          >= p["attempts"][-1]["round"])
            p["attempts"] = sorted([*p["attempts"], *r["attempts"]], key=lambda a: a["round"])
            if later:
                p.update(fix=r["fix"], fix_note=r["fix_note"])
        ids = {x["id"] for x in p["items"]}
        p["items"] = [*p["items"], *[x for x in r["items"] if x["id"] not in ids]]
    return out


def _closed(rec, shipped):
    """Whether a record no judgment was made of on the shipped text was
    closed before: the last judgments of it, on an earlier text, were a
    re-check that judged it gone. A later edit of that text does not open
    it again; only a reading that raises it does."""
    js = [j for j in rec["judgments"] if j["version"] is not None and j["version"] <= shipped]
    if not js:
        return False
    last = [j for j in js if j["version"] == max(j["version"] for j in js)]
    return agreement(last) == "dismissed" and any(j["kind"] == "recheck" for j in last)


def _status(rec, shipped):
    """A record's part of the issues file (`issues.STATUSES`), or one of
    the ledger's closed states (`CLOSED`)."""
    a = rec["agreement"]
    cur = [j for j in rec["judgments"] if j["on_shipped_text"]]
    if a == "dismissed" and any(j["kind"] == "recheck" for j in cur or rec["judgments"]):
        return "fixed"
    if a in ("dismissed", "not_judged"):
        return a
    if not rec["verified"]:
        return "fixed" if _closed(rec, shipped) else "not_rechecked"
    return "disputed" if a == "disputed" else "unresolved"


def _warnings(final):
    """The notes of the screens that can warn without failing: rule-based
    hints, never issues. The ledger lists them; no issues file does."""
    out = []
    pools = final.get("warnings") or {}
    for check, rows in pools.items():
        for w in rows if isinstance(rows, list) else []:
            if isinstance(w, dict):
                out.append({"check": check, "items": [str(n) for n in w.get("nodes") or []],
                            "note": " ".join(str(w.get("note") or w.get("phrase") or "").split())})
    return out


def _grade(records, grade):
    """The records no judgment graded, graded by `grade` (the review's
    grading call, which reads and sets `severity`), in place."""
    todo = [r for r in records if r["status"] not in CLOSED and not r["impact"]]
    if grade is None or not todo:
        return
    for r in todo:
        r["severity"] = None
    grade(todo)
    for r in todo:
        r["impact"] = r.pop("severity", None)
        r.pop("review", None)


def build(documents, rounds, shipped, cold_confs, *, sweep_final, pre_final, edited=(),
          grade=None, plan_notes=None, rechecks=None):
    """The ledger (a dict) of the case round `shipped` left. `documents`,
    `rounds`, `cold_confs`: as `review_records` takes them; `sweep_final`:
    the shipped round's sweep; `pre_final`: stage 2's QC `final` before the
    review; `edited`: the item labels any round up to it edited; `grade`:
    sets the severity of the findings no judgment graded (the review's
    grading call, D-143), in place; `plan_notes`: stage 1's plan findings
    left open ({slot: [note]}), kept as they are; `rechecks`: each round's
    re-checks (`review_records`)."""
    document = documents[shipped]
    stances = [s for k in (shipped, shipped + 1) if k <= len(rounds)
               for s in RI.stance_rows(rounds[k - 1], k)]
    before = issues.pipeline_findings(documents[0], {"final": pre_final or {}})["issues"]
    pipe, checked, graph, hyp = pipeline_records(document, sweep_final, stances, before, edited)
    records = merge(pipe, review_records(documents, rounds, shipped, cold_confs, rechecks))
    for rec in records:
        js = rec["judgments"]
        rec["agreement"] = agreement([j for j in js if j["on_shipped_text"]] or js)
        rec["impact"] = rec.get("impact") or _impact(js)
        rec["status"] = _status(rec, shipped)
    _grade(records, grade)
    order = [*issues.STATUSES, *CLOSED]
    sev = [*issues.IMPACTS, None]
    records.sort(key=lambda r: (order.index(r["status"]),
                                sev.index(r["impact"] if r["impact"] in sev else None)))
    for n, r in enumerate(records, 1):
        r["id"] = f"L{n}"
    return {"format": FORMAT, "version": VERSION, "document": issues.FINAL_GRAPH,
            "graph": graph, "hypothesis": hyp, "shipped_round": shipped,
            "rounds": len(rounds), "checked": sorted(k for k in checked if k),
            "statuses": {**issues.STATUSES, **CLOSED},
            "agreement": dict(AGREEMENT), "fix": dict(FIX),
            "counts": {s: sum(r["status"] == s for r in records) for s in order},
            "records": records, "warnings": _warnings(sweep_final or {}),
            "plan_notes": dict(plan_notes or {})}


def _note(rec):
    """The outsider's one line on a record whose status needs one."""
    if rec["status"] == "disputed":
        cur = [j for j in rec["judgments"] if j["on_shipped_text"]] or rec["judgments"]
        yes = sum(j["yes"] for j in cur)
        no = sum(j["of"] - j["yes"] for j in cur)
        return (f"{yes} judgment{'s' if yes != 1 else ''} call{'s' if yes == 1 else ''} it a "
                f"defect, {no} do{'es' if no == 1 else ''} not.")
    return NOTES.get(rec["status"])


def issues_file(ledger, changes=None):
    """The outsider issues file (`issues.file_dict`) from a ledger: every
    record but the fixed and the dismissed ones, each with its issue id
    written back to the ledger record (`issue`)."""
    recs = [r for r in ledger["records"] if r["status"] not in CLOSED]
    f = issues.file_dict(
        [{**{k: r[k] for k in ("kind", "status", "impact", "items", "summary", "details")},
          "note": _note(r)} for r in recs],
        document=ledger["document"], produced_by="review", graph=ledger["graph"],
        hypothesis=ledger["hypothesis"], checked=ledger["checked"], changes=changes,
        ledger=LEDGER_FILE)
    ids = {issues.identity(i): i["id"] for i in f["issues"]}
    for r in recs:
        r["issue"] = ids.get(issues.identity(r))
    return f


def render_md(ledger, title=None):
    """The ledger as a report: one part per status, each record with its
    issue id, its four fields and every judgment on it; then the dismissed
    findings, the warning-only notes and stage 1's open plan notes."""
    recs = ledger["records"]
    c = ledger["counts"]
    lines = [f"# {title or 'Findings ledger: ' + str(ledger.get('graph'))}", "",
             f"The case of round {ledger['shipped_round']} of {ledger['rounds']} shipped.", "",
             " · ".join(f"{c.get(s, 0)} {issues.status_label(s)}"
                        for s in ledger["statuses"]), ""]
    short = {k: v.split(":")[0] for k, v in issues.IMPACTS.items()}
    for s, what in ledger["statuses"].items():
        mine = [r for r in recs if r["status"] == s]
        if not mine:
            continue
        lines += [f"## {issues.status_label(s).capitalize()} — {len(mine)}", "", what, ""]
        for r in mine:
            ref = f"{r['id']}" + (f" (issue {r['issue']})" if r.get("issue") else "")
            lines.append(f"- **{ref}** · {short.get(r['impact'], 'Not graded')} · "
                         f"{r['kind'].replace('_', ' ')} · "
                         f"{', '.join(x['id'] for x in r['items'])} — {r['summary']}")
            lines.append(f"  - Judgments ({r['agreement'].replace('_', ' ')}): " + "; ".join(
                j["by"] + ("" if j["on_shipped_text"] else " [earlier text]")
                for j in r["judgments"]))
            lines.append(f"  - Fix: {r['fix'].replace('_', ' ')}. {r['fix_note']}")
            if not r["verified"]:
                lines.append(f"  - Readings of the new text that did not raise it: "
                             f"{r['readings_without_it']}")
        lines.append("")
    if ledger.get("warnings"):
        lines += [f"## Warning-only notes — {len(ledger['warnings'])}", "",
                  "Rule-based hints, not issues.", ""]
        lines += [f"- {w['check']} · {', '.join(w['items'])} — {w['note']}"
                  for w in ledger["warnings"]]
        lines.append("")
    if ledger.get("plan_notes"):
        lines += ["## Stage 1's open plan notes", ""]
        lines += [f"- {slot}: {' '.join(str(n).split())}"
                  for slot, notes in ledger["plan_notes"].items() for n in notes]
    return "\n".join(lines) + "\n"
