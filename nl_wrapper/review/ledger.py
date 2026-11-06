"""The findings ledger: the pipeline's residuals and advisory flags as
P-entries, their severity counts, and the list the reviewer reads."""
import re

from .. import calibration as C
from ..stage2 import (
    CHECK_ROWS,
)
from .catalogue import RECORD_ONLY_CHECKS, SCREENS


def item_label(kind, ref):
    if kind == "edge":
        return f"{ref[0]}->{ref[1]}"
    if kind == "evidence":
        return f"report of {ref}"
    return str(ref)


def _sev(f):
    s = f.get("severity") if isinstance(f, dict) else getattr(f, "severity", None)
    return (s or "").lower()


def _is_cm(f):
    return _sev(f) in ("critical", "major")


def severity_counts(findings):
    """{critical_major, minor}. Minor findings are always counted apart,
    never in one total with the critical and major ones (D-59)."""
    fs = list(findings or [])
    cm = sum(_is_cm(f) for f in fs)
    return {"critical_major": cm, "minor": len(fs) - cm}


def counts_text(findings):
    c = severity_counts(findings)
    return f"{c['critical_major']} critical/major and {c['minor']} minor finding(s)"


def split_md(entries, line, empty="- none"):
    """A findings list in two blocks: critical and major, then minor under
    its own count."""
    cm = [x for x in entries if _is_cm(x)]
    mn = [x for x in entries if not _is_cm(x)]
    out = [line(x) for x in cm] or [empty]
    if mn:
        out += ["", f"Minor ({len(mn)}):", "", *(line(x) for x in mn)]
    return out


def not_a_defect(check, f):
    """Warnings the independent reviews and the pipeline agree are not
    defects (D-60), kept out of the ledger: an
    observation that repeats its claim's words but names its own
    instrument. (A register conflict between a claim and its own report
    that lowers it is counter-evidence; the register drops those itself,
    `qc.own_report_counter`, since 22a034f.)"""
    if not isinstance(f, dict):
        return False
    return bool(check == "observation_overlap" and f.get("own_instrument")
                and f.get("level") == "warning")


def findings_list(d, qc_final):
    """Every residual and advisory flag the pipeline left (QC report
    `final`), numbered P1…Pn, with the zero-call screens re-run on the
    current text so nothing stale is reported. Each entry: {ref, check,
    status: residual|advisory|warning, items, note, record_only}."""
    from ..document import issue_targets
    out = []

    def add(check, f, status):
        if not_a_defect(check, f):
            return
        if isinstance(f, dict):
            note = (f.get("note") or f.get("carrier") or f.get("phrase")
                    or f.get("kind") or "flagged")
        else:
            note = "flagged"
        items = [item_label(k, r) for k, r in issue_targets(check, f)]
        if not items and isinstance(f, dict) and f.get("inversions"):
            # a cause-order advisory names its outcome's two links (G9 REV-15)
            items = list(dict.fromkeys(f"{r[w]}->{f.get('target')}"
                                       for r in f["inversions"] for w in ("weaker", "stronger")
                                       if r.get(w)))
        out.append({"ref": f"P{len(out) + 1}", "check": check, "status": status,
                    "items": items, "note": " ".join(str(note).split()),
                    "record_only": check in RECORD_ONLY_CHECKS})

    gl = d.glossary
    for det in SCREENS:
        for f in d.try_(f"review screen {det.name}", lambda det=det: det.check(d, gl), []) or []:
            add(det.name, f, "residual")
        if det.warnings:
            for f in d.try_(f"review screen {det.name} warnings",
                            lambda det=det: det.warnings(d, gl), []) or []:
                add(det.name, f, "warning")
    for g in CHECK_ROWS:
        entry = (qc_final or {}).get(g.report_key) or {}
        for f in entry.get("remaining") or []:
            add(g.report_key, f, "residual")
        for f in entry.get("advisory") or []:
            add(g.report_key, f, "advisory")
    for group, ids in ((qc_final or {}).get("unwritten") or {}).items():
        for ident in ids:
            out.append({"ref": f"P{len(out) + 1}", "check": "unwritten",
                        "status": "residual", "items": [str(ident)],
                        "note": f"no {group} text was ever written",
                        "record_only": False})
    return tidy_ledger(out)


#: words a shared phrase may consist of without being a finding: the scale
#: vocabulary and the stance furniture every starting-credence text carries
_SCALE_WORDS = frozenset(
    w for b in (*C.CREDENCE_BINS, *C.FACTOR_BINS) for phrase in (b[2], *b[3])
    for w in phrase.lower().split()) | frozenset("""
    a an the this that it is be to of in at on from for as by with going start
    outset begin beginning first starting out very not has have its claim
    likely unlikely chance even possible plausible""".split())


_SHARED_RE = re.compile(r"share the wording '([^']*)'")


def tidy_ledger(entries):
    """Drop the variety warnings whose shared phrase is only scale wording
    (D-60), then fold every remaining WARNING of one check into one entry,
    and renumber."""
    kept = []
    for p in entries:
        m = _SHARED_RE.search(p["note"]) if p["status"] == "warning" else None
        if m and set(m.group(1).lower().split()) <= _SCALE_WORDS:
            continue
        kept.append(p)
    out, folded = [], {}
    for p in kept:
        if p["status"] != "warning":
            out.append(p)
            continue
        if p["check"] not in folded:
            folded[p["check"]] = {**p, "items": list(p["items"]), "n": 1}
            out.append(folded[p["check"]])
        else:
            f = folded[p["check"]]
            f["items"] += [i for i in p["items"] if i not in f["items"]]
            f["n"] += 1
    for f in folded.values():
        n = f.pop("n")
        if n > 1:
            more = ", …" if len(f["items"]) > 12 else ""
            f["note"] = (f"{n} warnings of this kind, e.g. {f['note']}"
                         + (f" (items: {', '.join(f['items'][:12])}{more})"
                            if f["items"] else ""))
    for i, p in enumerate(out, 1):
        p["ref"] = f"P{i}"
    return out


#: the stage-2 checks' own words in a note, as the rubric names them; no
#: multiplier (G9 REV-15: the reviewer names steps, never numbers)
_NOTE_WORDS = [
    (r"NOT confirmed\s*—\s*advisory only:\s*", ""),     # the entry's tag says it
    (r"advisory \(for the whole-case review\):\s*", ""),
    (r"judge landed (\d+) bands? from gold", r"read \1 steps from its number"),
    (r"\bevidence text\b", "report"),
    (r"\bgraded at [\d.]+x\b", "read off its number"),
    (r"\s*\([\d.]+x\)", ""),
    (r"\bgold\b", "its number"),
    (r"\bbands\b", "steps"), (r"\bband\b", "step"),
    (r"\bCO-PARENT blurbs\b", "starting-credence texts of one outcome's causes"),
    (r"\bblurbs\b", "starting-credence texts"), (r"\bblurb\b", "starting-credence text"),
]


def _plain_note(note):
    for pat, rep in _NOTE_WORDS:
        note = re.sub(pat, rep, note)
    return note.strip()


def findings_list_text(plist):
    if not plist:
        return "(none)"
    screens = {det.name for det in SCREENS}
    lines = []
    for p in plist:
        tag = ("found by a word screen, left unfixed"
               if p["status"] == "residual" and p["check"] in screens else
               {"residual": "confirmed, left unfixed",
                "advisory": "not confirmed by a second reading",
                "warning": "a warning"}.get(p["status"], p["status"]))
        ro = (" — compares whole branches: only a claim edit on the quoted words "
              "carrying the tie acts on it" if p["record_only"] else "")
        lines.append(f"{p['ref']} [{', '.join(p['items']) or '-'}] {_plain_note(p['note'])} "
                     f"({tag}){ro}")
    return "\n".join(lines)
