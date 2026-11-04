"""Stage 3: the whole-graph review (graph-review spec, draft 10).

After the decoration pipeline has finished, one model reads the WHOLE
decorated graph against the rubric (nl_wrapper/graph-review-rubric.md) with the
pipeline's own unresolved findings, and picks one edit per finding from a
fixed catalogue. Code pre-screens the plan (legality, merging,
contradictions, limits by priority), asks a permission check per edit,
stages each edit on a working copy, writes the texts it needs, and commits
it only when everything it needs succeeded. Then, in parallel and
independently, every pipeline check runs once over the whole new graph
(the sweep) and a COLD REVIEW (rubric Part A alone, no pipeline findings)
reads the new graph. That is one round; the review runs again on its own
output (`review_rounds`). The review of the whole structure is the last
round's: its reviewed graph and every finding still standing.

Two principles govern every edit (user rulings): INTERNAL CONSISTENCY of
the invented world, and NUMBERS FIRST — fit the number to the text; text is
changed only when no number edit resolves the finding.

Entry points: `review_rounds` (in-process, from `pipeline.run(...,
review=True)`; one round is `review_decoration`) and `review_folder` /
`python -m nl_wrapper.review <run folder>` over a finished run (rebuilt
from its checkpoint).
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import random
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

from . import calibration as C
from . import causal_graph, describe, gating, pf_core, reasons, review_issues, slots
from . import qc as qc_checks
from .decoration import (
    DETS,
    GATES,
    KEEP,
    NODE_GATES,
    STEP1_DETS,
    TEXT_DETS,
    TEXT_GATES,
    structure_qc_report,
)
from .schemas import (
    ClaimEditCheck,
    ColdReviewResult,
    ConfirmVerdict,
    EditedClauses,
    MergeResult,
    PermissionVerdict,
    ReviewAction,
    ReviewResult,
    StanceList,
)
from .util import trunc as _trunc

# ── the catalogue and its limits (spec §6, §7) ─────────────────────────────

NUMBER_ACTIONS = ("shift_weight", "swap_weights", "shift_report",
                  "flip_sign", "flip_report")
#: `align_links` (user, 2026-11-05): two link accounts of one outcome that
#: assume opposite things about one unstated fact, rewritten together on the
#: one fact the reviewer names (`shared_fact`); rewritten one at a time, each
#: read fine on its own and the clash stayed (Junction 9 n8/n10 -> n9, all
#: eight rounds)
EDGE_TEXT_ACTIONS = ("regen_relation", "regen_gate_text", "regen_part_text",
                     "regen_report_effect", "align_links")
RESTRICTED_ACTIONS = ("regen_credence", "regen_observation", "rewrite_claim", "replace_fact",
                      "rewrite_definition")
STRUCTURE_ACTIONS = ("add_edge", "delete_edge", "delete_node", "delete_part",
                     "delete_gate")
ALL_ACTIONS = (*NUMBER_ACTIONS, *EDGE_TEXT_ACTIONS, *RESTRICTED_ACTIONS,
               *STRUCTURE_ACTIONS, "record")

#: structure edits the review CARRIES OUT (2026-10-27); `delete_edge`,
#: `delete_part` and `delete_gate` stay proposals (a delete_gate's gate-text
#: rewrite runs)
STRUCTURE_EXECUTED = ("add_edge", "delete_node")
LIMITS = {"number": 10, "restricted": 5, "structure": 2}
#: every edit that changes the model (a number or structure edit) keeps
#: every starting credence (R2); the most ALL the review's model edits, every
#: round together, may move the hypothesis's full-reveal credence, in bits
#: of log-odds against the pipeline's graph — beyond it the unit fails and
#: the finding's text edit is tried instead. History: a per-unit limit of
#: 0.5 (2026-10-28), then 1.0, then dropped (user, 2026-11-02: the
#: three-round Junction 9 run refused the n9->n0 swap at 1.11 bits while all
#: three rounds together had moved 0.06); the total is 1.5 so edits can push
#: and pull on it — lower it if the rounds spend it in one direction
MODEL_MAX_TOTAL_BITS = 1.5
#: rounds (user, 2026-11-02): the review runs again on its own output, at
#: most this many times (`review_rounds`; the stopping rules there)
ROUNDS = 2                        # user, 2026-11-02 (3 at first)
#: how often one text element may be rewritten, every round together
#: (churn: Junction 9's n7 gate text was rewritten three runs running)
REWRITE_CAP = 3
#: an identical edit refused (by the permission check) or failed in this
#: many earlier rounds is recorded, not tried again
DEAD_END_CAP = 2
#: categories the review records but never edits (user rulings: era
#: 2026-10-26; insinuation 2026-10-28, advisory until we see how often it
#: is raised)
RECORD_ONLY_CATEGORIES = ("era", "insinuation")
K_SHIFT = 2                       # a link's target band at most 2 steps away
#: a report's: at most 4 (user, 2026-11-02). A report's reading follows its
#: observation, not its scale word: Junction 9's n14 (weak) and n4
#: (moderate) read dramatic once their strength sentences carried no
#: invented discount — beyond any 2-step target
K_SHIFT_REPORT = 4
SIZE_CAP = 50                     # claims; reports do not count
SEVERITY_RANK = {"critical": 0, "major": 1, "minor": 2}
#: zero-call screens re-run on the final text at R0 (no stale ledger)
_SCREENS = DETS
#: pipeline checks whose findings compare whole strands: shown, record-only
RECORD_ONLY_CHECKS = ("cluster_gate",)
#: pipeline checks kept OUT of the reviewer's ledger: plan fidelity measures
#: drift from the stage-1 plan, which no judge sees (Junction 9 report-only
#: replay, 2026-10-30: both entries dismissed as "not a judging defect"); it
#: stays in the QC report
LEDGER_EXCLUDED_CHECKS = ("plan_fidelity_gate",)
#: weights of the change-size count (spec §7.2): a number or an edge text
#: is 1, a claim-side text 3 (other texts were written against it)
W_NUMBER, W_EDGE, W_CLAIM_SIDE = 1, 1, 3
#: sizes of the structure proposals (user's figures; proposals only in v1)
STRUCTURE_SIZE = {"add_edge": 4, "delete_edge": 4, "delete_gate": 5,
                  "delete_node": 6, "delete_part": 6}

BAND_NAMES = tuple(b[2] for b in C.FACTOR_BINS)

RUBRIC_PATH = Path(__file__).resolve().parent / "graph-review-rubric.md"


def rubric(part="A"):
    """The rubric text: Part A (judging, every review) or "AB" (judging +
    the editing actions, the editing review only)."""
    text = RUBRIC_PATH.read_text()
    # the title and draft note are for the document's maintainers, not the
    # model: the prompt starts at Part A
    text = text[text.index("# Part A"):]
    head, sep, b = text.partition("\n# Part B")
    if part == "A":
        return head.strip().rstrip("-").strip()
    return (head + sep + b).strip()


# ── bands and numbers ───────────────────────────────────────────────────────

def band_index(name):
    """The FACTOR_BINS index of a scale word, or None."""
    name = (name or "").strip().lower()
    for i, n in enumerate(BAND_NAMES):
        if n == name:
            return i
    return None


def link_band(edge):
    """The band index of a skeleton edge's stronger half (qc's definition)."""
    return qc_checks.link_strength_band(edge)


def report_band(lr):
    """(direction, band index) of a report's LR+."""
    return C.factor_bin_index(lr)


def band_factor(index, rng):
    """A factor NEAR the band's median (its measured representative), with
    noise drawn uniformly in log space within ±1/2 of the distance from the
    median to the nearer band edge (user, 2026-10-23), so it never leaves the
    band. The open top band draws within ×0.8–×1.25 of its median."""
    lo, hi, _name, _words, rep = C.FACTOR_BINS[index]
    if math.isinf(hi):
        f = rep * math.exp(rng.uniform(math.log(0.8), math.log(1.25)))
        return max(f, lo * 1.0001)
    dist = min(math.log(rep) - math.log(lo), math.log(hi) - math.log(rep))
    f = rep * math.exp(rng.uniform(-0.5, 0.5) * dist)
    return min(max(f, lo * 1.0001), hi * 0.9999)


def item_rng(seed, key):
    """A per-item RNG seeded by the run's seed and the item (reproducible)."""
    h = hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()
    return random.Random(int(h[:16], 16))


def weight_for_factor(factor, q, sign):
    """The weight (bits) whose STRONGER half is `factor` for a cause of
    implicit prior `q`: up = 2^((1−q)w), 1/down = 2^(qw)."""
    m = max(q, 1.0 - q) or 1.0
    return math.copysign(math.log2(factor) / m, sign)


# ── the state the review works on ───────────────────────────────────────────

@dataclass
class History:
    """What one round leaves the next (user, 2026-11-02). Per-round
    bookkeeping (the one rewrite per element, the limits) starts afresh
    each round; this does not."""
    round: int = 1
    #: the most rounds this review may run (`review_rounds`); the round
    #: equal to it is the last
    of: int = 1
    #: the hypothesis's full-reveal credence on the pipeline's graph (the
    #: total budget is measured against it)
    h_start: float = None
    #: text element key -> committed rewrites, every round together
    rewrites: dict = field(default_factory=dict)
    #: number quantity ("w", x, y) / ("r", x) -> [(round, action type,
    #: +1 stronger / -1 weaker / 0)]: no later round reverses a move
    moves: dict = field(default_factory=dict)
    #: (type, items, to_band) -> [(round, why)]: edits refused by the
    #: permission check or failed
    dead_ends: dict = field(default_factory=dict)
    #: claim -> {"round", "before", "after"}: the stage-1 plan entries the
    #: review replaced (the plan follows the review)
    plan_edits: dict = field(default_factory=dict)
    #: number-fitted items (their band words are left by design)
    fitted: set = field(default_factory=set)
    #: every round's edited items and committed edits (the reviewed
    #: document's markers)
    edited: set = field(default_factory=set)
    edits: list = field(default_factory=list)
    #: per round: its findings' outcomes and its committed edits, for the
    #: next editing review to read
    rounds: list = field(default_factory=list)


@dataclass
class ReviewState:
    """One review: the live Decoration `d`, the committed document text
    (`doc`; every edit is staged on a fresh copy of it), and the bookkeeping
    of what was edited."""
    d: object
    doc: str
    seed: int = 0
    log: object = print
    edited: set = field(default_factory=set)      # ("node"|"edge"|"evidence", ref)
    fitted: set = field(default_factory=set)      # number-fitted text items
    record_only_pairs: list = field(default_factory=list)
    #: every finding about a text element, labelled by severity: the ONE
    #: rewrite of that element in the round reads all of them
    notes: dict = field(default_factory=dict)
    #: the text elements already rewritten this round (committed units)
    written: set = field(default_factory=set)
    _unit_written: set = field(default_factory=set)
    #: the link accounts the current unit wrote (the mechanism re-check)
    _unit_links: set = field(default_factory=set)
    edits: list = field(default_factory=list)     # metadata.review edits
    #: how each rewritten claim was edited: "passage" or "whole"
    claim_modes: dict = field(default_factory=dict)
    #: each rewritten claim's edit check: {"kind", "new_words"}
    claim_checks: dict = field(default_factory=dict)
    #: the hybrid step 1's record: the cold review, the merge, and
    #: each confirmed finding ({id: {"real", "severity", …}})
    hybrid: dict = None
    #: what the report check read for a report whose rewritten strength
    #: sentence left it off its number (the factor a shift then targets)
    report_readings: dict = field(default_factory=dict)
    #: the hypothesis's full-reveal credence as the review found it, and
    #: after the committed units (None until a model edit is measured)
    h_start: float = None
    h_now: float = None
    #: the pipeline's final QC section (the sweep carries its verdicts on
    #: what it does not re-judge)
    pre_final: dict = field(default_factory=dict)
    #: what earlier rounds left (a fresh one for a single round)
    history: History = field(default_factory=History)

    @property
    def client(self):
        return self.d.client

    def say(self, line):
        self.d.lines.append(line)
        self.log(f"    {line}")


def _q(d, nid):
    """A cause's implicit prior as the skeleton's factors encode it."""
    for e in d.graph["edges"]:
        if e["source"] == nid and e.get("up") and e.get("down") and e["up"] != e["down"]:
            w = math.log2(e["up"] / e["down"])
            if w:
                return math.log2(e["down"]) / -w
    return causal_graph.Q_DEFAULT


def _hyp(d):
    return d.hyp_id


def _gate_key(d, g, y):
    """The (gate, source, target) key of gate `g` on a link into `y`."""
    for key in d.gate_keys:
        if key[0] == g and key[2] == y:
            return key
    return None


def _whole_of(d, part):
    for w, ps in d.parts_of.items():
        if part in ps:
            return w
    return None


def _links_at(d, x):
    """Every causal link with `x` at one end (skeleton keys)."""
    return [k for k in d.emap if x in k]


def _gate_cluster(d, g):
    """The claims of gate `g`'s cluster (its tag and tags nested under it)."""
    tag = next((n.get("cluster") for n in d.graph["nodes"] if n["id"] == g), None)
    if tag is None:
        return {g}
    return {n["id"] for n in d.graph["nodes"]
            if n.get("cluster") == tag or str(n.get("cluster", "")).startswith(f"{tag}.")}


# ── R0: the findings list and the legality index ────────────────────────────

def _item_label(kind, ref):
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
    never in one total with the critical and major ones (user, 2026-11-04)."""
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


def _not_a_defect(check, f):
    """Warnings the independent reviews and the pipeline agree are not
    defects (review handoff 2026-11-02, §3), kept out of the ledger: an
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
    from .pipeline import _issue_targets
    out = []

    def add(check, f, status):
        if _not_a_defect(check, f):
            return
        if isinstance(f, dict):
            note = (f.get("note") or f.get("carrier") or f.get("phrase")
                    or f.get("kind") or "flagged")
        else:
            note = "flagged"
        items = [_item_label(k, r) for k, r in _issue_targets(check, f)]
        out.append({"ref": f"P{len(out) + 1}", "check": check, "status": status,
                    "items": items, "note": " ".join(str(note).split()),
                    "record_only": check in RECORD_ONLY_CHECKS})

    gl = d.glossary
    for det in _SCREENS:
        for f in d.try_(f"review screen {det.name}", lambda det=det: det.check(d, gl), []) or []:
            add(det.name, f, "residual")
        if det.warnings:
            for f in d.try_(f"review screen {det.name} warnings",
                            lambda det=det: det.warnings(d, gl), []) or []:
                add(det.name, f, "warning")
    for g in GATES:
        if g.report_key in LEDGER_EXCLUDED_CHECKS:
            continue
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
    return _tidy_ledger(out)


#: words a shared phrase may consist of without being a finding: the scale
#: vocabulary and the stance furniture every starting-credence text carries
_SCALE_WORDS = frozenset(
    w for b in (*C.CREDENCE_BINS, *C.FACTOR_BINS) for phrase in (b[2], *b[3])
    for w in phrase.lower().split()) | frozenset("""
    a an the this that it is be to of in at on from for as by with going start
    outset begin beginning first starting out very not has have its claim
    likely unlikely chance even possible plausible""".split())
_SHARED_RE = re.compile(r"share the wording '([^']*)'")


def _tidy_ledger(entries):
    """Drop the variety warnings whose shared phrase is only scale wording
    (2026-10-26: 24 of 38 ledger entries on opus-16-oct — endorsed there,
    dismissed on 19-oct; no reviewer can act on them), then fold every
    remaining WARNING of one check into one entry, and renumber."""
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
            f["note"] = (f"{n} warnings of this kind, e.g. {f['note']} "
                         f"(items: {', '.join(f['items'][:12])}{more})")
    for i, p in enumerate(out, 1):
        p["ref"] = f"P{i}"
    return out


def findings_list_text(plist):
    if not plist:
        return "(none)"
    lines = []
    for p in plist:
        tag = {"residual": "confirmed, left unfixed",
               "advisory": "NOT confirmed by a second reading",
               "warning": "a warning"}.get(p["status"], p["status"])
        ro = (" — compares whole branches: only a claim edit on the quoted words "
              "carrying the tie acts on it" if p["record_only"] else "")
        lines.append(f"{p['ref']} [{', '.join(p['items']) or '-'}] {p['note']} "
                     f"({tag}){ro}")
    return "\n".join(lines)


def legality(d):
    """Per-item legality facts the reviewer's plan must respect (and the
    pre-screen enforces): {"claims": {...}, "links": {...}, "reports": {...},
    "definitions": {...}, "gates": {...}}."""
    hyp = _hyp(d)
    nodes = {n["id"]: n for n in d.graph["nodes"]}
    parents, children = {n: [] for n in nodes}, {n: [] for n in nodes}
    for (s, t) in d.emap:
        parents[t].append(s)
        children[s].append(t)
    gate_nodes = {k[0] for k in d.gate_keys}
    gated = {(k[1], k[2]): k[0] for k in d.gate_keys}
    claims = {}
    for nid, n in nodes.items():
        role = ("hypothesis" if nid == hyp else
                "gate condition on " + ", ".join(
                    f"{k[1]}->{k[2]}" for k in d.gate_keys if k[0] == nid)
                if nid in gate_nodes else
                f"definition whole ({', '.join(d.parts_of[nid])})" if nid in d.parts_of else
                f"part of {_whole_of(d, nid)}" if _whole_of(d, nid) else "claim")
        claims[nid] = {"branch": n.get("cluster", ""), "role": role,
                       "parents": sorted(parents[nid]), "children": sorted(children[nid]),
                       "restricted_ok": nid != hyp}
    links = {}
    for (s, t), e in d.emap.items():
        b = link_band(e)
        same_sign = [x for x in parents[t] if x != s and (s, t) in d.emap
                     and (x, t) in d.emap
                     and (d.emap[(x, t)]["up"] > 1) == (e["up"] > 1)]
        links[(s, t)] = {"band": BAND_NAMES[b] if b is not None else None,
                         "direction": "promotes" if e["up"] > 1 else "inhibits",
                         "swap_with": sorted(same_sign),
                         "align_with": sorted(x for x in parents[t] if x != s
                                              and (s, t) in d.relations
                                              and (x, t) in d.relations),
                         "gated_by": gated.get((s, t)),
                         "touches_hypothesis": hyp in (s, t)}
    reports = {}
    for nid, ev in (d.graph.get("evidence") or {}).items():
        if ev.get("p_if") is None or nid not in nodes:
            continue
        dr, bi = report_band(ev["lr_plus"])
        reports[nid] = {"band": BAND_NAMES[bi], "direction":
                        "supports its claim" if dr == "up" else "counts against its claim"}
    defs = {w: {"operator": next((c.get("operator") for c in d.graph.get("conjunctions") or []
                                  if c["target"] == w), None),
                "parts": list(ps), "delete_part_proposable": len(ps) >= 3}
            for w, ps in d.parts_of.items()}
    gates = {k[0]: {"link": f"{k[1]}->{k[2]}", "cluster": sorted(_gate_cluster(d, k[0])),
                    "delete_gate_proposable": len(_gate_cluster(d, k[0])) == 1}
             for k in d.gate_keys}
    return {"claims": claims, "links": links, "reports": reports,
            "definitions": defs, "gates": gates}


def legality_text(leg):
    out = ["CLAIMS (id: branch; role; parents → children):"]
    for nid, c in leg["claims"].items():
        extra = "" if c["restricted_ok"] else "; NO restricted edits (the hypothesis)"
        out.append(f"  {nid}: branch {c['branch'] or '-'}; {c['role']}; "
                   f"{', '.join(c['parents']) or '-'} → {', '.join(c['children']) or '-'}{extra}")
    out.append(f"CAUSAL LINKS (number edits allowed on every one, the hypothesis's included; "
               f"shift_weight at most {K_SHIFT} steps):")
    for (s, t), lk in leg["links"].items():
        sw = (f"; swap_weights with {', '.join(lk['swap_with'])}" if lk["swap_with"]
              else "; no swap partner (no same-direction co-cause)")
        gt = f"; controlled by gate {lk['gated_by']} (cannot be deleted)" if lk["gated_by"] else ""
        al = (f"; align_links with {', '.join(lk['align_with'])}"
              if lk.get("align_with") else "")
        out.append(f"  {s}->{t}: {lk['direction']}, {lk['band']}{sw}{al}{gt}")
    out.append(f"REPORTS (shift_report / flip_report on every one; shift_report at most "
               f"{K_SHIFT_REPORT} steps):")
    for nid, r in leg["reports"].items():
        out.append(f"  report of {nid}: {r['direction']}, {r['band']}")
    if leg["definitions"]:
        out.append("DEFINITIONS:")
        for w, df in leg["definitions"].items():
            out.append(f"  {w} = {df['operator']}({', '.join(df['parts'])}); "
                       + ("delete_part may be proposed" if df["delete_part_proposable"]
                          else "delete_part NOT legal (two parts)"))
    if leg["gates"]:
        out.append("GATES:")
        for g, gi in leg["gates"].items():
            out.append(f"  {g} on {gi['link']}; cluster {', '.join(gi['cluster'])}; "
                       + ("delete_gate may be proposed" if gi["delete_gate_proposable"]
                          else "delete_gate NOT legal (other claims in its cluster)"))
    out.append("NUMBER EDITS: critical or major findings only.")
    out.append("STRUCTURE EDITS: add_edge and delete_node are CARRIED OUT (critical or "
               "major findings; legality is checked in code); delete_edge, delete_part "
               "and delete_gate are proposals only.")
    out.append(f"NUMBER AND STRUCTURE EDITS together (earlier rounds' included) may move "
               f"the hypothesis's credence where the game ends by at most "
               f"{MODEL_MAX_TOTAL_BITS} bits; an edit beyond that is refused and the text "
               f"is fitted to the number instead.")
    return "\n".join(out)


# ── prompts ─────────────────────────────────────────────────────────────────

_OUTPUT_EDIT = """\
OUTPUT. Return:
- verdict: "ready" or "not_ready";
- case_map_notes: a short map of the branches;
- findings_list: one entry per automated finding P1, P2, … with stance
  "endorse" or "dismiss" and a reason;
- findings: your findings. Each has an id (F1, F2, …), severity
  (critical / major / minor), category, items (claim ids and "x->y" links),
  quote (the words at fault), why_it_misleads, summary (ONE plain sentence
  saying what is wrong, for a reader who never saw this rubric: item ids
  allowed, no rubric terms), ONE action and an optional
  fallback (used only if the action is refused; leave its type empty for
  none). An action has `type` (one of the actions in Part B), `items` in the
  action's order, `to_band` for a shift (a scale word), `direction` for
  add_edge, `shared_fact` for align_links (the one fact both accounts take
  as given), `also_resolves` (other finding ids, for a structure proposal)
  and a rationale. Use type "record" for minor findings no link-text
  rewrite fixes, for era and insinuation findings, and for anything the
  actions cannot fix. Name scale words, never numbers.
Action item orders: shift_weight / flip_sign / regen_relation / add_edge /
delete_edge: [cause, outcome]; swap_weights / align_links: [outcome,
cause_a, cause_b];
shift_report / flip_report / regen_report_effect / regen_credence /
regen_observation / rewrite_claim / replace_fact / delete_node: [claim];
regen_gate_text: [gate, outcome]; regen_part_text: [part, whole];
rewrite_definition: [the whole or the part to rewrite]; delete_part:
[part]; delete_gate: [gate]; record: []."""

_OUTPUT_COLD = """\
OUTPUT. Return a verdict ("ready" / "not_ready"), a short map of the
branches, and your findings: id, severity, category, items, quote,
why_it_misleads and summary (ONE plain sentence saying what is wrong, for a
reader who never saw this rubric: item ids allowed, no rubric terms).
Propose no edits."""


def review_system():
    return rubric("AB") + "\n\n" + _OUTPUT_EDIT


def cold_system():
    return rubric("A") + "\n\n" + _OUTPUT_COLD


def review_message(doc, plist, leg, earlier=""):
    return ("THE CASE — the decorated graph JSON:\n" + _compact(doc)
            + (f"\n\n{earlier}" if earlier else "")
            + "\n\nAUTOMATED READERS' FINDINGS (stance required on each):\n"
            + findings_list_text(plist)
            + "\n\nLEGALITY INDEX:\n" + legality_text(leg))


def cold_message(doc):
    return "THE CASE — the decorated graph JSON:\n" + _compact(doc)


def _compact(doc):
    return json.dumps(json.loads(doc), separators=(",", ":"), ensure_ascii=False)


PERMISSION_TASK = """\
You are the PERMISSION CHECK for one proposed edit to the case below. The
editing review found a problem and proposes ONE edit. Answer, reading the
whole case:
- defect_real: is the problem real, judged by the rubric above?
- edit_fixes_it: does the proposed edit fix it?
- creates_problem: would the edit create another problem anywhere in the
  case (a contradiction, a new hidden link, a strength that now reads
  wrong elsewhere)?
- sign_mismatch_clear: for a flip only — read the text WITH ITS CLAIMS; is
  there a CLEAR mismatch between the direction it conveys and the number?
  (For any other edit answer true.)
Give a one-paragraph reason."""


def permission_system(doc):
    return (rubric("A") + "\n\n" + PERMISSION_TASK
            + "\n\nTHE CASE — the decorated graph JSON:\n" + _compact(doc))


EDIT_SYSTEM = """\
You make ONE MINIMAL EDIT to an existing text of a fictional case file.
Keep the text as it is — its account, its facts, its wording — and change
only what the instruction names. Never add a new fact, actor, record or
number; never mention another claim of the case.
""" + reasons.PLAIN_LANGUAGE_RULE + """
Return only the fields asked for; leave the others empty."""


# ── step 1: the review call ─────────────────────────────────────────────────

def run_review(client, doc, plist, leg, earlier=""):
    return client.structured(kind="review", schema=ReviewResult,
                             system=review_system(),
                             user=review_message(doc, plist, leg, earlier))


def earlier_rounds_text(h):
    """What earlier rounds did, for the editing review and the merge (user,
    2026-11-02): the case it reads is their result. Their committed edits,
    and the findings they left unedited with the reason, so a dead end is
    not proposed again and a settled edit is not undone."""
    if not h.rounds:
        return ""
    out = [f"EARLIER ROUNDS — this case was already reviewed and edited {len(h.rounds)} "
           f"time(s); the case above is the result. Never propose an edit that undoes an "
           f"earlier round's edit (a shift back, a second flip, the same swap); propose "
           f"again an edit an earlier round refused or could not carry out only if the "
           f"case has changed so that it would now work. Earlier findings are context, not "
           f"findings of yours: raise a problem only as the case now stands."]
    for r in h.rounds:
        out.append(f"Round {r['round']}:")
        for f in r["findings"]:
            out.append(f"  - ({f['severity']}, {f['category']}) [{', '.join(f['items'])}] "
                       f"{_trunc(f['why'], 220)} — {f['action'] or 'record'}: {f['outcome']}"
                       + (f" ({_trunc(f['reason'], 160)})" if f.get("reason")
                          and f["outcome"] != "fixed" else ""))
    return "\n".join(out)


#: the cold read's call kinds, each with its own effort (`client.KIND_EFFORT`;
#: user, 2026-11-05). The effort test (runs/effort-test-2026-11-05, Junction
#: 9, five cold reads an arm) found medium as good on confirmed critical and
#: major findings per read (median 4 and 4) at under half the time (137 s
#: vs 299 s) and a third of the output tokens, but less steady on any one
#: issue (n14's report: 5 of 5 high reads, 3 or 4 of 5 medium). So every
#: cold read runs at medium except the LAST round's cold review after the
#: edits, which the outsider issues file is built from: high. A review that
#: stops early (`stop_reason`) keeps its medium one as the last.
COLD_KIND, COLD_KIND_LAST = "review_cold", "review_cold_last"


def run_cold_review(client, doc, kind=COLD_KIND):
    return client.structured(kind=kind, schema=ColdReviewResult,
                             system=cold_system(), user=cold_message(doc))


# ── step 1, hybrid (user, 2026-11-02) ───────────────────────────────────────
# One full read finds about half the problems (Junction 9: four reads, ~23
# distinct issues, 11-13 each), and severity drifts between reads. So two
# reads run side by side — the editing review (with the pipeline's
# findings) and a cold review (rubric Part A only, no findings) — one call
# merges them, and every critical or major finding that proposes an edit
# is confirmed by separate judgments before any edit is planned.

MERGE_TASK = """\
You are merging two reviews of the case below. The EDITING REVIEW's
findings carry their edits. The COLD REVIEW judged the same case without
the automated findings and proposed no edits. For each finding of the
cold review:
- if the editing review already raised the same defect (the same items
  and the same problem, however worded), list it in `duplicates` with the
  editing finding it matches; when the cold review rated it MORE severe
  than the editing review did, also give in that link the ONE action (and
  an optional fallback) you would choose at the cold review's severity, by
  Part B of the rubric and the legality index — the severity is then
  judged separately; otherwise leave the link's action empty;
- otherwise add it to `added` as a finding of the editing review would be:
  id X1, X2, …; severity, category, items, quote, why_it_misleads and
  summary as the cold review gave them (correct only an id or an obvious slip); ONE
  action and an optional fallback, chosen by Part B of the rubric and the
  legality index exactly as the editing review chooses them.
Every cold-review finding appears exactly once, in one list or the other."""

CONFIRM_TASK = """\
You are CONFIRMING one finding a reviewer raised about the case below,
reading the whole case yourself by Part A of the rubric above. Answer:
- real: is the defect real — would a careful judge be misled as the
  finding says, or does the world contradict itself? Judge the case as
  it stands, not the reviewer's wording of the problem;
- severity: when real, its severity by A5 (critical / major / minor);
- reason: one paragraph."""


def merge_system(doc):
    return review_system() + "\n\n" + MERGE_TASK


def _finding_lines(fs, with_action):
    out = []
    for f in fs:
        line = (f"{f.id} ({f.severity}, {f.category}) [{', '.join(f.items)}]: "
                f"{f.why_it_misleads} — quoted: \"{f.quote}\"")
        if with_action and getattr(f, "action", None) and f.action.type:
            line += f" — action: {f.action.type} {list(f.action.items)}"
        out.append("- " + line)
    return "\n".join(out) or "(none)"


def run_merge(client, doc, leg, editing, cold, earlier=""):
    user = (review_message(doc, [], leg, earlier).split("\n\nAUTOMATED READERS")[0]
            + "\n\nLEGALITY INDEX:\n" + legality_text(leg)
            + "\n\nTHE EDITING REVIEW'S FINDINGS:\n" + _finding_lines(editing.findings, True)
            + "\n\nTHE COLD REVIEW'S FINDINGS:\n" + _finding_lines(cold.findings, False))
    return client.structured(kind="review_merge", schema=MergeResult,
                             system=merge_system(doc), user=user)


def confirm_system(doc):
    return (rubric("A") + "\n\n" + CONFIRM_TASK
            + "\n\nTHE CASE — the decorated graph JSON:\n" + _compact(doc))


def _needs_confirming(f):
    edits = [a for a in (f.action, f.fallback) if a and a.type and a.type != "record"]
    return (f.severity or "").lower() in ("critical", "major") and bool(edits)


def confirm_findings(st, doc, findings, workers=8, *, only=False):
    """Each critical or major finding that proposes an edit, judged on its
    own: two judgments, a third when they split on whether it is real. A
    finding confirmed real takes the severity most of its confirming
    judgments gave (the milder on a tie); one not confirmed is recorded,
    never edited. Returns {finding id: record}; findings are changed in
    place (severity, or action and fallback set to record). `only`: judge
    exactly `findings` (proposing an edit or not, e.g. a cold review's)
    and change nothing in place."""
    system = confirm_system(doc)
    rank = {"critical": 0, "major": 1, "minor": 2}

    def judge(f):
        user = "THE FINDING:\n" + _finding_lines([f], False)
        if getattr(f, "action", None) is not None and f.action.type:
            user += f"\n\nThe reviewer proposes: {describe_action(f.action)}."

        def one():
            return st.client.structured(kind="review_confirm", schema=ConfirmVerdict,
                                        system=system, user=user)
        vs = [one(), one()]
        if vs[0].real != vs[1].real:
            vs.append(one())
        return vs

    todo = list(findings) if only else [f for f in findings if _needs_confirming(f)]
    failed = object()
    with ThreadPoolExecutor(max_workers=max(1, min(8, workers))) as ex:
        res = list(ex.map(lambda f: st.d.try_(f"confirm {f.id}", lambda: judge(f), failed),
                          todo))
    out = {}
    for f, vs in zip(todo, res):
        if vs is failed:
            vs, real = [], False
        else:
            real = sum(v.real for v in vs) * 2 > len(vs)
        sev = None
        if real:
            sevs = [(v.severity or "").lower() for v in vs if v.real
                    and (v.severity or "").lower() in rank]
            if sevs:
                best = max(sevs.count(s) for s in set(sevs))
                sev = max((s for s in set(sevs) if sevs.count(s) == best), key=rank.get)
        out[f.id] = {"real": real, "severity_before": f.severity,
                     "severity": sev or (f.severity if real else None),
                     "verdicts": [v.model_dump() for v in vs]}
        if only:
            continue
        out[f.id]["action_before"] = f.action.model_dump()
        if not real:
            why = ("no verdict" if not vs else
                   f"{sum(v.real for v in vs)} of {len(vs)} judgments found it real")
            f.action = ReviewAction(type="record", rationale=f"not confirmed: {why}")
            f.fallback = ReviewAction()
        elif sev:
            f.severity = sev
    return out


def _confirmation_note(st, fid):
    """One line on a finding's hybrid history, for the reports: where it
    came from (the cold review's additions are X…), whether the cold review
    rated it more severe, and how its confirmation went."""
    h = st.hybrid or {}
    bits = []
    if fid.startswith("X"):
        bits.append("from the cold review")
    for link in (h.get("merge") or {}).get("duplicates") or []:
        if link.get("same_as") == fid:
            bits.append("the cold review raised it too")
            break
    disp = (h.get("severity_disputes") or {}).get(fid)
    if disp:
        bits.append(f"the cold review rated it {disp['cold']}, the editing review "
                    f"{disp['editing']}: {disp['outcome']}")
    c = (h.get("confirmation") or {}).get(fid)
    if c:
        n = sum(v["real"] for v in c["verdicts"])
        if c["real"]:
            bits.append(f"confirmed {n} of {len(c['verdicts'])}"
                        + (f", {c['severity_before']} → {c['severity']}"
                           if c["severity"] != c["severity_before"] else ""))
        else:
            bits.append(f"NOT confirmed ({n} of {len(c['verdicts'])} found it real)")
    return "; ".join(bits)


def _escalate(editing, cold, merged):
    """Duplicates the cold review rated more severe: the editing finding
    takes the cold severity and, when it proposed no edit, the merge's edit
    for it — so the confirmation judges it. Returns {editing id: dispute}."""
    by_cold = {f.id: f for f in cold.findings}
    by_edit = {f.id: f for f in editing.findings}
    out = {}
    for link in merged.duplicates:
        c, e = by_cold.get(link.cold_id), by_edit.get(link.same_as)
        if c is None or e is None or e.id in out:
            continue
        rc = SEVERITY_RANK.get((c.severity or "").lower(), 3)
        if rc >= SEVERITY_RANK.get((e.severity or "").lower(), 3):
            continue
        out[e.id] = {"cold_id": c.id, "cold": c.severity.lower(), "editing": e.severity,
                     "action_before": e.action.model_dump(),
                     "fallback_before": e.fallback.model_dump()}
        e.severity = c.severity.lower()
        if not (e.action.type and e.action.type != "record") and link.action.type:
            e.action, e.fallback = link.action, link.fallback
    return out


def _settle_disputes(result, rec):
    """After the confirmation: a disputed finding confirmed at critical or
    major keeps the edit; otherwise its editing-review edit comes back (and
    the confirmation's severity, or the editing review's when not real)."""
    by_id = {f.id: f for f in result.findings}
    for fid, dsp in (rec.get("severity_disputes") or {}).items():
        f, c = by_id[fid], (rec.get("confirmation") or {}).get(fid)
        if c and c["real"] and (c["severity"] or "") in ("critical", "major"):
            dsp["outcome"] = f"confirmed {c['severity']}"
            continue
        if c is None:                    # no edit to confirm: nothing changes
            f.severity = dsp["editing"]
            dsp["outcome"] = "no edit proposed at the higher severity"
            continue
        f.action = ReviewAction.model_validate(dsp["action_before"])
        f.fallback = ReviewAction.model_validate(dsp["fallback_before"])
        if not c["real"]:
            f.severity = dsp["editing"]
        dsp["outcome"] = ("not confirmed real" if not c["real"]
                          else f"confirmed only {c['severity']}")


def hybrid_round1(st, doc, plist, leg, cold=None):
    """The editing review and the cold review in parallel, one merge, then
    the confirmation. `cold`: a cold review already made of this very case
    (a later round reuses the previous round's cold review after its edits:
    the same Part A read of the same text) — then only the editing review
    is called. A defect both raised, the cold review more severely, takes
    the cold review's severity and the merge's edit for it, and goes to the
    confirmation, which decides (user, 2026-11-02: Junction 9's n7 report
    was major in every cold review and minor in every editing review, so
    never edited). Returns (ReviewResult with the merged findings, the
    hybrid record) or (None, record) when the editing review failed."""
    d = st.d
    earlier = earlier_rounds_text(st.history)
    reused = cold is not None
    with ThreadPoolExecutor(max_workers=2) as ex:
        f_edit = ex.submit(lambda: d.try_("whole-graph review", lambda: run_review(
            st.client, doc, plist, leg, earlier)))
        f_cold = None if reused else ex.submit(lambda: d.try_(
            "cold review", lambda: run_cold_review(st.client, strip_for_cold(doc))))
        editing, cold = f_edit.result(), (cold if reused else f_cold.result())
    rec = {"editing_findings": severity_counts(editing.findings) if editing else None,
           "cold": cold.model_dump() if cold else None,
           "cold_reused": reused}
    if editing is None:
        return None, rec
    st.say(f"review step 1: editing review {counts_text(editing.findings)}, "
           f"cold review {counts_text(cold.findings) if cold else 'failed'}"
           + (" (the previous round's, after its edits)" if reused else ""))
    added = []
    if cold is not None and cold.findings:
        merged = d.try_("review merge", lambda: run_merge(st.client, doc, leg, editing, cold,
                                                          earlier))
        if merged is not None:
            taken = {f.id for f in editing.findings}
            for f in merged.added:
                if f.id in taken:
                    f = f.model_copy(update={"id": f"X{len(added) + 1}"})
                added.append(f)
                taken.add(f.id)
            rec["merge"] = merged.model_dump()
            st.say(f"review merge: {len(merged.duplicates)} duplicate(s), "
                   f"{len(added)} added from the cold review")
            rec["severity_disputes"] = _escalate(editing, cold, merged)
    result = editing.model_copy(update={"findings": [*editing.findings, *added]})
    rec["confirmation"] = confirm_findings(st, doc, result.findings, workers=d.workers)
    _settle_disputes(result, rec)
    conf = rec["confirmation"]
    moved = sum(1 for c in conf.values() if c["real"] and c["severity"] != c["severity_before"])
    st.say(f"review confirmation: {sum(c['real'] for c in conf.values())} of {len(conf)} "
           f"confirmed, {moved} with a changed severity")
    return result, rec


# ── step 2: the pre-screen ──────────────────────────────────────────────────

@dataclass
class Planned:
    """One finding's chosen action after the pre-screen."""
    finding: object                 # ReviewFinding
    index: int                      # the reviewer's order
    action: object = None           # the ReviewAction taken (or None)
    status: str = "pending"         # pending / record / proposal / refused / ...
    reason: str = ""
    size: int = 0
    fallback_used: bool = False
    #: the finding's other legal candidates, tried in order when a model
    #: edit's unit fails (an add_edge chosen over a claim rewrite; a text
    #: rewrite when a number edit moves the hypothesis too far)
    alts: list = field(default_factory=list)
    #: the number moves a model edit makes ({quantity: (round, type, sign,
    #: swapped pair)}), read before it is staged
    moved: dict = field(default_factory=dict)

    @property
    def severity(self):
        return SEVERITY_RANK.get((self.finding.severity or "").lower(), 2)


def _kind(a):
    t = a.type
    if t in NUMBER_ACTIONS:
        return "number"
    if t in EDGE_TEXT_ACTIONS:
        return "edge_text"
    if t in RESTRICTED_ACTIONS:
        return "restricted"
    if t in STRUCTURE_ACTIONS:
        return "structure"
    if t == "record":
        return "record"
    return "unknown"


def _need(a, n):
    if len(a.items) != n:
        return f"{a.type} takes {n} item(s), got {list(a.items)}"
    return None


def check_action(st, a):
    """Legality of one action on the current graph, then against what
    earlier rounds did (`_across_rounds`): None (legal) or the reason it is
    refused."""
    return _check_static(st, a) or _across_rounds(st, a)


#: the text element each text or restricted action rewrites itself (the
#: rewrite cap is checked on it before any call)
_PRIMARY = {"regen_relation": "link", "regen_gate_text": "gate", "regen_part_text": "part",
            "regen_credence": "cred", "regen_report_effect": "report",
            "regen_observation": "report", "rewrite_claim": "claim", "replace_fact": "claim",
            "rewrite_definition": "claim"}


def _primary_key(st, a):
    kind, it = _PRIMARY.get(a.type), list(a.items)
    if kind == "link" and len(it) == 2:
        return ("link", *it)
    if kind == "gate" and len(it) == 2:
        k = _gate_key(st.d, *it)
        return ("gate", *k) if k else None
    if kind == "part" and len(it) == 2:
        return ("part", *it)
    if kind and len(it) == 1:
        return (kind, it[0])
    return None


def _move_sign(st, a, q):
    """+1 when the action makes quantity q stronger, -1 weaker, 0 neither
    (a flip, a swap, a structure edit)."""
    if a.type in ("shift_weight", "shift_report"):
        return 1 if (band_index(a.to_band) or 0) > _current_band(st, q) else -1
    return 0


def _across_rounds(st, a):
    """What earlier rounds settled (user, 2026-11-02): no edit reverses an
    earlier round's number edit (a shift back the other way, a second flip,
    the same swap again); no text is rewritten more than `REWRITE_CAP`
    times; an edit refused or failed in `DEAD_END_CAP` earlier rounds is not
    tried again. None, or the reason the action is refused."""
    h = st.history
    if a.type == "record":
        return None
    dead = h.dead_ends.get(_edit_sig(a)) or []
    if len(dead) >= DEAD_END_CAP:
        return (f"the same edit was refused or failed in {len(dead)} earlier rounds "
                f"(rounds {', '.join(str(r) for r, _w in dead)})")
    k = _primary_key(st, a)
    if k is not None and h.rewrites.get(k, 0) >= REWRITE_CAP:
        return (f"{_key_label(k)} was already rewritten {h.rewrites[k]} times "
                f"(at most {REWRITE_CAP})")
    for q, t in _touch_keys(st, a)[1].items():
        for r, t0, s0, pair in h.moves.get(q) or []:
            if t == t0 and t in ("flip_sign", "flip_report"):
                return f"round {r} already flipped it; a second flip would undo that"
            if t == t0 == "swap_weights" and tuple(sorted(a.items[1:])) == pair:
                return f"round {r} already swapped these two links; a second swap would undo that"
            s = _move_sign(st, a, q)
            if s and s0 and s != s0:
                return (f"round {r} moved it {'stronger' if s0 > 0 else 'weaker'}; moving it "
                        f"back would undo that")
    return None


def _edit_sig(a):
    return f"{a.type}|{','.join(a.items)}|{a.to_band or ''}"


def _key_label(k):
    return f"the {k[0]} text of {'/'.join(str(x) for x in k[1:])}"


def _record_round_moves(st, unit):
    """On commit: the unit's number moves and rewritten texts go into the
    history, so later rounds neither undo nor churn them."""
    h = st.history
    for p in unit:
        if _kind(p.action) not in ("number", "structure"):
            continue
        for q, t in p.moved.items():
            h.moves.setdefault(q, []).append(t)
    for k in st._unit_written:
        h.rewrites[k] = h.rewrites.get(k, 0) + 1


def _check_static(st, a):
    d, hyp = st.d, _hyp(st.d)
    t = a.type
    if t not in ALL_ACTIONS:
        return f"unknown action {t!r}"
    nodes = {n["id"] for n in d.graph["nodes"]}
    ev = d.graph.get("evidence") or {}
    if t == "record":
        return None
    if t in ("shift_weight", "flip_sign", "regen_relation"):
        if (bad := _need(a, 2)):
            return bad
        k = tuple(a.items)
        if k not in d.emap:
            return f"no causal link {k[0]}->{k[1]}"
        if t == "shift_weight":
            bi, cur = band_index(a.to_band), link_band(d.emap[k])
            if bi is None:
                return f"unknown scale word {a.to_band!r}"
            if cur is None or bi == cur:
                return "the target band equals the current band"
            if abs(bi - cur) > K_SHIFT:
                return f"{BAND_NAMES[cur]} → {a.to_band} is more than {K_SHIFT} steps"
        return None
    if t == "swap_weights":
        if (bad := _need(a, 3)):
            return bad
        y, x1, x2 = a.items
        if x1 == x2 or (x1, y) not in d.emap or (x2, y) not in d.emap:
            return f"{x1} and {x2} are not two causes of {y}"
        if (d.emap[(x1, y)]["up"] > 1) != (d.emap[(x2, y)]["up"] > 1):
            return "the two links run in opposite directions"
        return None
    if t == "align_links":
        if (bad := _need(a, 3)):
            return bad
        y, x1, x2 = a.items
        if x1 == x2 or (x1, y) not in d.relations or (x2, y) not in d.relations:
            return f"{x1} and {x2} are not two causes of {y} with written accounts"
        if not (a.shared_fact or "").strip():
            return "align_links needs the shared fact both accounts take as given"
        return None
    if t in ("shift_report", "flip_report", "regen_report_effect", "regen_observation"):
        if (bad := _need(a, 1)):
            return bad
        x = a.items[0]
        if x not in ev or ev[x].get("p_if") is None:
            return f"{x} has no report"
        if t == "shift_report":
            bi = band_index(a.to_band)
            _dr, cur = report_band(ev[x]["lr_plus"])
            if bi is None:
                return f"unknown scale word {a.to_band!r}"
            if bi == cur:
                return "the target band equals the current band"
            if abs(bi - cur) > K_SHIFT_REPORT:
                return f"more than {K_SHIFT_REPORT} steps"
        if t == "regen_observation" and x == hyp:
            return "no restricted edit on the hypothesis"
        return None
    if t == "regen_gate_text":
        if (bad := _need(a, 2)):
            return bad
        if _gate_key(d, *a.items):
            return None
        return f"no gate {a.items[0]} on a link into {a.items[1]}"
    if t == "regen_part_text":
        if (bad := _need(a, 2)):
            return bad
        if tuple(a.items) in d.conj_pairs:
            return None
        return f"{a.items[0]} is not a part of {a.items[1]}"
    if t in ("regen_credence", "rewrite_claim", "replace_fact"):
        if (bad := _need(a, 1)):
            return bad
        x = a.items[0]
        if x not in nodes:
            return f"no claim {x}"
        if x == hyp:
            return "no restricted edit on the hypothesis"
        if t == "replace_fact":
            # gate claims alone in their cluster only (user, 2026-11-04): a
            # new fact on a claim with causes and effects can break every
            # link it sits in while the numbers stay, and the cascade's
            # writers would explain the broken links away
            if not any(k[0] == x for k in d.gate_keys):
                return "replace_fact is for a gate claim only"
            if _gate_cluster(d, x) != {x}:
                return "replace_fact is for a gate claim alone in its cluster"
        return None
    if t == "rewrite_definition":
        if (bad := _need(a, 1)):
            return bad
        x = a.items[0]
        if x == hyp:
            return "no restricted edit on the hypothesis"
        if x not in d.parts_of and _whole_of(d, x) is None:
            return f"{x} is neither a definition's whole nor one of its parts"
        return None
    return None                     # structure: judged by check_proposal


def _direction(a):
    """An added link's direction, "promotes" or "inhibits" ("promoting",
    "raises", … read the same way); "" when neither."""
    w = (a.direction or "").strip().lower()
    return ("promotes" if w.startswith(("promot", "rais", "increas", "+")) else
            "inhibits" if w.startswith(("inhibit", "lower", "decreas", "-")) else "")


def _parts_joined(d, edges):
    """The definitions whose parts `edges` join by a directed path."""
    down = {}
    for e in edges:
        down.setdefault(e["source"], []).append(e["target"])
    out = set()
    for w, ps in d.parts_of.items():
        for p in ps:
            seen, stack = set(), list(down.get(p, []))
            while stack:
                v = stack.pop()
                if v in seen:
                    continue
                seen.add(v)
                if v in ps:
                    out.add(w)
                stack += down.get(v, [])
    return out


def check_proposal(st, a):
    """Legality of a STRUCTURE edit (G1–G5, spec §6.3) on the current
    graph — carried out for `STRUCTURE_EXECUTED`, recorded for the rest —
    plus, for the carried-out ones: an added link has a direction and a
    scale word and ends at a claim with causal weights, and no gated link
    is touched."""
    d, hyp = st.d, _hyp(st.d)
    t, it = a.type, list(a.items)
    nodes = {n["id"]: n for n in d.graph["nodes"]}
    undirected = {n: set() for n in nodes}
    for (s, tt) in d.emap:
        undirected[s].add(tt)
        undirected[tt].add(s)
    for c in d.graph.get("conjunctions") or []:
        for s in c["sources"]:
            undirected[s].add(c["target"])
            undirected[c["target"]].add(s)
    for g, s, tt in d.gate_keys:
        undirected[g].add(tt)
        undirected[tt].add(g)

    def connected_without(drop_nodes=(), drop_pairs=()):
        drop_nodes, drop_pairs = set(drop_nodes), {frozenset(p) for p in drop_pairs}
        seen, stack = set(), [hyp]
        while stack:
            v = stack.pop()
            if v in seen or v in drop_nodes:
                continue
            seen.add(v)
            stack += [w for w in undirected[v] if w not in seen and w not in drop_nodes
                      and frozenset((v, w)) not in drop_pairs]
        return seen == set(nodes) - drop_nodes

    if t == "add_edge":
        if len(it) != 2 or any(x not in nodes for x in it):
            return "add_edge takes two claims"
        x, y = it
        if hyp in (x, y):
            return "no link may be added at the hypothesis"
        cx, cy = nodes[x].get("cluster"), nodes[y].get("cluster")
        if cx is None or cx != cy:
            return "a link may be added only within one cluster"
        if (x, y) in d.emap or (y, x) in d.emap:
            return "the two claims are already linked"
        if any(x in k or y in k for k in d.gate_keys if k[0] in (x, y)):
            return "no link into or out of a gate condition"
        if y in d.parts_of:
            return "a definition's whole takes no causal link (its parts settle it)"
        if not _direction(a):
            return "add_edge needs direction \"promotes\" or \"inhibits\""
        if band_index(a.to_band) is None:
            return f"add_edge needs a scale word (got {a.to_band!r})"
        edges = [*d.graph["edges"], {"source": x, "target": y}]
        if _parts_joined(d, edges) - _parts_joined(d, d.graph["edges"]):
            return "the link would join two parts of one definition"
        # G1: y must not already reach x
        down = {s: [] for s in nodes}
        for (s, tt) in d.emap:
            down[s].append(tt)
        seen, stack = set(), [y]
        while stack:
            v = stack.pop()
            if v == x:
                return "the link would close a directed cycle"
            if v not in seen:
                seen.add(v)
                stack += down.get(v, [])
        return None
    if t == "delete_edge":
        if len(it) != 2 or tuple(it) not in d.emap:
            return "no such causal link"
        if any((k[1], k[2]) == tuple(it) for k in d.gate_keys):
            return "a gate-controlled link cannot be deleted"
        return None if connected_without(drop_pairs=[it]) else "the deletion would cut claims off"
    if t in ("delete_node", "delete_part", "delete_gate"):
        if len(it) != 1 or it[0] not in nodes:
            return f"{t} takes one claim"
        x = it[0]
        if x == hyp:
            return "the hypothesis cannot be deleted"
        if t == "delete_node" and (x in d.parts_of or _whole_of(d, x)
                                   or any(k[0] == x for k in d.gate_keys)):
            return "use delete_part / delete_gate for definitions and gates"
        if t == "delete_node" and any(x in (k[1], k[2]) for k in d.gate_keys):
            return "the claim is an end of a gate-controlled link"
        if t == "delete_part":
            w = _whole_of(d, x)
            if w is None:
                return f"{x} is not a definition part"
            if len(d.parts_of[w]) < 3:
                return "the whole would keep fewer than two parts"
        if t == "delete_gate":
            if not any(k[0] == x for k in d.gate_keys):
                return f"{x} is not a gate"
            if len(_gate_cluster(d, x)) != 1:
                return "the gate's cluster has other claims"
        drop = _gate_cluster(d, x) if t == "delete_gate" else {x}
        return None if connected_without(drop_nodes=drop) else "the deletion would cut claims off"
    return "not a structure action"


def _touch_keys(st, a):
    """The items an action touches (for merging), plus the number quantities
    it changes (for contradictions)."""
    d, t, it = st.d, a.type, list(a.items)
    keys, quants = set(), {}
    if t in ("shift_weight", "flip_sign", "regen_relation") and len(it) == 2:
        keys.add(("link", it[0], it[1]))
        if t == "flip_sign":
            keys |= {("gate",) + k for k in d.gate_keys if (k[1], k[2]) == tuple(it)}
        if t != "regen_relation":
            quants[("w", it[0], it[1])] = t
    elif t == "swap_weights" and len(it) == 3:
        y, x1, x2 = it
        keys |= {("link", x1, y), ("link", x2, y)}
        quants[("w", x1, y)] = quants[("w", x2, y)] = t
    elif t == "align_links" and len(it) == 3:
        y, x1, x2 = it
        keys |= {("link", x1, y), ("link", x2, y)}
    elif t in ("shift_report", "flip_report", "regen_report_effect", "regen_observation"):
        keys.add(("report", it[0]))
        if t in ("shift_report", "flip_report"):
            quants[("r", it[0])] = t
    elif t == "regen_gate_text":
        k = _gate_key(d, *it)
        if k:
            keys |= {("gate",) + k, ("link", k[1], k[2])}
    elif t == "regen_part_text":
        keys.add(("part", it[0], it[1]))
    elif t == "regen_credence":
        keys.add(("cred", it[0]))
    elif t == "add_edge" and len(it) == 2:
        keys |= {("link", it[0], it[1]), ("cred", it[1])}
        # the outcome's other link accounts: rewritten in this unit when
        # they lean on the new cause
        keys |= {("link", z, it[1]) for z, tt in d.relations if tt == it[1]}
        quants[("w", it[0], it[1])] = t
    elif t == "delete_node" and len(it) == 1:
        x = it[0]
        keys |= {("claim", x), ("cred", x), ("report", x)}
        keys |= {("link",) + k for k in _links_at(d, x)}
        keys |= {("cred", k[1]) for k in _links_at(d, x) if k[0] == x}
        quants |= {("w",) + k: t for k in _links_at(d, x)}
        quants[("r", x)] = t
    elif t in ("rewrite_claim", "rewrite_definition", "replace_fact"):
        targets = [it[0]]
        if t == "rewrite_definition":
            w = it[0] if it[0] in d.parts_of else _whole_of(d, it[0])
            targets = [it[0], w]
        for x in targets:
            keys |= {("claim", x), ("cred", x), ("report", x)}
            keys |= {("link",) + k for k in _links_at(d, x)}
            keys |= {("gate",) + k for k in d.gate_keys if x in k}
            keys |= {("part", s, tt) for s, tt in d.conj_pairs if x in (s, tt)}
    return keys, quants


def action_size(st, a):
    """The individual changes an action makes, cascade included (spec §7.2,
    dynamic: counted on the current graph)."""
    d, t, it = st.d, a.type, list(a.items)
    if t == "shift_weight":
        return W_NUMBER + W_EDGE              # + its strength words
    if t == "shift_report":
        return W_NUMBER + W_EDGE          # + its strength clause
    if t == "swap_weights":
        return 2 * (W_NUMBER + W_EDGE)        # + both links' strength words
    if t == "flip_sign":
        gated = any((k[1], k[2]) == tuple(it) for k in d.gate_keys)
        return W_NUMBER + W_EDGE + (W_EDGE if gated else 0)
    if t == "flip_report":
        return W_NUMBER + W_EDGE
    if t == "align_links":
        return 2 * W_EDGE
    if t in EDGE_TEXT_ACTIONS:
        return W_EDGE
    if t == "regen_credence":
        return W_CLAIM_SIDE
    if t == "regen_observation":
        return W_CLAIM_SIDE + W_EDGE

    def cascade(x, all_parts=False):
        n = len(_links_at(d, x)) + sum(1 for k in d.gate_keys if (k[1], k[2]) in _links_at(d, x))
        if all_parts and x in d.parts_of:
            n += len(d.parts_of[x])
        elif _whole_of(d, x):
            n += 1
        n += 1 if x in (d.graph.get("evidence") or {}) else 0       # its effect clause
        return W_CLAIM_SIDE + n * W_EDGE + 2 * W_CLAIM_SIDE          # + credence + observation
    if t in ("rewrite_claim", "replace_fact"):
        return cascade(it[0])
    if t == "rewrite_definition":
        return cascade(it[0], all_parts=True) + W_CLAIM_SIDE        # + a possible second fix
    return STRUCTURE_SIZE.get(t, 0)


def _as_definition_rewrite(st, a):
    """A `rewrite_claim` on a definition's whole or part is a
    `rewrite_definition`: it gets the definition check and the part texts
    (2026-10-26 review: a whole's rewrite left every part text on the old
    wording)."""
    if a.type == "rewrite_claim" and a.items:
        x = a.items[0]
        if x in st.d.parts_of or _whole_of(st.d, x):
            return a.model_copy(update={"type": "rewrite_definition"})
    return a


def _record_only(st, f):
    """True when a finding covers both claims of a record-only pipeline
    entry (a strand-level cluster finding): recorded, unless its edit is a
    claim edit on the words it quotes (user, 2026-11-02: Junction 9's
    cross-branch ties — one embankment in two branches, one headquarters
    staff regime — were recorded every round, yet each sat in a few words
    of one claim)."""
    items = {i for x in f.items for i in x.split("->")}
    return any(set(pair) <= items for pair in st.record_only_pairs)


def gate_rewrite_for(st, a):
    """The gate-text rewrite that always precedes a `delete_gate` (user,
    2026-10-26): the gate's own text, rewritten with the finding as
    feedback — does a rewrite alone fix it? None for a non-gate."""
    g = a.items[0] if a.items else None
    key = next((k for k in st.d.gate_keys if k[0] == g), None)
    if key is None:
        return None
    return ReviewAction(type="regen_gate_text", items=[g, key[2]],
                        rationale=("tried before the proposed deletion: can a rewrite "
                                   "of the gate's text fix it? " + (a.rationale or "")).strip())


def _text_alternative(st, a):
    """The text rewrite that fits the text to the number when a number edit
    is refused for moving the hypothesis too far: a link's account, or a
    report's observation. None for a swap (two links)."""
    keep = ("the number edit was refused (it moved the hypothesis too far where the "
            "game ends): KEEP the number and write the text so it conveys the "
            "number's direction and strength. ")
    if a.type in ("flip_sign", "shift_weight"):
        return ReviewAction(type="regen_relation", items=list(a.items),
                            rationale=keep + (a.rationale or ""))
    if a.type in ("flip_report", "shift_report"):
        return ReviewAction(type="regen_observation", items=list(a.items),
                            rationale=keep + (a.rationale or ""))
    return None


def prescreen(st, result):
    """Choose each finding's legal action (else its fallback, else record),
    merge actions that touch one item into units, refuse contradictions, and
    admit units by priority within the limits. Returns (units, planned):
    `units` is a list of lists of Planned, in execution order."""
    planned = []
    for i, f in enumerate(result.findings):
        cands = []
        pair = [(f.action, False), (f.fallback, True)]
        if (f.fallback and f.fallback.type == "add_edge" and f.action
                and f.action.type == "rewrite_claim"):
            # a legal link is preferred over a claim rewrite (user,
            # 2026-10-27): a rewrite's new words reach every claim it is
            # held against; the rewrite stays as the runtime alternative
            pair.reverse()
        for a, is_fb in pair:
            if not a or not a.type:
                continue
            cands.append((a, is_fb))
            if a.type == "delete_gate":
                # a gate-text rewrite ALWAYS runs before a gate deletion, to
                # see whether a rewrite can fix it (user, 2026-10-26)
                rw = gate_rewrite_for(st, a)
                if rw is not None:
                    cands.append((rw, True))
        chosen, why_not, proposed = None, [], False
        for ci, (a, is_fb) in enumerate(cands):
            k = _kind(a)
            if k == "structure" and a.type in STRUCTURE_EXECUTED:
                why = check_proposal(st, a)
                if why is None and (f.severity or "").lower() not in ("critical", "major"):
                    why = "structure edits need a critical or major finding"
                if why is None and (f.category or "").lower() in RECORD_ONLY_CATEGORIES:
                    why = f"{f.category} findings are recorded only (advisory for now)"
                if why is None and _record_only(st, f):
                    why = "it compares whole branches (a strand-level cluster finding): record only"
                if why is None:
                    chosen = Planned(finding=f, index=i, action=a, fallback_used=is_fb,
                                     size=action_size(st, a), reason="; ".join(why_not),
                                     alts=[(b, fb) for b, fb in cands[ci + 1:]
                                           if _kind(b) != "structure"])
                    break
                why_not.append(f"{a.type} refused: {why}")
                continue
            if k == "structure":
                why = check_proposal(st, a)
                planned.append(Planned(finding=f, index=i, action=a, status="proposal",
                                       reason=("legal proposal" if why is None
                                               else f"illegal proposal: {why}"),
                                       size=action_size(st, a), fallback_used=is_fb))
                proposed = True
                continue
            a = _as_definition_rewrite(st, a)
            why = check_action(st, a)
            if why is None and k in ("restricted", "number") and \
                    (f.severity or "").lower() not in ("critical", "major") and \
                    a.type != "rewrite_claim":
                # a minor finding changes nothing a judge concludes: the
                # model never moves for prose (user, 2026-10-28); a claim
                # edit that only REMOVES words is the exception (2026-11-02)
                why = f"{k} edits need a critical or major finding"
            if why is None and k != "record" and \
                    (f.category or "").lower() in RECORD_ONLY_CATEGORIES:
                why = f"{f.category} findings are recorded only (advisory for now)"
            if why is None and k != "record" and _record_only(st, f) and \
                    not (a.type in ("rewrite_claim", "replace_fact") and (f.quote or "").strip()):
                why = ("it compares whole branches (a strand-level cluster finding): only a "
                       "claim edit on the quoted words carrying the tie acts on it")
            if why is None:
                alts = []
                if k == "number":
                    # over the impact limit, the text is fitted to the
                    # number instead: the reviewer's text fallback, else
                    # the matching text rewrite
                    alts = [(b, fb) for b, fb in cands[ci + 1:]
                            if _kind(b) not in ("number", "structure")]
                    alts = alts or [(b, True) for b in [_text_alternative(st, a)] if b]
                elif a.type == "regen_report_effect":
                    # a report that reads off its number once its sentence
                    # is bare: the reviewer's shift_report takes it over
                    alts = [(b, fb) for b, fb in cands[ci + 1:] if b.type == "shift_report"]
                chosen = Planned(finding=f, index=i, action=a, fallback_used=is_fb,
                                 status="record" if k == "record" else "pending",
                                 size=action_size(st, a), reason="; ".join(why_not),
                                 alts=alts)
                break
            why_not.append(f"{a.type} refused: {why}")
        if chosen is not None:
            planned.append(chosen)
        elif not proposed:
            planned.append(Planned(finding=f, index=i, status="record",
                                   reason="; ".join(why_not)))
    live = [p for p in planned if p.status == "pending"]
    # contradictions on one quantity
    by_q = {}
    for p in live:
        for q, t in _touch_keys(st, p.action)[1].items():
            by_q.setdefault(q, []).append((p, t))
    for q, entries in by_q.items():
        if len(entries) < 2:
            continue
        kinds = [t for _p, t in entries]
        bad = ("flip_sign" in kinds or "flip_report" in kinds
               or any(t in STRUCTURE_EXECUTED for t in kinds))
        if not bad and all(t in ("shift_weight", "shift_report") for t in kinds):
            dirs = {(band_index(p.action.to_band) or 0) > _current_band(st, q) for p, _t in entries}
            bad = len(dirs) > 1
        if bad:
            for p, _t in entries:
                p.status, p.reason = "refused", "contradictory edits on one quantity"
    live = [p for p in planned if p.status == "pending"]
    # merge by touched items (union-find)
    parent = list(range(len(live)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    owner = {}
    for i, p in enumerate(live):
        for k in _touch_keys(st, p.action)[0]:
            if k in owner:
                parent[find(i)] = find(owner[k])
            else:
                owner[k] = i
    groups = {}
    for i, p in enumerate(live):
        groups.setdefault(find(i), []).append(p)
    units = sorted(groups.values(), key=lambda u: (
        min(p.severity for p in u), sum(p.size for p in u), min(p.index for p in u)))
    # limits, by priority
    used = {"number": 0, "restricted": 0, "structure": 0}
    admitted = []
    for u in units:
        need = {k: sum(_kind(p.action) == k for p in u) for k in used}
        if all(used[k] + need[k] <= LIMITS[k] for k in used):
            for k in used:
                used[k] += need[k]
            admitted.append(u)
        else:
            for p in u:
                p.status, p.reason = "not_applied", "over the round's limit"
    return admitted, planned


def _shift_to_reading(st, x):
    """A `shift_report` of x to the step the report check read (kept by
    `_report_reads_at_its_number`), in the report's own direction and
    within `K_SHIFT_REPORT`; None when there is no reading to go by."""
    f = st.report_readings.get(x)
    ev = (st.d.graph.get("evidence") or {}).get(x) or {}
    if not f or f <= 0 or not ev.get("lr_plus"):
        return None
    cur_dir, cur = report_band(ev["lr_plus"])
    new_dir, new = report_band(f)
    if new_dir != cur_dir or new == cur:
        return None
    new = cur + max(-K_SHIFT_REPORT, min(K_SHIFT_REPORT, new - cur))
    return ReviewAction(type="shift_report", items=[x], to_band=BAND_NAMES[new],
                        rationale=f"the report check read the report at {f:g}x once its "
                                  "strength sentence carried strength only")


def alternative_units(st, planned):
    """A unit that failed hands its finding to the next legal candidate,
    as a unit of its own, within what is left of the round's limits: a
    model edit's (over the impact limit, a refused text, a direction miss)
    goes to the claim rewrite an add_edge was preferred over, or to the
    text rewrite that fits the text to a number that could not move; a
    report whose bare strength sentence read off its number goes to a
    `shift_report` (the reviewer's, else one to the step the check read).
    A number edit never comes of a minor finding."""
    used = {k: sum(p.status in ("committed", "pending") and _kind(p.action) == k
                   for p in planned if p.action is not None) for k in LIMITS}
    out = []
    for p in list(planned):
        if p.status != "carry_over" or p.action is None:
            continue
        if p.action.type == "regen_report_effect":
            # after the reviewer's own shift (if legal): one to the step the
            # check read
            b = _shift_to_reading(st, p.action.items[0])
            p.alts = [*p.alts, *([(b, True)] if b is not None else [])]
        elif p.action.type == "shift_report" and "must move" in (p.reason or ""):
            # the shift read off its step: one to the step the check read
            # comes first (over the impact limit, the text alternatives stay)
            b = _shift_to_reading(st, p.action.items[0])
            p.alts = [*([(b, True)] if b is not None else []), *p.alts]
        if not p.alts or (_kind(p.action) not in ("structure", "number")
                          and p.action.type != "regen_report_effect"):
            continue
        for a, is_fb in p.alts:
            a = _as_definition_rewrite(st, a)
            k = _kind(a)
            if check_action(st, a) is not None or k == "record":
                continue
            if k == "number" and (p.finding.severity or "").lower() not in ("critical",
                                                                             "major"):
                continue
            if k in used and used[k] >= LIMITS[k]:
                continue
            alt = Planned(finding=p.finding, index=p.index, action=a, fallback_used=is_fb,
                          size=action_size(st, a),
                          reason=f"after {p.action.type} failed: {_trunc(p.reason, 200)}")
            planned.append(alt)
            if k in used:
                used[k] += 1
            out.append([alt])
            break
    return out


def _current_band(st, q):
    d = st.d
    if q[0] == "w":
        return link_band(d.emap[(q[1], q[2])]) or 0
    return report_band((d.graph.get("evidence") or {})[q[1]]["lr_plus"])[1]


# ── step 3: the permission check ────────────────────────────────────────────

def describe_action(a):
    t, it = a.type, list(a.items)
    base = {"shift_weight": lambda: (f"move the link {it[0]}->{it[1]} to {a.to_band} "
                                     "(same direction); its strength words are then "
                                     "rewritten to the new step, its account kept"),
            "align_links": lambda: (f"rewrite the accounts of {it[1]}->{it[0]} and "
                                    f"{it[2]}->{it[0]} together, both taking as given: "
                                    f"{a.shared_fact!r}; each keeps its mechanism and "
                                    "its strength"),
            "swap_weights": lambda: (f"exchange the strengths of {it[1]}->{it[0]} and "
                                     f"{it[2]}->{it[0]}; each link's strength words are "
                                     "then rewritten to its new strength, its account "
                                     "kept"),
            "shift_report": lambda: (f"move the report of {it[0]} to {a.to_band} "
                                     "(same direction); its observation stays, and its "
                                     "'Given this, …' sentence is rewritten for the new "
                                     "number, carrying strength only (any fact of its own "
                                     "dropped)"),
            "flip_sign": lambda: (f"reverse the direction of {it[0]}->{it[1]} at the same "
                                  "strength; its direction words follow"),
            "flip_report": lambda: (f"make the report of {it[0]} count the other way at "
                                    "the same strength"),
            "regen_relation": lambda: f"rewrite the account of {it[0]}->{it[1]}",
            "regen_gate_text": lambda: f"rewrite gate {it[0]}'s text about the link into {it[1]}",
            "regen_part_text": lambda: f"rewrite part {it[0]}'s text for the whole {it[1]}",
            "regen_report_effect": lambda: (f"rewrite the 'Given this, …' clause of "
                                            f"{it[0]}'s report"),
            "regen_credence": lambda: f"rewrite {it[0]}'s starting-credence text",
            "regen_observation": lambda: f"rewrite {it[0]}'s report (its observation)",
            "rewrite_claim": lambda: (f"rewrite claim {it[0]} (smallest change), then "
                                      "every text around it"),
            "replace_fact": lambda: (f"replace the fact at fault in claim {it[0]} (only the "
                                     "words the finding names) with a different fact that "
                                     "carries no tie to the other claims, then every text "
                                     "around it"),
            "rewrite_definition": lambda: (f"rewrite definition member {it[0]}, then "
                                           "check the whole structure"),
            "add_edge": lambda: (f"ADD the causal link {it[0]}->{it[1]} ({_direction(a)}, "
                                 f"{a.to_band}) and write its account; every starting "
                                 "credence is kept"),
            "delete_node": lambda: (f"DELETE claim {it[0]} with its report and every link "
                                    "at it; every other starting credence is kept")}
    return base.get(t, lambda: t)()


def _verdict_key(p):
    a = p.action
    return f"{p.finding.id}|{a.type}|{','.join(a.items)}|{a.to_band}|{a.direction}"


def permission(st, system, units, progress=None):
    """Ask the permission check of every unit's edits, in parallel; an edit
    refused by a confirmed objection is recorded, never staged. With
    `progress`, each verdict is saved as it arrives and a saved one is
    reused."""
    d = st.d
    saved = (progress.data.get("permission") or {}) if progress else {}

    def ask_saving(p):
        k = _verdict_key(p)
        if k in saved:
            conf, verdicts = saved[k]
            return (set(conf), set(), [PermissionVerdict.model_validate(v) for v in verdicts])
        r = ask(p)
        if progress:
            progress.put_verdict(k, [sorted(r[0]), [v.model_dump() for v in r[2]]])
        return r

    confirmed = {i for i, c in ((st.hybrid or {}).get("confirmation") or {}).items()
                 if c.get("real")}

    def ask(p):
        f, a = p.finding, p.action
        flip = a.type in ("flip_sign", "flip_report")
        # a defect the hybrid review confirmed is not judged again: the
        # check judges the edit (does it fix it, does it make a problem)
        known = f.id in confirmed
        user = (f"FINDING ({f.severity}, {f.category}) on {', '.join(f.items)}:\n"
                f"  quoted: {f.quote}\n  why it misleads: {f.why_it_misleads}\n\n"
                f"PROPOSED EDIT: {describe_action(a)}.\n  rationale: {a.rationale}"
                + ("\n\nThis defect was CONFIRMED by independent judgments: answer "
                   "defect_real true and judge the edit." if known else "")
                + ("\n\nThis is a FLIP: answer sign_mismatch_clear carefully." if flip else ""))

        def judge(i):
            return st.client.structured(kind="review_permission",
                                        schema=PermissionVerdict,
                                        system=system, user=user)

        def flags(v):
            ok = ((v.defect_real or known) and v.edit_fixes_it and not v.creates_problem
                  and (v.sign_mismatch_clear or not flip))
            return set() if ok else {"refuse"}
        return qc_checks.majority(judge, flags)
    jobs = [p for u in units for p in u
            if _kind(p.action) in ("number", "edge_text", "restricted", "structure")]
    failed = object()
    with ThreadPoolExecutor(max_workers=max(1, min(8, d.workers))) as ex:
        res = list(ex.map(lambda p: d.try_(f"permission {p.finding.id}",
                                           lambda: ask_saving(p), failed), jobs))
    for p, r in zip(jobs, res):
        if r is failed:
            # no verdict is no permission (2026-10-26 review: an errored
            # check let a flip through)
            p.permission = []
            p.status = "refused"
            p.reason = "permission check failed: no verdict, so no edit"
            continue
        conf, _unconf, verdicts = r
        p.permission = [v.model_dump() for v in verdicts]
        if "refuse" in conf:
            p.status = "refused"
            p.reason = "permission refused: " + "; ".join(
                v.reason for v in verdicts if v.reason)[:400]
    return [[p for p in u if p.status == "pending"] for u in units]


# ── steps 4–6: stage, write, commit ─────────────────────────────────────────

def _refresh_numbers(st, doc):
    """Copy the numbers of document `doc` into the live skeleton (edges'
    factors, gates, reports, starting credences), structure unchanged."""
    d = st.d
    sk = causal_graph.skeleton(causal_graph.load(doc, hypothesis=d.hyp_id),
                               evidence_observed=causal_graph.EVIDENCE_OBSERVED)
    edges = {(e["source"], e["target"]): e for e in sk["edges"]}
    for k, e in d.emap.items():
        if k in edges:
            for f in ("up", "down", "gate", "gate_id"):
                if f in edges[k]:
                    e[f] = edges[k][f]
    gates = {(g["node"], g["source"], g["target"]): g for g in sk.get("gates") or []}
    for g in d.graph.get("gates") or []:
        new = gates.get((g["node"], g["source"], g["target"]))
        if new:
            g.update(new)
    for nid, ev in (sk.get("evidence") or {}).items():
        if nid in (d.graph.get("evidence") or {}):
            d.graph["evidence"][nid].update(ev)
    cred = {n["id"]: n["credence"] for n in sk["nodes"]}
    for n in d.graph["nodes"]:
        if n["id"] in cred:
            n["credence"] = cred[n["id"]]


def _snapshot(d):
    """The live decoration's state (the graph carries the claim order:
    `Decoration.index_graph` rebuilds it)."""
    return {"graph": d.graph,
            "annotations": dict(d.annotations), "glossary": dict(d.glossary),
            "relations": dict(d.relations),
            "blurbs": dict(d.blurbs), "evidence": copy.deepcopy(d.evidence_texts),
            "gate_texts": copy.deepcopy(d.gate_texts),
            "constituents": dict(d.constituent_texts), "gen_errors": len(d.gen_errors)}


def _restore(st, snap):
    d = st.d
    if d.graph is not snap["graph"]:                # a structure edit was staged
        d.index_graph(snap["graph"])
    d.annotations.clear()
    d.annotations.update(snap["annotations"])
    d.relations, d.blurbs = snap["relations"], snap["blurbs"]
    d.evidence_texts, d.gate_texts = snap["evidence"], snap["gate_texts"]
    d.constituent_texts = snap["constituents"]
    d.glossary = d.glossary_now()
    _refresh_numbers(st, st.doc)


class UnitFailed(Exception):
    pass


# ── structure edits (2026-10-27): pf first, then the live decoration ───────

def _skeleton(st, doc):
    return causal_graph.skeleton(causal_graph.load(doc, hypothesis=st.d.hyp_id),
                                 evidence_observed=causal_graph.EVIDENCE_OBSERVED)


def _stage_structure(st, graph, p):
    """Apply one structure edit to the pf graph (every starting credence
    kept, asserted in the adapter); returns the edit record."""
    a, it = p.action, list(p.action.items)
    if a.type == "add_edge":
        x, y = it
        fac = band_factor(band_index(a.to_band), item_rng(st.seed, f"w:{x}->{y}"))
        bits = weight_for_factor(fac, st.q.get(x, causal_graph.Q_DEFAULT),
                                 1 if _direction(a) == "promotes" else -1)
        rec = causal_graph.add_link(graph, x, y, bits)
    elif a.type == "delete_node":
        rec = causal_graph.remove_claim(graph, it[0])
    else:
        raise UnitFailed(f"{a.type} is a proposal only")
    return {"action": a.type, "items": it, **rec}


def _model_impact(st, new_doc):
    """How far a unit's model edits move the hypothesis where the reveal
    game ends (every claim revealed, the reports as observed): the unit
    alone (recorded), and the review so far — every round's edits together —
    against the pipeline's graph (at most `MODEL_MAX_TOTAL_BITS`; over it,
    the unit fails). The caller records `h_now` on commit."""
    hyp = st.d.hyp_id
    if st.h_now is None:
        st.h_now = causal_graph.full_reveal_credence(
            causal_graph.graph_from_document(st.doc), hyp)
    if st.history.h_start is None:
        st.history.h_start = st.h_now
    if st.h_start is None:
        st.h_start = st.history.h_start
    h0, h1 = st.h_now, causal_graph.full_reveal_credence(
        causal_graph.graph_from_document(new_doc), hyp)
    shift = abs(causal_graph.logit2(h1) - causal_graph.logit2(h0))
    total = abs(causal_graph.logit2(h1) - causal_graph.logit2(st.h_start))
    if total > MODEL_MAX_TOTAL_BITS:
        raise UnitFailed(f"the review so far moves the hypothesis's full-reveal credence "
                         f"{st.h_start:.3f} -> {h1:.3f} ({total:.2f} bits > "
                         f"{MODEL_MAX_TOTAL_BITS})")
    return {"hypothesis_full_reveal": (h0, h1), "shift_bits": shift,
            "round_shift_bits": total}


def _drop_claim(st, x):
    """A deleted claim leaves the live decoration: its proposition,
    starting-credence text, report and every link text at it (the claim
    order is rebuilt with the graph, `_apply_structure`)."""
    d = st.d
    d.annotations.pop(x, None)
    d.relations = {k: v for k, v in d.relations.items() if x not in k}
    d.blurbs = {k: v for k, v in d.blurbs.items() if k != x}
    d.evidence_texts = {k: v for k, v in d.evidence_texts.items() if k != x}
    st.edited.add(("node", x))


def _apply_structure(st, new_doc, recs):
    """The live decoration follows the committed-to-be document: texts of
    what was deleted go, then every structure table is rebuilt from the
    new skeleton, the claim order included."""
    d = st.d
    for r in recs:
        if r["action"] == "delete_node":
            _drop_claim(st, r["items"][0])
        elif r["action"] == "add_edge":
            st.edited.add(("edge", tuple(r["items"])))
    d.index_graph(_skeleton(st, new_doc))
    d.glossary = d.glossary_now()


def _feedback(p):
    f = p.finding
    why = (p.action.rationale if p.action is not None else "") or ""
    return (f"- [{(f.severity or 'minor').upper()}] the whole-case review found: "
            f"{f.why_it_misleads}"
            + (f" (the words at fault: \"{f.quote}\")" if f.quote else "")
            + (f"\n  what to change: {why}" if why else ""))


def _finding_keys(st, f):
    """The text elements a finding is about, from its items (and its
    category for a bare claim id): links, gate texts, part texts, reports,
    starting-credence texts, claims."""
    d = st.d
    ev_of = {(e or {}).get("id"): c for c, e in (d.graph.get("evidence") or {}).items()}
    keys = set()
    for item in f.items:
        item = item.strip()
        if item.startswith("report of "):
            keys.add(("report", item[len("report of "):]))
        elif "->" in item:
            a, b = item.split("->", 1)
            if (a, b) in d.emap:
                keys.add(("link", a, b))
            keys |= {("gate",) + k for k in d.gate_keys if k[0] == a and k[2] == b}
            if (a, b) in d.conj_pairs:
                keys.add(("part", a, b))
            if ev_of.get(b) == a:
                keys.add(("report", a))
        elif item in ev_of:
            keys.add(("report", ev_of[item]))
        else:
            cat = (f.category or "").lower()
            keys.add(("cred", item) if cat == "credence_text" else
                     ("report", item) if cat in ("report_scope", "report_direction",
                                                 "object_clash") else
                     ("claim", item))
    return keys


def build_notes(st, planned):
    """The round's notes table: for every text element, the labelled
    feedback of EVERY finding about it — the ones whose own action rewrites
    it, and recorded, over-the-limit or proposal-only ones too — except
    findings the permission check refused (judged not real) and edits
    refused as contradictory. Each element's single rewrite reads them all."""
    notes, seen = {}, set()
    for p in planned:
        if p.status == "refused":
            continue
        keys = _finding_keys(st, p.finding)
        if p.action is not None:
            keys |= _touch_keys(st, p.action)[0]
        line = _feedback(p)
        for k in keys:
            if (k, line) in seen:
                continue
            seen.add((k, line))
            notes.setdefault(k, []).append(line)
    st.notes = {k: "\n".join(v) for k, v in notes.items()}
    return st.notes


def _note(st, notes, key, fallback=""):
    """The feedback for one element: the round's notes table (every finding
    about it), else the unit's own."""
    return st.notes.get(key) or notes.get(key) or fallback


def _write_once(st, key):
    """Claim a text element for THE rewrite of this round: a second rewrite
    of the same element in a later unit is a bug, and fails that unit."""
    if key in st.written:
        raise UnitFailed(f"{key} was already rewritten this round; a text is "
                         f"rewritten once, with every finding about it")
    n = st.history.rewrites.get(key, 0)
    if n >= REWRITE_CAP:
        raise UnitFailed(f"{key} was already rewritten {n} times in earlier rounds "
                         f"(at most {REWRITE_CAP})")
    st._unit_written.add(key)


def _stage_numbers(st, graph, p):
    """Apply one number edit to the pf graph; returns the edit record."""
    a, it = p.action, list(p.action.items)
    t = a.type
    if t in ("shift_weight", "flip_sign"):
        x, y = it
        w = causal_graph.edge_weight(graph, x, y)
        if t == "flip_sign":
            new = -w
        else:
            q = st.q.get(x, causal_graph.Q_DEFAULT)
            fac = band_factor(band_index(a.to_band), item_rng(st.seed, f"w:{x}->{y}"))
            new = weight_for_factor(fac, q, w)
        rec = causal_graph.set_edge_weights(graph, y, {x: new})
        st.edited.add(("edge", (x, y)))
        if t == "shift_weight":
            st.fitted.add(("edge", (x, y)))
        _gate_follows(st, [(x, y)], fitted=(t == "shift_weight"))
        return {"action": t, "items": it, **rec}
    if t == "swap_weights":
        y, x1, x2 = it
        w1, w2 = causal_graph.edge_weight(graph, x1, y), causal_graph.edge_weight(graph, x2, y)
        rec = causal_graph.set_edge_weights(graph, y, {x1: w2, x2: w1})
        st.edited |= {("edge", (x1, y)), ("edge", (x2, y))}
        st.fitted |= {("edge", (x1, y)), ("edge", (x2, y))}
        _gate_follows(st, [(x1, y), (x2, y)], fitted=True)
        return {"action": t, "items": it, **rec}
    x = it[0]
    p1, p0 = causal_graph.report_rows(graph, x)
    if t == "flip_report":
        rec = causal_graph.set_report_rows(graph, x, p0, p1)
    else:
        lr = p1 / p0
        fac = band_factor(band_index(a.to_band), item_rng(st.seed, f"r:{x}"))
        lr_new = fac if lr >= 1 else 1.0 / fac
        n1, n0 = lr_new * p0, p0
        if not n1 < 0.999:
            n1, n0 = p1, p1 / lr_new
        if not (0.0 < n0 < 1.0 and 0.0 < n1 < 1.0):
            raise UnitFailed(f"report of {x}: no probabilities give LR+ {lr_new:.3g}")
        rec = causal_graph.set_report_rows(graph, x, n1, n0)
        st.fitted.add(("evidence", x))
    st.edited.add(("evidence", x))
    return {"action": t, "items": it, **rec}


def _gate_follows(st, links, *, fitted):
    """A gate on an edited link has its gated weight scaled with it: it is
    edited too and, under a shift or swap (texts kept), number-fitted like
    the link, so its band-word hits are left by design."""
    for k in st.d.gate_keys:
        if (k[1], k[2]) in links:
            st.edited.add(("edge", (k[0], k[2])))
            if fitted:
                st.fitted.add(("edge", (k[0], k[2])))


def _edit_clauses(st, what, user):
    """One minimal edit call; returns EditedClauses."""
    return st.client.structured(kind="review_edit", schema=EditedClauses,
                                system=EDIT_SYSTEM + f"\n\nWorld: {st.d.topic.world}",
                                user=user)


def _band_words(factor):
    dr, word = C.factor_to_phrase(factor)
    return f"{'RAISES' if dr == 'up' else 'LOWERS' if dr == 'down' else 'leaves'} the odds ({word})"


def fix_relation_direction(st, s, t, note=None):
    """Rewrite only the direction words of the relation s->t to match its
    (new) numbers; the account is kept."""
    d = st.d
    old = d.relations.get((s, t))
    parts = reasons.split_factor_relation(old or "")
    if not parts:
        raise UnitFailed(f"{s}->{t} has no relation text to fix")
    e = d.emap[(s, t)]
    user = (f"The account of how a cause acts on an outcome.\n"
            f"  cause: \"{d.glossary[s]}\"\n  outcome: \"{d.glossary[t]}\"\n"
            f"  if_true (\"Should the cause hold, …\"): {parts[0]}\n"
            f"  if_false (\"Should it not, …\"): {parts[1]}\n\n"
            f"The link's direction was reversed. Now: if_true {_band_words(e['up'])}; "
            f"if_false {_band_words(e['down'])}.\n"
            "INSTRUCTION: keep each clause's account; change only the words "
            "that say which way the odds of the outcome move, so each clause "
            "says the direction above (keep the strength word). Return if_true "
            "and if_false (without the 'Should …' openers)."
            + (f"\nAlso: {note}" if note else ""))
    for _ in range(2):
        out = _edit_clauses(st, "relation", user)
        text = reasons.assemble_factor_relation(out.if_true, out.if_false)
        if reasons.is_framed_relation(text) and all(
                4 <= len(c.split()) <= 40 for c in (out.if_true, out.if_false)):
            d.relations[(s, t)] = text
            st.edited.add(("edge", (s, t)))
            return text
        user += "\n\nYour previous answer was malformed: return two clauses of 8-30 words."
    raise UnitFailed(f"the direction fix of {s}->{t} failed validation")


def fix_relation_strength(st, s, t, note=None):
    """Rewrite only the STRENGTH words of the relation s->t to match its
    (new) numbers; the account and the direction are kept. Used after a
    swap or a shift (user, 2026-11-02): a swap leaves each text saying the
    other's strength, and a shifted text's old band words pin a blind
    reading to the old number."""
    d = st.d
    old = d.relations.get((s, t))
    parts = reasons.split_factor_relation(old or "")
    if not parts:
        raise UnitFailed(f"{s}->{t} has no relation text to fix")
    e = d.emap[(s, t)]
    user = (f"The account of how a cause acts on an outcome.\n"
            f"  cause: \"{d.glossary[s]}\"\n  outcome: \"{d.glossary[t]}\"\n"
            f"  if_true (\"Should the cause hold, …\"): {parts[0]}\n"
            f"  if_false (\"Should it not, …\"): {parts[1]}\n\n"
            f"The link's strength changed. Now: if_true {_band_words(e['up'])}; "
            f"if_false {_band_words(e['down'])}.\n"
            "INSTRUCTION: change ONLY the words of degree that say HOW STRONGLY "
            "the odds of the outcome move ('slightly', 'a little longer', "
            "'considerably', 'appreciably', 'mildly'), so each clause carries the "
            "strength above. Every other word stays exactly as written: the "
            "account, its direction, and every fact or quantity in it — 'no new "
            "money' stays 'no new money', never 'little new money'. Return "
            "if_true and if_false (without the 'Should …' openers)."
            + (f"\nAlso: {note}" if note else ""))
    for _ in range(2):
        out = _edit_clauses(st, "relation", user)
        text = reasons.assemble_factor_relation(out.if_true, out.if_false)
        if reasons.is_framed_relation(text) and all(
                4 <= len(c.split()) <= 40 for c in (out.if_true, out.if_false)):
            d.relations[(s, t)] = text
            st.edited.add(("edge", (s, t)))
            return text
        user += "\n\nYour previous answer was malformed: return two clauses of 8-30 words."
    raise UnitFailed(f"the strength fix of {s}->{t} failed validation")


def fix_gate_direction(st, key, note=None):
    d = st.d
    gt = d.gate_texts.get(key)
    if not gt:
        return None
    g = d.gate_keys[key]
    user = (f"A gate's text: how a cause acts on an outcome WHILE THE GATE HOLDS.\n"
            f"  gate: \"{d.glossary[key[0]]}\"\n  cause: \"{d.glossary[key[1]]}\"\n"
            f"  outcome: \"{d.glossary[key[2]]}\"\n"
            f"  if_true: {gt['if_true']}\n  if_false: {gt['if_false']}\n\n"
            f"The controlled link's direction was reversed. Now, while the gate "
            f"holds: if_true {_band_words(g['up'])}; if_false {_band_words(g['down'])}.\n"
            "INSTRUCTION: keep each clause's account; change only the words that "
            "say which way the odds move. Return if_true and if_false."
            + (f"\nAlso: {note}" if note else ""))
    for _ in range(2):
        out = _edit_clauses(st, "gate", user)
        if all(4 <= len(c.split()) <= 40 for c in (out.if_true, out.if_false)):
            d.gate_texts[key] = {"if_true": reasons._unframed(out.if_true),
                                 "if_false": reasons._unframed(out.if_false),
                                 "text": reasons.assemble_gate_relation(
                                     describe.quote(d.glossary[key[1]]),
                                     out.if_true, out.if_false,
                                     gate_q=describe.quote(d.glossary[key[0]]))}
            st.edited.add(("edge", (key[0], key[2])))
            return d.gate_texts[key]
    raise UnitFailed(f"the direction fix of gate {key[0]} failed validation")


#: the strength sentence of a shifted report: its scale word and nothing
#: else (Junction 9 band-word test, 2026-11-02: told only "strength, no
#: facts", the writer added reasons — "since locked wheels would almost
#: certainly have left such marks" — and both reports read a step strong)
_BARE_STRENGTH = ("The report's STRENGTH changed. Rewrite the clause as a bare statement "
                  "of how far the claim's odds move: the new strength's scale word and "
                  "nothing else — no reason, explanation, cause, circumstance or argument, "
                  "no 'since', 'because', 'as', 'for' or 'though', and none of the "
                  "observation's facts. For example: \"the claim's odds rise "
                  "substantially\".")
#: the same, for a report whose number stays (`regen_report_effect`): the
#: fresh Junction 9 review dropped n14's invented discount and the writer
#: wrote "rise strongly, since …" on a weak number
_BARE_CURRENT = ("Rewrite the clause as a bare statement of how far the claim's odds move "
                 "at the strength stated above: its scale word and nothing else — no "
                 "reason, explanation, cause, circumstance or argument, no 'since', "
                 "'because', 'as', 'for' or 'though', and none of the observation's facts.")
_REASONING_RE = re.compile(r"\b(since|because|though|although|whereas|as|for|"
                           r"given that|so that)\b", re.I)


def rewrite_effect(st, x, instruction, *, bare=False):
    """Rewrite only the "Given this, …" clause of x's report (its
    observation fixed). `bare`: the clause carries the strength and nothing
    else — a clause that gives a reason is refused and asked again."""
    d = st.d
    ev = d.evidence_texts.get(x)
    if not ev:
        raise UnitFailed(f"{x} has no report text")
    fac = (d.graph.get("evidence") or {})[x].get("factor") or d.graph["evidence"][x]["lr_plus"]
    user = (f"A report on file and what it does to its claim.\n"
            f"  claim: \"{d.glossary[x]}\"\n  observation: \"{ev['observation']}\"\n"
            f"  effect (\"Given this, …\"): {ev['effect']}\n\n"
            f"The report now {_band_words(fac)} of the claim.\n"
            f"INSTRUCTION: {instruction} Return only `effect` (8-30 words, "
            "starting lowercase, with its own subject; not starting with 'given').")
    for _ in range(3 if bare else 2):
        out = _edit_clauses(st, "effect", user)
        n = len(out.effect.split())
        if bare and _REASONING_RE.search(out.effect):
            user += ("\n\nYour previous answer gave a reason or an argument: return only "
                     "how far the claim's odds move, with the scale word.")
            continue
        if 4 <= n <= 40 and not reasons.effect_clause_problem(out.effect):
            ev = dict(ev, effect=reasons._unframed(out.effect))
            ev["text"] = reasons.assemble_evidence(ev["observation"], ev["effect"],
                                                   ev.get("effect_if_absent") or None)
            d.evidence_texts[x] = ev
            st.edited.add(("evidence", x))
            return ev
        user += "\n\nYour previous answer was malformed; fix it."
    raise UnitFailed(f"the effect clause of {x} failed validation")


def _regen_relations(st, keys, note):
    d = st.d
    by_claim = {}
    for k in keys:
        by_claim.setdefault(d.narr[k], set()).add(k)
    for cid, ks in by_claim.items():
        got = d.write_relations(cid, ks, feedback=note, desc=f"review relation regen for {cid}")
        ok = d.framed(got, "review relation regen")
        missing = ks - set(ok)
        if missing:
            raise UnitFailed("relation text not written: "
                             + ", ".join(f"{s}->{t}" for s, t in sorted(missing)))
        d.relations.update(ok)
        st.edited |= {("edge", k) for k in ks}
        st._unit_links |= set(ks)


def _regen_gate(st, key, note):
    d = st.d
    got = reasons.claim_gate_texts(st.client, d.graph, key[0], d.glossary,
                                   d.topic, feedback=note, only={key})
    if key not in got:
        raise UnitFailed(f"gate text of {key[0]} not written")
    d.gate_texts[key] = got[key]
    st.edited.add(("edge", (key[0], key[2])))


def _regen_parts(st, whole, keys, note):
    d = st.d
    got = reasons.whole_constituent_texts(st.client, d.graph, whole,
                                          d.glossary, d.topic, feedback=note, only=set(keys))
    missing = set(keys) - set(got)
    if missing:
        raise UnitFailed("part text not written: " + ", ".join(f"{s}->{t}" for s, t in missing))
    d.constituent_texts.update(got)
    st.edited |= {("edge", k) for k in keys}


def _regen_credence(st, x, note):
    d = st.d
    other = [b for nid, b in d.blurbs.items() if nid != x]
    got = reasons.claim_blurb(st.client, d.graph, x, d.glossary, d.topic,
                              internal=reasons.internal_ids(d.graph), used=other,
                              feedback=note)
    if x not in got:
        raise UnitFailed(f"starting-credence text of {x} not written")
    d.blurbs[x] = got[x]
    st.edited.add(("node", x))


def _regen_observation(st, x, note):
    d = st.d
    got = reasons.claim_evidence(st.client, d.graph, x, d.glossary,
                                 d.topic, used=d.used_reports(exclude={x}), feedback=note,
                                 names=d.register_names())
    if x not in got:
        raise UnitFailed(f"report of {x} not written")
    d.evidence_texts[x] = got[x]
    st.edited.add(("evidence", x))


def _report_reads_at_its_number(st, x):
    """After a report's strength sentence was rewritten bare — its number
    kept, or moved by a `shift_report` — does the report read at its
    number? Once the sentence carries strength only, the observation
    decides the reading (the band-word test), so a report that
    reads elsewhere needs its number moved: the unit fails, and the reading
    is kept for the `shift_report` that takes the finding over
    (`alternative_units`)."""
    _l, found, err = _recheck(st, "evidence", x)
    if err:
        raise UnitFailed(f"the report check of {x} gave no verdict")
    miss = next((f for f in found if f.get("kind") == "magnitude"), None)
    if miss is not None:
        st.report_readings[x] = miss.get("graded_factor")
        raise UnitFailed(f"the report of {x} reads at {miss.get('graded_factor')}x, not its "
                         f"number {miss.get('gold_factor')}x: its number must move to "
                         f"the step it reads at")


def fit_report_to_claim(st, x, instruction):
    """A MINIMAL edit of x's report after its claim was reworded (user,
    2026-11-02): the source (record, test or witness) and what it observed
    are kept; only the words that no longer fit the claim, or that the
    report check names, change. The Junction 9 test's cascade had the
    report writer replace "a fortnight's census of Junction 9 movements"
    with an unrelated invented record. `regen_observation` (the reviewer's
    own action) still writes a new report."""
    d = st.d
    ev = d.evidence_texts.get(x)
    if not ev:
        raise UnitFailed(f"{x} has no report text")
    fac = (d.graph.get("evidence") or {})[x].get("factor") or d.graph["evidence"][x]["lr_plus"]
    user = (f"A report on file and what it does to its claim. The claim was just "
            f"reworded.\n  claim (as it now stands): \"{d.glossary[x]}\"\n"
            f"  observation: \"{ev['observation']}\"\n"
            f"  effect (\"Given this, …\"): {ev['effect']}\n\n"
            f"The report {_band_words(fac)} of the claim.\n"
            f"INSTRUCTION: {instruction}\nKeep the report's source (the record, test "
            "or witness) and what it observed; change only the words that no longer "
            "fit the claim as it now stands, or that the check above names. Never "
            "bring in a new source, record or fact. Return `observation` (the same "
            "record's observation) and `effect` (8-30 words, starting lowercase, with "
            "its own subject; not starting with 'given').")
    for _ in range(2):
        out = _edit_clauses(st, "report", user)
        n = len(out.effect.split())
        if (out.observation.strip() and 4 <= n <= 40
                and not reasons.effect_clause_problem(out.effect)):
            ev = dict(ev, observation=out.observation.strip(),
                      effect=reasons._unframed(out.effect))
            ev["text"] = reasons.assemble_evidence(ev["observation"], ev["effect"],
                                                   ev.get("effect_if_absent") or None)
            d.evidence_texts[x] = ev
            st.edited.add(("evidence", x))
            return ev
        user += "\n\nYour previous answer was malformed; fix it."
    raise UnitFailed(f"the report of {x} could not be fitted to its reworded claim")


def _gate_by_name(name):
    return next(g for g in GATES if g.name == name)


def _recheck(st, gate_name, key):
    """One gate's confirmed findings on one item: (repair feedback lines,
    the findings, errored). An errored judgment is NOT a pass; the caller
    decides what it means for its unit."""
    d = st.d
    g = _gate_by_name(gate_name)
    if not g.enabled(d):
        return [], [], False
    _ks, fails = g.run(d, st.client, d.glossary, {key}, False)
    lines, found, errored = [], [], False
    for f in fails:
        if f.get("kind") == "gate_error":
            errored = True
            continue
        if f.get("advisory"):
            continue
        found.append(f)
        lines += [line for _k, _kind, line in g.route(d, f)]
    return lines, found, errored


def _plan_anchor(d, x):
    """The review's plan anchor (2026-10-30): the claim's stage-1 slot entry
    was vetted to tell nothing about the claims it must stay apart from, so
    the words that replace the ones at fault come from it where they can.
    Narrower than the pipeline's (`Decoration.terr`): the review fixes the
    words a finding names and nothing else, so a claim that drifted off its
    material elsewhere stays as written (Junction 9 n1: drifted far; going
    back to the plan would be a whole new claim) — and words the finding
    names INSIDE the material are not taken back (n17: the presupposition
    came from the plan)."""
    material = (getattr(d, "planned", None) or {}).get(x)
    if not material:
        return ""
    return (f" Your claim's planned material: {material!r}. Where the words at fault "
            f"drifted off it, take their replacement from it — unless the finding names "
            f"those very words of the material; leave the rest of your claim as written, "
            f"even where it differs from the material.")


def _rewrite_claim_text(st, x, note, *, passage=False, anchor=True):
    """Rewrite one claim (the smallest change) through the pipeline's
    re-annotation; raises when nothing changed. `passage`: a PASSAGE EDIT
    (only the words the finding names change, spliced in code), rewritten
    whole when the edit fails both tries — a claim rewrite reaches every
    claim it is held against for isolation, so the least new content wins.
    Which one ran is kept in `st.claim_modes`. `anchor`: the plan anchor
    (`_plan_anchor`); off for `replace_fact`, whose fact at fault came from
    the plan (Junction 9 n11)."""
    d = st.d
    before = d.glossary.get(x)
    fallbacks = []
    new = d.reannotate(x, note + KEEP + (_plan_anchor(d, x) if anchor else ""),
                       d.glossary_now(), dict(d.relations),
                       mode="passage" if passage else None, fallbacks=fallbacks)
    d.annotations[x] = new
    d.glossary = d.glossary_now()
    if d.glossary.get(x) in (None, before):
        raise UnitFailed(f"the rewrite of {x} returned no new text")
    st.edited.add(("node", x))
    st.claim_modes[x] = "passage" if passage and x not in fallbacks else "whole"
    if passage and x in fallbacks:
        st.say(f"{x}: the passage edit failed both tries; rewritten whole")


#: words that carry no content of their own: a rewrite that brings in only
#: these (or none) removed words and needs no check
_FUNCTION_WORDS = frozenset(
    "a an the and or but nor of in on at to for from by with as into onto upon "
    "than then that this these those it its is was were be been being are has "
    "had have do did does not no any some each every all both either neither "
    "which who whom whose there their they he she his her him them".split())
_WORD_RE = re.compile(r"[a-z][a-z'-]*")


def _new_words(before, after):
    """The content words `after` has that `before` lacks (a plural and its
    singular count as one word)."""
    def norm(text):
        return {w.rstrip("s") for w in _WORD_RE.findall((text or "").lower())
                if w not in _FUNCTION_WORDS}
    old = norm(before)
    return sorted(w for w in norm(after) if w not in old)


CLAIM_EDIT_SYSTEM = """\
You check ONE EDIT to a claim of a fictional case file. Claims are yes/no
statements about an invented world; they bear on each other ONLY through
the links the case draws. Every other claim is read against this claim's
wording, so new words in it can tie it to claims it has no link to.

You get the claim before and after the edit, the new words, and every
other claim of the case, with the ones linked to it directly marked.

kind:
- "subtractive": the edit only removed words;
- "substitutive": the new words take the place of old ones in the same
  role and say no more: another name for the same invented person, place
  or record, plain words for a term of art, the same fact worded
  differently;
- "additive": the new words state anything the old claim did not: a fact,
  detail, object, person, place, time, record or condition.
new_content: for "additive", what the new words add.
ties: the ids of claims the NEW words bear on beyond what the case's links
carry: they name or share an object, person, place, record or event with
that claim, presuppose what it states, or make it likelier or less likely
by a route no drawn link gives. A directly linked claim bearing on this
one the way its link says is not a tie. The case's setting (the
hypothesis's own people, places and period) is shared ground, never a
tie. Judge only what the edit changed: a tie the old wording already had
is not this edit's.
Give a one-paragraph reason."""


def _check_claim_edit(st, x, before, *, replacing=False):
    """A claim rewrite reaches every claim it is held against (user,
    2026-10-27), so its NEW words are judged (user, 2026-10-28): one that
    only removed words passes; one whose new words tie the claim to another
    beyond the case's links fails the unit (confirmed by `qc.majority`; no
    verdict is a failure). New content alone no longer fails it (user,
    2026-11-05: the refusal left the cross-branch ties and the gates that
    act alone unfixable, since moving a shared detail or a gate's fact
    needs a different one): an additive rewrite is held instead to the two
    risks the refusal guarded — this ties check, and after the cascade the
    strength check on every link at the claim and on its report
    (`_check_strength_after_rewrite`). `replacing` (`replace_fact`, user
    2026-11-02) is recorded as such. Returns the record."""
    d = st.d
    after = d.glossary.get(x)
    new = _new_words(before, after)
    if not new:
        return {"kind": "subtractive", "new_words": []}
    linked = {k[0] if k[1] == x else k[1] for k in _links_at(d, x)}
    linked |= {m for k in d.gate_keys if x in k for m in k}
    linked |= {m for s, w in d.conj_pairs if x in (s, w) for m in (s, w)}
    linked.discard(x)
    others = {n: t for n, t in d.glossary.items() if n != x}
    user = "\n".join([
        f'THE CLAIM ({x}) BEFORE: "{before}"', f'AFTER: "{after}"',
        f"NEW WORDS: {', '.join(new)}", "", "THE CASE'S OTHER CLAIMS:",
        *(f"  - {n}{' (linked to it directly)' if n in linked else ''}: \"{t}\""
          for n, t in others.items())])

    def judge(_i):
        return st.client.structured(kind="review_claim_edit", schema=ClaimEditCheck,
                                    system=CLAIM_EDIT_SYSTEM, user=user)

    def flags(v):
        out = {"additive"} if (v.kind or "").strip().lower() == "additive" else set()
        return out | {("tie", t) for t in v.ties if t in others}
    res = d.try_(f"claim-edit check {x}", lambda: qc_checks.majority(judge, flags))
    if res is None:
        raise UnitFailed(f"the check of the rewrite of {x} gave no verdict")
    conf, _unconf, verdicts = res
    kind = "additive" if "additive" in conf else "substitutive"
    ties = sorted(t for _f, t in (c for c in conf if isinstance(c, tuple)))
    if kind == "additive" and replacing:
        kind = "replacing"
    if ties:
        raise UnitFailed(f"the rewrite of {x} ties it to {', '.join(ties)} beyond the "
                         "case's links: " + _trunc(verdicts[0].reason, 200))
    out = {"kind": kind, "new_words": new}
    if kind in ("additive", "replacing"):
        out["new_content"] = (next((v.new_content for v in verdicts if v.new_content), "")
                              or "")
    return out


def _check_strength_after_rewrite(st, x):
    """An additive claim rewrite (user, 2026-11-05) changed what x states,
    so every link at x and x's report may now read stronger or weaker than
    its number, though each was rewritten for its number: the edge check
    (direction AND magnitude) on each link, the report check on its report.
    A confirmed miss, or no verdict, fails the unit. (Every claim rewrite
    gets the direction re-check; only an additive one gets this.)"""
    d = st.d
    for k in _links_at(d, x):
        if k not in d.relations:
            continue
        _l, found, err = _recheck(st, "edge", k)
        if err:
            raise UnitFailed(f"the strength re-check of {k[0]}->{k[1]} gave no verdict")
        bad = [f for f in found if f.get("kind") in ("direction", "magnitude")]
        if bad:
            raise UnitFailed(f"after the new content in {x}, {k[0]}->{k[1]} no longer reads "
                             f"at its number ({bad[0].get('kind')}): "
                             + _trunc(bad[0].get("note", ""), 200))
    if x in d.evidence_texts:
        _l, found, err = _recheck(st, "evidence", x)
        if err:
            raise UnitFailed(f"the report check of {x} gave no verdict")
        miss = next((f for f in found if f.get("kind") == "magnitude"), None)
        if miss is not None:
            raise UnitFailed(f"after the new content in {x}, its report reads at "
                             f"{miss.get('graded_factor')}x, not its number "
                             f"{miss.get('gold_factor')}x")


def _claim_cascade(st, x, notes, *, all_parts=False, done=None, before=None):
    """After claim x changed: rewrite every edge text at x (relations in and
    out, gate texts on them, its part texts, its report's effect clause),
    then re-check its starting-credence text and observation and rewrite
    them in the same step when flagged (A4). `before`: the claim's text
    before the rewrite — when the rewrite took words out, the report's
    observation is fitted as well as its effect (user, 2026-11-02: Junction
    9's n7 lost its "long-travel buffers", and its report kept "refitted
    under the later fittings programme", a powerful factor for something
    the claim no longer says)."""
    d = st.d
    done = done if done is not None else set()
    tell = f"- the claim {x} was rewritten; write this text for its current wording"
    rel = [k for k in _links_at(d, x) if k not in done]
    if rel:
        for k in rel:
            _write_once(st, ("link",) + k)
        _regen_relations(st, rel, "\n".join(
            [tell, *[_note(st, notes, ("link",) + k) for k in rel]]))
        done |= set(rel)
    for key in [k for k in d.gate_keys if (k[1], k[2]) in _links_at(d, x) or x in k]:
        if ("gate",) + key in done or key not in d.gate_texts:
            continue
        _write_once(st, ("gate",) + key)
        _regen_gate(st, key, "\n".join([tell, _note(st, notes, ("gate",) + key)]))
        done.add(("gate",) + key)
    w = x if (all_parts and x in d.parts_of) else _whole_of(d, x)
    if w is not None:
        keys = ([(s, w) for s in d.parts_of[w]] if (all_parts and x in d.parts_of)
                else [(x, w)])
        keys = [k for k in keys if k not in done]
        if keys:
            for k in keys:
                _write_once(st, ("part",) + k)
            _regen_parts(st, w, keys, "\n".join(
                [tell, *[_note(st, notes, ("part",) + k) for k in keys]]))
            done |= set(keys)
    obs_lines, cred_lines = [], []
    if x in d.evidence_texts:
        obs_lines, _f, err = _recheck(st, "observation", x)
        if err:      # no verdict: rewrite rather than trust the old text
            obs_lines = [*obs_lines, f"- the claim {x} was reworded; write its report "
                                     f"for the claim as it now stands"]
        lost = _new_words(d.glossary.get(x), before) if before else []
        if lost:
            obs_lines = [*obs_lines, f"- the claim no longer says: {', '.join(lost)}. Where "
                                     f"the observation still speaks of what the claim no "
                                     f"longer says, reword those words so it bears on the "
                                     f"claim as it now stands; otherwise keep it word for word"]
    if x in d.blurbs:
        cred_lines, _f, err = _recheck(st, "credence", x)
        if err:
            cred_lines = [*cred_lines, f"- the claim {x} was reworded"]
    if x in d.blurbs and not reasons.frame_ok(d.blurbs[x], d.glossary[x]):
        # the starting-credence text quotes the claim: a reworded claim
        # always needs it rewritten, whatever the re-check says
        cred_lines = [*cred_lines, f"- the claim {x} was reworded; the text "
                                   f"must speak of the claim as it now stands"]
    if cred_lines:
        _write_once(st, ("cred", x))
        _regen_credence(st, x, "\n".join([tell, *cred_lines, _note(st, notes, ("cred", x))]))
        done.add(("cred", x))
    if x in d.evidence_texts:
        _write_once(st, ("report", x))
    if obs_lines:
        fit_report_to_claim(st, x, "\n".join([tell, *obs_lines,
                                              _note(st, notes, ("report", x))]))
    elif x in d.evidence_texts:
        rewrite_effect(st, x, "the claim was reworded: keep the account and make the "
                              "clause read on the claim as it now stands. "
                              + _note(st, notes, ("report", x)))
    done.add(("report", x))
    return done


def _check_replaced_gate(st, g):
    """A `replace_fact` on gate claim g, judged INSIDE the unit after the
    cascade (user, 2026-11-04): the gate checks on every link g gates
    (`_check_gates_at`) and g's report (it still reads on the new fact at
    its strength). Any flag, or no verdict, fails the unit — nothing of it
    is kept."""
    d = st.d
    if g in d.evidence_texts:
        lines, found, err = _recheck(st, "evidence", g)
        if err or found:
            raise UnitFailed(f"the replaced gate {g} fails the evidence check"
                             + (": no verdict" if err else ": " + _trunc(
                                 " ".join(lines) or found[0].get("note", ""), 300)))
    _check_gates_at(st, g)


def _check_gates_at(st, x):
    """After claim x changed (`replace_fact`, or any claim rewrite), every
    gate whose key holds x — x the gate claim, or the cause or outcome of a
    gated link, at any depth of nesting (a gate's own sub-graph may carry
    gates of its own: pf grows gate components and gates their edges) — is
    judged again: the gate-family check (the gate independent of the gated
    link's cause), the gate-text check (the gated numbers recovered from
    the text, and the condition producing the change), and the gate-alone
    judge (the gate does not move the outcome by itself). Any flag, or no
    verdict, fails the unit (2026-11-05: until then only `replace_fact` was
    judged so, and a `rewrite_claim` of a gate claim — the rubric's fix for
    a gate tied to its outcome — was judged by none)."""
    d = st.d
    keys = sorted(k for k in d.gate_keys if x in k)
    for name, key, g in ([("gate_family", (k[1], k[2]), k[0]) for k in keys]
                         + [("gate_text", k, k[0]) for k in keys if k in d.gate_texts]):
        lines, found, err = _recheck(st, name, key)
        if err or found:
            raise UnitFailed(f"after the edit of {x}, gate {g} fails the {name} check"
                             + (": no verdict" if err else ": " + _trunc(
                                 " ".join(lines) or found[0].get("note", ""), 300)))
    # the gate-alone judge is stage 1's (`qc.check_gate_alone`, one judge for
    # both stages; pipeline note 2026-11-05): the review's own prompt counted
    # "G and Y about the same arrangement, object, body or person" as a tie,
    # and on the 28 reviewed gates it flagged 2 of 3 sound ones — a working
    # gate has to be about the people and things through which its cause acts
    failed = object()
    for g, s, t in keys:
        rows = d.try_(f"gate-alone check {g}", lambda g=g, s=s, t=t: qc_checks.check_gate_alone(
            st.client, g, s, t, d.glossary, gating.effect_of(d.graph, g, s, t) or "removed",
            kind="review_gate_alone"), failed)
        if rows is failed:
            raise UnitFailed(f"the gate-alone check of {g} gave no verdict")
        hit = next((r for r in rows if r.get("confirmed")), None)
        if hit is not None:
            words = (hit.get("links") or [{}])[0].get("carrier") or ""
            raise UnitFailed(f"after the edit of {x}, gate {g} acts on {t} by itself"
                             + (f" ({words!r})" if words else "") + ": "
                             + _trunc(hit.get("note") or "", 300))


#: the claim edits (a claim's statement changes; its cascade follows)
_CLAIM_EDITS = ("rewrite_claim", "rewrite_definition", "replace_fact")


def _subtract_only(p):
    """A `rewrite_claim` of a minor finding only removes words (user,
    2026-11-02: Junction 9's n17 "crossing posts", a borrowed object,
    recorded three rounds running because claim edits needed a major
    finding)."""
    return p.action.type == "rewrite_claim" and (p.finding.severity or "").lower() == "minor"


#: the instruction every review claim edit carries (claims and definition
#: members alike)
_REMOVE_RULE = ("- remove the words at fault and nothing else; replace nothing and add "
                "nothing: the claim must read as a whole sentence with those words gone")
#: a gate's replacement fact must still gate (review handoff §5: in the
#: model a gate DOES change its outcome, through the link it gates — a fact
#: that ties to nothing gates nothing)
_REPLACE_RULE = ("- the fault is the fact this GATE claim asserts: replace ONLY the words "
                 "the finding names with a different fact of the same kind — one that "
                 "still changes how strongly its link's cause brings about the outcome, "
                 "tells nothing else about the outcome or the cause, and brings in no "
                 "person, place or record from elsewhere in the case; keep every other word")
#: a claim edit may bring in what its fault needs (user, 2026-11-05: a
#: detail shared with another branch is moved by naming a different one, an
#: underdescribed claim gains its time or place); the new words are then
#: checked for ties and for what they do to the claim's links
_PASSAGE_RULE = ("- change only the words at fault: remove them, replace them with a "
                 "different detail of the same kind (another place, person, record, time "
                 "or condition), or add the few words the finding asks for. Bring in "
                 "nothing that names or bears on another claim of the case; keep every "
                 "other word")
_CLAIM_RULES = {"passage": _PASSAGE_RULE, "remove": _REMOVE_RULE, "replace": _REPLACE_RULE}


def _rewrite_definition(st, target, note, notes):
    """`rewrite_definition` (spec §6.6): rewrite the target, sanity-check the
    whole structure (the definition gate), fix the SAME target again with the
    check's findings if flagged, re-check once; only then cascade."""
    d = st.d
    w = target if target in d.parts_of else _whole_of(d, target)
    _write_once(st, ("claim", target))
    note = "\n".join([_note(st, notes, ("claim", target), note), _PASSAGE_RULE])
    before = d.glossary.get(target)
    # a passage edit with the new-words check, like a claim rewrite (user,
    # 2026-11-02: the Junction 9 test rewrote n1 whole and folded its parts'
    # content into it, and the cascade then replaced its report)
    _rewrite_claim_text(st, target, note, passage=True)
    st.claim_checks[target] = _check_claim_edit(st, target, before)
    lines, _f, err = _recheck(st, "definition", w)
    if err:
        raise UnitFailed(f"the definition check on {w} gave no verdict")
    if lines:
        _rewrite_claim_text(st, target, "\n".join([note, "- the structure check found:", *lines]),
                            passage=True)
        st.claim_checks[target] = _check_claim_edit(st, target, before)
        lines, _f, err = _recheck(st, "definition", w)
        if err:
            raise UnitFailed(f"the definition re-check on {w} gave no verdict")
        if lines:
            raise UnitFailed(f"definition {w} still fails its sanity check: "
                             + _trunc(" ".join(lines), 300))
    return _claim_cascade(st, target, notes, all_parts=(target == w), before=before)


def execute_unit(st, unit):
    """Stage, write and commit one unit; nothing of a failed unit is kept."""
    d = st.d
    snap = _snapshot(d)
    edited0, fitted0 = set(st.edited), set(st.fitted)
    st._unit_written, st._unit_links = set(), set()
    graph = causal_graph.graph_from_document(st.doc)
    numbers, structure, impact, log = [], [], None, []
    notes = {}
    for p in unit:
        for k in _touch_keys(st, p.action)[0]:
            notes[k] = (notes.get(k, "") + "\n" + _feedback(p)).strip()
    st._struct_outcomes = {k[1] for p in unit if _kind(p.action) == "structure"
                           for k in _touch_keys(st, p.action)[0] if k[0] == "cred"}
    for p in unit:                       # the moves, read before anything moves
        if _kind(p.action) in ("number", "structure"):
            p.moved = {q: (st.history.round, t, _move_sign(st, p.action, q),
                           tuple(sorted(p.action.items[1:])) if t == "swap_weights" else ())
                       for q, t in _touch_keys(st, p.action)[1].items()}
    try:
        # structure first: the number edits then act on the new links
        for p in unit:
            if _kind(p.action) == "structure":
                structure.append(_stage_structure(st, graph, p))
        for p in unit:
            if _kind(p.action) == "number":
                numbers.append(_stage_numbers(st, graph, p))
        new_doc = causal_graph.check_document(graph) if numbers or structure else st.doc
        if numbers or structure:
            impact = _model_impact(st, new_doc)
        if structure:
            _apply_structure(st, new_doc, structure)
        elif numbers:
            _refresh_numbers(st, new_doc)
        _write_unit_texts(st, unit, notes)
        errs = d.gen_errors[snap["gen_errors"]:]
        if errs:
            raise UnitFailed("writer errors: " + "; ".join(e["error"] for e in errs)[:600])
    except Exception as exc:             # nothing half-done is committed
        log = [f"{type(exc).__name__}: {exc}",
               *(f"writer error: {e['stage']}: {e['error']}"
                 for e in d.gen_errors[snap["gen_errors"]:])]
        _restore(st, snap)
        st.edited, st.fitted = edited0, fitted0
        for p in unit:
            p.status = "carry_over"
            p.reason = "unit failed: " + _trunc(log[0], 300)
            p.failure_log = log
        return False
    st.doc = new_doc
    if impact is not None:
        st.h_now = impact["hypothesis_full_reveal"][1]
    st.written |= st._unit_written
    _record_round_moves(st, unit)
    plan = _plan_follows(st, snap)
    st.edits.append({"round": st.history.round, "findings": [p.finding.id for p in unit],
                     "actions": [{"type": p.action.type, "items": list(p.action.items),
                                  "to_band": p.action.to_band} for p in unit],
                     "numbers": numbers, "structure": structure, "impact": impact,
                     "texts": _text_diff(d, snap),
                     "claim_edits": {x: st.claim_modes[x] for p in unit
                                     if p.action.type in _CLAIM_EDITS
                                     for x in p.action.items[:1] if x in st.claim_modes},
                     "claim_checks": {x: st.claim_checks[x] for p in unit
                                      if p.action.type in _CLAIM_EDITS
                                      for x in p.action.items[:1] if x in st.claim_checks},
                     "plan_entries": plan})
    for p in unit:
        p.status = "committed"
    return True


def _plan_follows(st, snap):
    """The stage-1 plan follows the review (user, 2026-11-02): a claim the
    unit rewrote gets its new text as its plan entry, and its false-case
    line is retired, so the next round's claim writer, the plan anchor and
    the plan-fidelity gate read the claim as the review left it rather than
    pulling it back to the material the review edited away. The entries
    live in the topic (the claim writer's planned-material block reads
    them; `index_graph` re-derives `d.planned` from it). Returns
    {claim: {"before", "after"}}."""
    d = st.d
    changed = {x: v for x, v in d.glossary.items()
               if x in snap["glossary"] and snap["glossary"][x] != v}
    if not changed:
        return {}
    out = {}
    hints = [*(getattr(d.topic, "branch_hints", None) or []),
             *(getattr(d.topic, "gate_strands", None) or getattr(d.topic, "gate_hints", None)
               or [])]
    for h in hints:
        for e in getattr(h, "slots", None) or []:
            if e.node_id in changed:
                out[e.node_id] = {"before": e.entry, "after": changed[e.node_id]}
                e.entry, e.if_false = changed[e.node_id], ""
    for x, v in out.items():
        first = st.history.plan_edits.get(x, {}).get("before", v["before"])
        st.history.plan_edits[x] = {"round": st.history.round, "before": first,
                                    "after": v["after"]}
    d.planned = slots.entries_of(d.topic)
    d.planned_alt = slots.if_false_of(d.topic)
    return out


def _text_diff(d, snap):
    """Every text the unit changed: {family: {item: {"before", "after"}}}."""
    def lab(k):
        return "|".join(k) if isinstance(k, tuple) else k
    fams = {"propositions": (snap["glossary"], d.glossary),
            "relations": (snap["relations"], d.relations),
            "credence_texts": (snap["blurbs"], d.blurbs),
            "reports": ({k: (v or {}).get("text") for k, v in snap["evidence"].items()},
                        {k: (v or {}).get("text") for k, v in d.evidence_texts.items()}),
            "gate_texts": ({k: (v or {}).get("text") for k, v in snap["gate_texts"].items()},
                           {k: (v or {}).get("text") for k, v in d.gate_texts.items()}),
            "part_texts": (snap["constituents"], d.constituent_texts)}
    out = {}
    for fam, (a, b) in fams.items():
        ch = {lab(k): {"before": a.get(k), "after": v} for k, v in b.items() if a.get(k) != v}
        if ch:
            out[fam] = ch
    return out


def _write_unit_texts(st, unit, notes):
    """The texts one unit needs, each written ONCE with all its findings'
    notes (2026-10-26 review: a relation rewrite merged with a flip on the
    same link was skipped yet recorded as done):

    1. claim and definition rewrites, each with its whole cascade;
    2. per link: the reviewer's rewrite when asked (written against the new
       numbers, so a flip's direction follows), else a flip's direction
       fix; gates likewise;
    3. part texts; reports (a new observation, else an effect-clause
       rewrite, else a flip's direction fix); starting-credence texts;
    4. after any claim rewrite, every link at a rewritten claim is judged
       again by the edge check: a confirmed DIRECTION miss, or no verdict,
       fails the unit (the 19-oct n9 inversion must not happen here)."""
    d = st.d
    acts = {}
    for p in unit:
        acts.setdefault(p.action.type, []).append(p)
    done, rewritten = set(), []
    for p in sorted(acts.get("rewrite_claim", []) + acts.get("rewrite_definition", [])
                    + acts.get("replace_fact", []), key=lambda p: p.index):
        x = p.action.items[0]
        if p.action.type == "rewrite_definition":
            done |= _rewrite_definition(st, x, _feedback(p), notes)
        else:
            _write_once(st, ("claim", x))
            before = d.glossary.get(x)
            mode = ("replace" if p.action.type == "replace_fact" else
                    "remove" if _subtract_only(p) else "passage")
            _rewrite_claim_text(st, x, "\n".join([
                _note(st, notes, ("claim", x), _feedback(p)), _CLAIM_RULES[mode]]),
                passage=True, anchor=(mode != "replace"))
            # judged before the cascade: a refused rewrite costs no link text
            if mode == "remove" and _new_words(before, d.glossary.get(x)):
                raise UnitFailed(f"the edit of {x} for a minor finding brought in new words "
                                 f"({', '.join(_new_words(before, d.glossary.get(x)))}): "
                                 "a minor finding's claim edit only removes words")
            st.claim_checks[x] = _check_claim_edit(st, x, before,
                                                   replacing=(mode == "replace"))
            done |= _claim_cascade(st, x, notes, done=done, before=before)
            if mode == "replace":
                _check_replaced_gate(st, x)
        if p.action.type != "replace_fact" and any(x in k for k in d.gate_keys):
            _check_gates_at(st, x)       # a gate claim, or an end of a gated link
        rewritten.append(x)
    # a new link's account, written against its number (a deleted claim's
    # texts went with it)
    added = [tuple(p.action.items) for p in acts.get("add_edge", [])]
    for k in added:
        if k in done:
            continue
        p = next(p for p in acts["add_edge"] if tuple(p.action.items) == k)
        _write_once(st, ("link",) + k)
        _regen_relations(st, [k], "\n".join([
            f"- this causal link is NEW: {k[0]} {_direction(p.action)} {k[1]}; write its "
            "account for its number, by its own mechanism",
            _note(st, notes, ("link",) + k)]))
        done.add(k)
    # the outcome's other causes: the model adds each cause's effect on its
    # own, so an account that ran through the new cause's content still
    # carries a link the model does not have (A6.10) — re-judged, and
    # rewritten when it leans on the new cause (or the check gives no
    # verdict)
    for x, y in added:
        for z in sorted(z for z, tt in d.relations if tt == y and z != x):
            k = (z, y)
            if k in done:
                continue
            _l, found, err = _recheck(st, "edge", k)
            if not err and not any(x in (f.get("relies_on") or []) for f in found):
                continue
            _write_once(st, ("link",) + k)
            _regen_relations(st, [k], "\n".join([
                f"- {x} is now a cause of {y} in its own right (a new link); with {z} "
                f"settled, this account must not run through anything {x} states",
                _note(st, notes, ("link",) + k)]))
            done.add(k)
    # two accounts of one outcome brought onto ONE fact (`align_links`, user
    # 2026-11-05): written together, each told the fact; judged again below
    aligned = []
    for p in acts.get("align_links", []):
        y, x1, x2 = p.action.items
        keys = [k for k in ((x1, y), (x2, y)) if k not in done]
        for k in keys:
            _write_once(st, ("link",) + k)
        if keys:
            _regen_relations(st, keys, "\n".join([
                f"- the accounts of {x1} -> {y} and {x2} -> {y} took opposite views of a "
                f"fact the case never states. Both now take this as given: "
                f"{p.action.shared_fact.strip()!r}. Write each account so it holds with "
                "that fact true and says nothing against it; keep its mechanism, and "
                "keep its strength words for its number",
                *[_note(st, notes, ("link",) + k) for k in keys]]))
            done |= set(keys)
        aligned.append((y, x1, x2))
    flips = {tuple(p.action.items) for p in acts.get("flip_sign", [])}
    for k in sorted({tuple(p.action.items) for p in acts.get("regen_relation", [])} - done):
        _write_once(st, ("link",) + k)
        _regen_relations(st, [k], _note(st, notes, ("link",) + k))
        done.add(k)
    for k in sorted(flips - done):
        _write_once(st, ("link",) + k)
        fix_relation_direction(st, *k, note=st.notes.get(("link",) + k))
        done.add(k)
    # a swap or a shift: each text's strength words follow its new number
    # (user, 2026-11-02). The Junction 9 band-word test: kept, the old words
    # pin a blind reading to the old number (4 of 8 shifted halves read two
    # or more steps under the new one); rewritten, all within one step
    swapped = {(x, p.action.items[0]) for p in acts.get("swap_weights", [])
               for x in p.action.items[1:]}
    swapped |= {tuple(p.action.items) for p in acts.get("shift_weight", [])}
    for k in sorted(swapped - done):
        _write_once(st, ("link",) + k)
        fix_relation_strength(st, *k, note=st.notes.get(("link",) + k))
        done.add(k)
    for p in acts.get("regen_gate_text", []):
        key = _gate_key(d, *p.action.items)
        if ("gate",) + key not in done:
            _write_once(st, ("gate",) + key)
            _regen_gate(st, key, _note(st, notes, ("gate",) + key))
            done.add(("gate",) + key)
    for key in [k for k in d.gate_keys if (k[1], k[2]) in flips]:
        if ("gate",) + key not in done:
            _write_once(st, ("gate",) + key)
            fix_gate_direction(st, key, note=st.notes.get(("gate",) + key))
            done.add(("gate",) + key)
    for p in acts.get("regen_part_text", []):
        k = tuple(p.action.items)
        if k not in done:
            _write_once(st, ("part",) + k)
            _regen_parts(st, k[1], [k], _note(st, notes, ("part",) + k))
            done.add(k)
    # a report's "Given this, …" clause carries its strength and nothing
    # else, so a shifted or flipped report always gets it rewritten for the
    # new number (Junction 9 F6, 2026-10-30: kept as written, the clause
    # still read the old step, with an invented fact talking it down)
    reports = sorted({p.action.items[0] for t in ("regen_observation", "regen_report_effect",
                                                  "flip_report", "shift_report")
                      for p in acts.get(t, [])})
    for x in reports:
        if ("report", x) in done:
            continue
        _write_once(st, ("report", x))
        note = _note(st, notes, ("report", x))
        if any(p.action.items[0] == x for p in acts.get("regen_observation", [])):
            _regen_observation(st, x, note)
        elif any(p.action.items[0] == x for p in acts.get("regen_report_effect", [])):
            flipped = any(p.action.items[0] == x for p in acts.get("flip_report", []))
            rewrite_effect(st, x, ("The report now counts the OTHER WAY. " if flipped else "")
                           + "Fix this problem: " + note + " " + _BARE_CURRENT, bare=True)
            if not flipped:
                _report_reads_at_its_number(st, x)
        elif any(p.action.items[0] == x for p in acts.get("flip_report", [])):
            rewrite_effect(st, x, "The report now counts the OTHER WAY: keep the account "
                                  "and change only the words that say which way the "
                                  "claim's odds move.")
        else:
            rewrite_effect(st, x, _BARE_STRENGTH, bare=True)
            # the reviewer's step is held to the report check too (the
            # hybrid Junction 9 test: n14 shifted weak -> substantial read
            # dramatic, 10x, once its sentence was bare)
            _report_reads_at_its_number(st, x)
        done.add(("report", x))
    for p in acts.get("regen_credence", []):
        x = p.action.items[0]
        if ("cred", x) not in done:
            _write_once(st, ("cred", x))
            _regen_credence(st, x, _note(st, notes, ("cred", x), _feedback(p)))
            done.add(("cred", x))
    # an outcome that gained or lost a cause keeps its number; its
    # starting-credence text is judged again and rewritten when flagged
    for y in sorted(getattr(st, "_struct_outcomes", ())):
        if ("cred", y) in done or y not in d.blurbs or y not in d.glossary:
            continue
        lines, _f, err = _recheck(st, "credence", y)
        if err:
            lines = [f"- the causes of {y} changed; write its text for the case as it now stands"]
        if lines:
            _write_once(st, ("cred", y))
            _regen_credence(st, y, "\n".join([*lines, _note(st, notes, ("cred", y))]))
            done.add(("cred", y))
    # every link account the unit wrote is judged by the mechanism check
    # (2026-10-30): an account about a fact near one of its claims, or with
    # no way the cause brings the outcome about, is rewritten ONCE with the
    # judge's reading; still flagged, or no verdict, fails the unit
    for k in sorted(st._unit_links):
        if k not in d.relations:
            continue
        lines, found, err = _recheck(st, "mechanism", k)
        if not err and not found:
            continue
        if err:
            raise UnitFailed(f"the mechanism check of {k[0]}->{k[1]} gave no verdict")
        _regen_relations(st, [k], "\n".join([*lines, _note(st, notes, ("link",) + k)]))
        _l, found, err = _recheck(st, "mechanism", k)
        if err or found:
            raise UnitFailed(f"{k[0]}->{k[1]} still gives no mechanism of its own: "
                             + ("no verdict" if err else
                                _trunc(found[0].get("note") or str(found[0]), 200)))
    # an aligned pair: the outcome's accounts are read together again (the
    # link-consistency check) and the pair must no longer clash; each
    # account must still read at its number (the edge check)
    for y, x1, x2 in aligned:
        _l, found, err = _recheck(st, "link_consistency", y)
        if err:
            raise UnitFailed(f"the link-consistency check of {y} gave no verdict")
        clash = next((c for f in found for c in (f.get("conflicts") or [])
                      if set(c.get("pair") or ()) == {x1, x2}), None)
        if clash is not None:
            raise UnitFailed(f"{x1}->{y} and {x2}->{y} still assume opposite things about "
                             + _trunc(repr(clash.get("fact") or ""), 160))
        for k in ((x1, y), (x2, y)):
            _l, found, err = _recheck(st, "edge", k)
            if err:
                raise UnitFailed(f"the strength check of {k[0]}->{k[1]} gave no verdict")
            bad = [f for f in found if f.get("kind") in ("direction", "magnitude")]
            if bad:
                raise UnitFailed(f"aligned, {k[0]}->{k[1]} no longer reads at its number "
                                 f"({bad[0].get('kind')}): "
                                 + _trunc(bad[0].get("note", ""), 200))
    for k in added:
        _l, found, err = _recheck(st, "edge", k)
        if err:
            raise UnitFailed(f"the direction check of the new link {k[0]}->{k[1]} gave no verdict")
        bad = [f for f in found if f.get("kind") == "direction"]
        if bad:
            raise UnitFailed(f"the new link {k[0]}->{k[1]} reads the other way from its "
                             "number: " + _trunc(bad[0].get("note", ""), 200))
    for x in rewritten:
        for k in _links_at(d, x):
            if k not in d.relations:
                continue
            _l, found, err = _recheck(st, "edge", k)
            if err:
                raise UnitFailed(f"the direction re-check of {k[0]}->{k[1]} gave no verdict")
            bad = [f for f in found if f.get("kind") == "direction"]
            if bad:
                raise UnitFailed(f"after the rewrite of {x}, {k[0]}->{k[1]} reads the "
                                 f"other way from its number: "
                                 + _trunc(bad[0].get("note", ""), 200))
        if (st.claim_checks.get(x) or {}).get("kind") == "additive":
            _check_strength_after_rewrite(st, x)



# ── step 7: the sweep and the cold review ───────────────────────────────────

#: checks the sweep re-judges on EVERY item, edited or not: a claim's
#: isolation is judged against every claim it has no link to, so an edit
#: anywhere can change it (user, 2026-10-30)
SWEEP_FULL_GATES = ("isolation",)


def _hashable(k):
    return tuple(_hashable(x) for x in k) if isinstance(k, (list, tuple)) else k


def sweep(st):
    """Every pipeline check ONCE over the new graph, no repairs —
    INCREMENTAL (user, 2026-10-30): a check re-judges only the items whose
    inputs changed since the pipeline signed them off (each check's own
    fingerprint: the item's text and the texts its judgment reads), and
    items the pipeline left flagged; isolation (`SWEEP_FULL_GATES`) re-judges
    every claim. An item not re-judged keeps the pipeline's verdict: its
    advisory flags are carried into the result, marked `carried_over`.
    Returns the structured report (the pipeline's `final` shape under
    "final", with `sweep`: per check, how many items were re-judged and
    how many carried over); the pipeline's own report is left as it was."""
    d = st.d
    saved = copy.deepcopy(d.report)
    # the pipeline's sign-offs (its checkpoint's, or the live run's), minus
    # the checks that always re-judge everything
    d.judged = {g.name: ({} if g.name in SWEEP_FULL_GATES
                         else dict(d.judged.get(g.name) or {})) for g in GATES}
    d.report = {"mode": saved.get("mode"), "semantics": saved.get("semantics")}
    # a claim the review rewrote this round: its plan entry is now its own
    # text (`_plan_follows`), so the plan-fidelity gate would only compare
    # the claim with itself — it skips those claims (2026-10-30; a later
    # round's sweep judges them against the new entry once)
    planned = getattr(d, "planned", None) or {}
    off_plan = sorted(x for kind, x in st.edited if kind == "node" and x in planned)
    if off_plan:
        d.planned = {k: v for k, v in planned.items() if k not in off_plan}
    # which items each check actually judged (the entity register, re-read
    # in the sweep, can widen it), recorded where every judgment is signed
    rejudge, mark = {}, d.mark_judged

    def recording(gate, keys, *a, **kw):
        rejudge.setdefault(gate.report_key, set()).update(_hashable(k) for k in keys)
        return mark(gate, keys, *a, **kw)
    d.mark_judged = recording
    try:
        d.ctx("review:sweep")
        d.run_phase("claims", STEP1_DETS, NODE_GATES, 0, register=True)
        d.run_phase("texts", TEXT_DETS, TEXT_GATES, 0, register=True)
        d.report["unwritten"] = {k: [("->".join(x) if isinstance(x, tuple) else x)
                                     for x in v]
                                 for k, v in d.unwritten().items() if k != "reason"}
        out = structure_qc_report(d.report)
        gl = d.glossary
        live = [g for g in GATES if g.enabled(d)]
        universe = {g.report_key: {_hashable(k) for k in g.universe(d, gl)} for g in live}
    finally:
        del d.mark_judged                    # the class's method again
        if off_plan:
            d.planned = planned
        report, d.report = d.report, saved
    final = out.setdefault("final", {})
    final["unwritten"] = report["unwritten"]
    final["plan_fidelity_skipped"] = off_plan
    # the pipeline's verdicts on what was not re-judged stand
    pre = getattr(st, "pre_final", None) or {}
    counts = {}
    for g in live:
        rk = g.report_key
        kept = universe[rk] - rejudge.get(rk, set())
        carried = 0
        for lst in ("advisory", "remaining"):
            for f in (pre.get(rk) or {}).get(lst) or []:
                try:
                    k = _hashable(g.fkey(f))
                except Exception:  # noqa: BLE001 — a malformed entry is not carried
                    continue
                if k in kept:
                    final.setdefault(rk, {}).setdefault(lst, []).append(
                        {**f, "carried_over": True})
                    carried += 1
        counts[rk] = {"rejudged": len(rejudge.get(rk, ())), "kept": len(kept),
                      "flags_carried_over": carried}
    final["sweep"] = counts
    return out


def document_text(st, qc_final=None):
    """The decorated document from the current state (pipeline writer)."""
    from .pipeline import _write_document
    d = st.d
    gold = describe.enrich(d.graph, d.glossary, blurbs=d.blurbs, relations=d.relations,
                           evidence_texts=d.evidence_texts, gate_texts=d.gate_texts,
                           constituent_texts=d.constituent_texts)
    loaded = causal_graph.load(st.doc, hypothesis=d.hyp_id)
    return _write_document(loaded, gold, qc_final=qc_final,
                           setting=getattr(d.topic, "world", None))


def strip_for_cold(doc):
    """The graph a cold review reads: no review markers and no pipeline
    notes (`metadata.unresolved`), so it reads the case cold."""
    j = json.loads(doc)
    (j.get("metadata") or {}).pop("review", None)
    for item in [*j.get("variables", []), *j.get("edges", [])]:
        m = item.get("metadata") or {}
        for k in ("review", "review_edited", "unresolved"):
            m.pop(k, None)
    return json.dumps(j, indent=2, ensure_ascii=False)


# ── step 8: the report ──────────────────────────────────────────────────────

def _items_of_unresolved(final):
    from .pipeline import unresolved_items
    return {k: v for k, v in unresolved_items(final or {}).items()}


def round_report(st, planned, pre_final, swept, cold):
    """The round's report: the sweep and the cold review after the edits,
    against the state the round started from."""
    pre = _items_of_unresolved(pre_final)
    post = _items_of_unresolved(swept.get("final"))
    by_design, regress, spill, persist = {}, {}, {}, {}
    for item, lines in post.items():
        design = [ln for ln in lines if ln.startswith("band_words") and item in st.fitted]
        rest = [ln for ln in lines if ln not in design]
        if design:
            by_design[item] = design
        if not rest:
            continue
        if item in pre:
            persist[item] = rest
        elif item in st.edited:
            regress[item] = rest
        else:
            spill[item] = rest
    cleared = {item: lines for item, lines in pre.items() if item not in post}
    cold_items = {}
    for f in cold.findings:
        for i in f.items:
            cold_items.setdefault(i, set()).add(f.category)
    r1 = []
    for p in planned:
        f = p.finding
        persists = any(f.category in cold_items.get(i, ()) for i in f.items)
        state = ("fixed" if p.status == "committed" and not persists else
                 "persisting" if p.status == "committed" else
                 p.status)
        r1.append({"id": f.id, "severity": f.severity, "category": f.category,
                   "items": list(f.items), "action": p.action.type if p.action else None,
                   "status": p.status, "outcome": state, "reason": p.reason,
                   "confirmation": _confirmation_note(st, f.id)})
    agree = sorted({i for i in cold_items} & {_item_label(k, r) for k, r in post})

    def lab(d_):
        return {_item_label(k, r): v for (k, r), v in d_.items()}
    open_cm = [f for f in cold.findings if f.severity in ("critical", "major")]
    issues = len(open_cm) + sum(len(v) for v in persist.values()) + \
        sum(len(v) for v in regress.values()) + sum(len(v) for v in spill.values())
    return {"verdict": cold.verdict, "issues": issues,
            "step1": r1, "regressions": lab(regress), "spill_over": lab(spill),
            "persisting": lab(persist), "cleared": lab(cleared),
            "band_words_left_by_design": lab(by_design),
            "agreement": agree,
            # how often the advisory categories are raised (insinuation:
            # decides whether add_edge at the hypothesis is ever allowed)
            "advisory": {cat: {"review": len({p.finding.id for p in planned
                                              if (p.finding.category or "").lower() == cat}),
                               "cold_review": sum((f.category or "").lower() == cat
                                                  for f in cold.findings)}
                         for cat in RECORD_ONLY_CATEGORIES},
            "proposals": [{"id": p.finding.id, "action": p.action.type,
                           "items": list(p.action.items), "legal": p.reason == "legal proposal",
                           "note": p.reason, "also_resolves": list(p.action.also_resolves)}
                          for p in planned if p.status == "proposal"]}


def render_md(review, report):
    r = review["step1"]
    lines = ["# Whole-graph review", "",
             f"Review verdict: **{r['verdict']}** · the cold review's after the edits: "
             f"**{report['verdict']}** · issues: {report['issues']}", "",
             f"## Findings ({counts_text(report['step1'])})", ""]
    lines += split_md(report["step1"], lambda x: (
        f"- **{x['id']}** ({x['severity']}, {x['category']}) "
        f"[{', '.join(x['items'])}]"
        + (f" {{{x['confirmation']}}}" if x.get("confirmation") else "")
        + f" — {x['action'] or 'record'}: "
        f"{x['outcome']}{(' — ' + x['reason']) if x['reason'] else ''}"))
    for title, key in (("Regressions (edited items, newly flagged)", "regressions"),
                       ("Spill-over (untouched items, newly flagged)", "spill_over"),
                       ("Persisting", "persisting"),
                       ("Band words left by design after a number fit",
                        "band_words_left_by_design")):
        lines += ["", f"## {title}", ""]
        lines += [f"- {k}: " + "; ".join(v) for k, v in report[key].items()] or ["- none"]
    after = review["cold_review"]["findings"]
    lines += ["", f"## The cold review after the edits ({counts_text(after)})", ""]
    lines += split_md(after, lambda f: f"- **{f['id']}** ({f['severity']}, {f['category']}) "
                                       f"[{', '.join(f['items'])}]: {f['why_it_misleads']}")
    lines += ["", "## Model edits carried out (the hypothesis at full reveal)", ""]
    lines += [f"- {', '.join(e['findings'])}: "
              + ", ".join(f"{a['type']} {a['items']}" for a in e["actions"])
              + f" — {e['impact']['hypothesis_full_reveal'][0]:.3f} → "
              f"{e['impact']['hypothesis_full_reveal'][1]:.3f} "
              f"({e['impact']['shift_bits']:.2f} bits; the review so far "
              f"{e['impact']['round_shift_bits']:.2f})"
              for e in review.get("edits") or [] if e.get("impact")] or ["- none"]
    lines += ["", "## Advisory categories (recorded, never edited)", ""]
    lines += [f"- {cat}: {n['review']} in the review, {n['cold_review']} in the cold review "
              f"after the edits" for cat, n in report.get("advisory", {}).items()]
    lines += ["", "## Structure proposals", ""]
    lines += [f"- {x['id']}: {x['action']} {x['items']} — {x['note']}"
              for x in report["proposals"]] or ["- none"]
    return "\n".join(lines) + "\n"


def _annotate_document(doc, st, report, cold):
    """Add metadata.review, per-item review_edited and the cold review's
    findings as `review:` lines to the document."""
    j = json.loads(doc)
    h = st.history
    j.setdefault("metadata", {})["review"] = {
        "verdict": cold.verdict, "edits": h.edits or st.edits, "rounds": h.round,
        "plan_entries": h.plan_edits, "proposals": report["proposals"]}
    edge_items = {(e["source"], e["target"]): e for e in j.get("edges", [])}
    var_items = {v["id"]: v for v in j.get("variables", [])}
    evidence_edge = {v["evidence_for"]: edge_items.get((v["evidence_for"], v["id"]))
                     for v in j.get("variables", []) if v.get("evidence_for")}

    def target(kind, ref):
        return (var_items.get(ref) if kind == "node" else
                evidence_edge.get(ref) if kind == "evidence" else edge_items.get(tuple(ref)))
    for kind, ref in h.edited | st.edited:
        it = target(kind, ref)
        if it is not None:
            it.setdefault("metadata", {})["review_edited"] = True
    for f in cold.findings:
        for i in f.items:
            kind, ref = (("edge", tuple(i.split("->", 1))) if "->" in i else ("node", i))
            it = target(kind, ref)
            if it is not None:
                lines = it.setdefault("metadata", {}).setdefault("unresolved", [])
                lines.append(f"review: ({f.severity}, {f.category}) {f.why_it_misleads}")
    return json.dumps(j, indent=2, ensure_ascii=False) + "\n"


# ── entry points ────────────────────────────────────────────────────────────

class Progress:
    """The review's own checkpoint (2026-10-30), in its output folder —
    never the run's. `review_progress.json` keeps the round-1 result (with
    its ledger) and every permission verdict as it arrives;
    `review_state.pkl` keeps the live state after the edits, then the sweep
    and the cold review as each finishes. A resumed review skips what is
    there: a crash in the sweep costs neither the review call nor the
    edits. A crash INSIDE the edits re-runs every edit (the permission
    verdicts are kept). `key` ties the files to one input and its options;
    a mismatch refuses to resume."""

    def __init__(self, out, key, resume=False, log=print):
        import threading
        self.json_path = Path(out) / "review_progress.json"
        self.pkl_path = Path(out) / "review_state.pkl"
        self.lock = threading.Lock()
        self.data, self.state = {"key": key}, {}
        if not resume:
            for p in (self.json_path, self.pkl_path):
                p.unlink(missing_ok=True)
            return
        if self.json_path.exists():
            data = json.loads(self.json_path.read_text())
            if data.get("key") != key:
                raise SystemExit(f"{self.json_path}: saved for a different input or "
                                 f"options; run without --resume to start over")
            self.data = data
        if self.pkl_path.exists():
            import pickle
            with open(self.pkl_path, "rb") as fh:
                self.state = pickle.load(fh)
        done = [k for k in ("step1", "permission") if self.data.get(k)] + list(self.state)
        log(f"review: resuming — saved: {', '.join(done) or 'nothing'}")

    def put(self, k, v):
        with self.lock:
            self.data[k] = v
            tmp = self.json_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.data, indent=1, default=str))
            tmp.replace(self.json_path)

    def put_verdict(self, k, v):
        with self.lock:
            self.data.setdefault("permission", {})[k] = v
        self.put("permission", self.data["permission"])

    def put_state(self, k, v):
        import pickle
        with self.lock:
            self.state[k] = v
            tmp = self.pkl_path.with_suffix(".tmp")
            with open(tmp, "wb") as fh:
                pickle.dump(self.state, fh)
            tmp.replace(self.pkl_path)


#: the bookkeeping of ReviewState that the edits change (saved with the
#: post-edit state)
_ST_SAVED = ("doc", "edits", "edited", "fitted", "written", "claim_modes", "claim_checks",
             "h_start", "h_now", "notes", "history")


def _apply_plan_edits(d, plan_edits):
    """Put the review's plan entries back into a reloaded topic (a resumed
    review: the topic comes from the run's checkpoint)."""
    hints = [*(getattr(d.topic, "branch_hints", None) or []),
             *(getattr(d.topic, "gate_strands", None) or getattr(d.topic, "gate_hints", None)
               or [])]
    for h in hints:
        for e in getattr(h, "slots", None) or []:
            if e.node_id in plan_edits:
                e.entry, e.if_false = plan_edits[e.node_id]["after"], ""
    d.planned = slots.entries_of(d.topic)
    d.planned_alt = slots.if_false_of(d.topic)


def _restore_saved(st, saved):
    """Put the live decoration and the review's bookkeeping back as they
    were after the edits (a resumed review)."""
    for k in _ST_SAVED:
        if k == "history":           # in place: the round loop holds this object
            st.history.__dict__.update(copy.deepcopy(saved["st"][k]).__dict__)
        else:
            setattr(st, k, saved["st"][k])
    _restore_decoration(st.d, saved["snap"], st.history)
    _refresh_numbers(st, st.doc)


def _restore_decoration(d, snap, history):
    """The live decoration as a snapshot left it, with the review's plan
    entries put back into the topic."""
    d.index_graph(snap["graph"])
    d.annotations.clear()
    d.annotations.update(snap["annotations"])
    d.relations, d.blurbs = snap["relations"], snap["blurbs"]
    d.evidence_texts, d.gate_texts = snap["evidence"], snap["gate_texts"]
    d.constituent_texts = snap["constituents"]
    d.glossary = d.glossary_now()
    _apply_plan_edits(d, history.plan_edits)


def plan_from_review(path):
    """`--plan-from`: the round-1 result of an earlier review of the SAME
    run (its review.json), so the edits run on a plan already read — the
    test then measures the edit machinery, not a new sample of findings.
    Its own ledger comes with it (the stances are numbered against it)."""
    j = json.loads(Path(path).read_text())
    r = j.get("step1") or j["round1"]        # "round1" before 2026-11-04
    return {"result": {k: r[k] for k in ("verdict", "case_map_notes", "findings_list",
                                         "findings")},
            "ledger": r["ledger"], "stances_missing": r.get("stances_missing") or [],
            "hybrid": r.get("hybrid"), "source": str(path)}


def review_decoration(d, document, qc_report, *, seed=0, report_only=False, log=print,
                      progress=None, plan_from=None, history=None, cold=None):
    """Run ONE round of the whole-graph review on a finished decoration. `d`
    is the live Decoration, `document` its decorated JSON, `qc_report` the
    pipeline's structured QC report (a later round: the previous round's
    sweep as its `final`). `progress` (a `Progress`) checkpoints the round;
    `plan_from` (`plan_from_review`) replaces step 1, the hybrid review
    (`hybrid_round1`); `history` is what earlier rounds left
    (`review_rounds`; changed in place); `cold` a cold review already made of this document (the
    previous round's, after its edits). Returns {"document",
    "pre_review_document", "review", "qc_report", "markdown",
    "next_document"} — `next_document` is the reviewed case without the
    review's markers, the next round's input."""
    n_claims = len(d.graph["nodes"])
    if n_claims > SIZE_CAP:
        log(f"    review skipped: {n_claims} claims > the size cap {SIZE_CAP}")
        return {"document": document, "pre_review_document": document,
                "review": {"skipped": f"{n_claims} claims > {SIZE_CAP}"},
                "qc_report": qc_report}
    d.ckpt = None                    # never overwrite the run's checkpoint mid-review
    st = ReviewState(d=d, doc=document, seed=seed, log=log,
                     history=history if history is not None else History())
    st.fitted = set(st.history.fitted)
    st.q = {nid: n.q for nid, n in causal_graph.load(document, hypothesis=d.hyp_id).nodes.items()}
    pre_final = (qc_report or {}).get("final") or {}
    st.pre_final = pre_final                       # the sweep keeps what it does not re-judge
    u0 = d.client.usage_total()
    d.ctx("review:setup")
    leg = legality(d)
    saved = (progress and (progress.data.get("step1") or progress.data.get("round1"))) \
        or plan_from
    if saved:
        # a resumed review, or a plan read from an earlier review of this run
        result = ReviewResult.model_validate(saved["result"])
        plist, st.stances_missing = saved["ledger"], saved["stances_missing"]
        src = "saved progress" if saved is not plan_from else "from " + saved["source"]
        st.say(f"review step 1 reused ({src}): verdict {result.verdict}, "
               f"{counts_text(result.findings)}")
        st.hybrid = saved.get("hybrid")
    else:
        plist = findings_list(d, pre_final)
        st.say(f"review: {len(plist)} pipeline finding(s) in the ledger")
        d.ctx("review:1")
        result, st.hybrid = hybrid_round1(st, document, plist, leg, cold=cold)
        if result is None:
            return {"document": document, "pre_review_document": document,
                    "review": {"error": "the review call failed",
                               "gen_errors": d.gen_errors[-3:]}, "qc_report": qc_report}
        st.say(f"review step 1: verdict {result.verdict}, {counts_text(result.findings)}")
        st.stances_missing = _complete_stances(st, result, document, plist, leg)
    if progress and not progress.data.get("step1"):
        progress.put("step1", {"result": result.model_dump(), "ledger": plist,
                                "stances_missing": st.stances_missing,
                                "hybrid": st.hybrid})
    st.record_only_pairs = [tuple(p["items"]) for p in plist if p["record_only"]]
    if report_only:
        return _report_only(st, document, qc_report, plist, result, u0)
    units, planned = prescreen(st, result)
    build_notes(st, planned)
    state = progress.state if progress else {}
    if "post_edit" in state:
        _restore_saved(st, state["post_edit"])
        planned = state["post_edit"]["planned"]
        st.say(f"review: edits reused from saved progress ({len(st.edits)} committed)")
    elif units:
        d.ctx("review:permission")
        units = permission(st, permission_system(document), units, progress=progress)
        build_notes(st, planned)
        d.ctx("review:edits")
        for u in units:
            if u:
                ok = execute_unit(st, u)
                st.say(f"review unit [{', '.join(p.finding.id for p in u)}]: "
                       + ("committed" if ok else f"carried over — {u[0].reason}"))
        alts = alternative_units(st, planned)
        if alts:
            build_notes(st, planned)
            d.ctx("review:permission")
            alts = permission(st, permission_system(document), alts, progress=progress)
            d.ctx("review:edits")
            for u in alts:
                if u:
                    ok = execute_unit(st, u)
                    st.say(f"review unit [{u[0].finding.id}, alternative {u[0].action.type}]: "
                           + ("committed" if ok else f"carried over — {u[0].reason}"))
        _record_dead_ends(st, planned)
        st.history.fitted |= st.fitted
    if progress and "post_edit" not in state:
        progress.put_state("post_edit", {"snap": _snapshot(d), "planned": planned,
                                         "st": {k: getattr(st, k) for k in _ST_SAVED}})
    new_doc = document_text(st)                    # the case as the cold review reads it
    d.ctx("review:cold")

    def saved_or(key, fn):
        if key in state:
            st.say(f"review: {key} reused from saved progress")
            return state[key]
        out = fn()
        if progress and out is not None:
            progress.put_state(key, out)
        return out
    with ThreadPoolExecutor(max_workers=2) as ex:
        f_sweep = ex.submit(saved_or, "sweep", lambda: sweep(st))
        # the last round's cold review after the edits feeds the outsider
        # issues file: it reads at high effort (COLD_KIND_LAST)
        kind = (COLD_KIND_LAST if st.history.round >= getattr(st.history, "of", 1)
                else COLD_KIND)
        f_cold = ex.submit(saved_or, "cold_review", lambda: d.try_(
            "cold review", lambda: run_cold_review(st.client, strip_for_cold(new_doc),
                                                   kind=kind)))
        swept, cold_after = f_sweep.result(), f_cold.result()
    if cold_after is None:
        cold_after = ColdReviewResult(verdict="unknown", findings=[])
    report = round_report(st, planned, pre_final, swept, cold_after)
    st.history.rounds.append(_round_record(st, planned, report))
    st.history.edited |= st.edited
    st.history.edits += st.edits
    next_doc = document_text(st, qc_final=swept.get("final"))
    out_doc = _annotate_document(next_doc, st, report, cold_after)
    u1 = d.client.usage_total()
    review = {
        "step1": {"verdict": result.verdict, "case_map_notes": result.case_map_notes,
                   "findings_list": [s.model_dump() for s in result.findings_list],
                   "ledger": plist,
                   "hybrid": st.hybrid,
                   "stances_missing": getattr(st, "stances_missing", []),
                   "findings": [f.model_dump() for f in result.findings],
                   "plan": [{"id": p.finding.id,
                             "action": p.action.model_dump() if p.action else None,
                             "fallback_used": p.fallback_used, "size": p.size,
                             "status": p.status, "reason": p.reason,
                             "permission": getattr(p, "permission", None),
                             "failure_log": getattr(p, "failure_log", None)}
                            for p in planned]},
        "edits": st.edits,
        "sweep": swept,
        "cold_review": cold_after.model_dump(),
        "report": report,
        "usage": {k: (u1.get(k, 0) - u0.get(k, 0)) for k in u1
                  if isinstance(u1.get(k), (int, float))},
    }
    qc_out = dict(qc_report or {})
    qc_out["review"] = {"usage": review["usage"], "step1_verdict": result.verdict,
                        "findings": severity_counts(result.findings),
                        "committed": sum(p.status == "committed" for p in planned),
                        "carried_over": sum(p.status == "carry_over" for p in planned)}
    qc_out["round_report"] = report
    st.say(f"review: {qc_out['review']['committed']} edit(s) committed, the cold review's "
           f"verdict {cold_after.verdict}, {report['issues']} issue(s)")
    return {"document": out_doc, "pre_review_document": document, "review": review,
            "qc_report": qc_out, "markdown": render_md(review, report),
            "next_document": next_doc}


def _record_dead_ends(st, planned):
    """The round's edits the permission check refused, or whose unit failed
    (with no alternative committed for the finding): `DEAD_END_CAP` rounds of
    the same edit and it is recorded, not tried again."""
    fixed = {p.finding.id for p in planned if p.status == "committed"}
    for p in planned:
        if p.action is None or p.finding.id in fixed:
            continue
        if p.status == "carry_over" or (p.status == "refused"
                                        and p.reason.startswith("permission refused")):
            st.history.dead_ends.setdefault(_edit_sig(p.action), []).append(
                (st.history.round, _trunc(p.reason, 200)))


def _round_record(st, planned, report):
    """One round, as the next editing review reads it (`earlier_rounds_text`)."""
    why = {p.finding.id: p.finding.why_it_misleads for p in planned}
    return {"round": st.history.round,
            "findings": [{**{k: r[k] for k in ("id", "severity", "category", "items",
                                                 "action", "outcome", "reason")},
                          "why": why.get(r["id"], "")} for r in report["step1"]],
            "committed": len(st.edits)}


def _settled(history, f):
    """An earlier round's finding that `f` (a cold-review finding) restates
    and that round left unedited for good: refused, failed, recorded, or a
    structure proposal (same category, an item in common)."""
    for r in history.rounds:
        for g in r["findings"]:
            if (g["outcome"] in ("refused", "carry_over", "record", "proposal")
                    and (g["category"] or "").lower() == (f.category or "").lower()
                    and set(g["items"]) & set(f.items)):
                return True
    return False


def stop_reason(history, res, k, rounds):
    """Why the review stops after round k (None: run another round)."""
    review = res["review"]
    cold = ColdReviewResult.model_validate(review["cold_review"])
    open_cm = [f for f in cold.findings if (f.severity or "").lower() in ("critical", "major")]
    if not open_cm:
        return "the cold review after the edits raised no critical or major finding"
    if not review.get("edits"):
        return f"round {k} committed no edit"
    if all(_settled(history, f) for f in open_cm):
        return ("every critical or major finding left is one an earlier round refused, "
                "failed or recorded")
    if k >= rounds:
        return f"the round cap ({rounds})"
    return None


def review_rounds(d, document, qc_report, *, rounds=ROUNDS, out=None, resume=False,
                  key="", log=print, plan_from=None, **kw):
    """The review run again on its own output (user, 2026-11-02), at most
    `rounds` times. Round k+1 reads round k's reviewed case, with round k's
    sweep as its pipeline findings, round k's cold review after the edits
    as its own cold review (the same Part A read of the same text), and what
    earlier rounds did (`History`: the edits, the findings left unedited
    and why, the moves no round may undo, the rewrite counts, the plan
    entries the review replaced, the total impact budget). It stops after a
    round when `stop_reason` gives one. With `out`, each round's record and
    checkpoint go to out/round-k/ (`resume` continues from them). Returns
    the result of the last round with every round's record: "rounds" (one
    row each), "stopped", "earlier_rounds" (their full records) and every
    edit."""
    history = History(of=rounds)
    doc, qc, cold, results, table, stopped = document, qc_report, None, [], [], None
    for k in range(1, rounds + 1):
        history.round = k
        log(f"=== review round {k} (at most {rounds}) ===")
        progress = None
        if out is not None:
            rdir = Path(out) / f"round-{k}"
            rdir.mkdir(parents=True, exist_ok=True)
            rkey = hashlib.sha256(f"{key}\n{k}\n{doc}".encode()).hexdigest()[:16]
            progress = Progress(rdir, rkey, resume=resume, log=log)
        done = progress.state.get("round_done") if progress else None
        if done:
            res, history = done["res"], done["history"]
            history.of = rounds              # a history saved before `of` existed
            _restore_decoration(d, done["snap"], history)
            d.judged = done["judged"]
            log(f"review round {k}: reused from saved progress")
        else:
            res = review_decoration(d, doc, qc, log=log, progress=progress,
                                    plan_from=plan_from if k == 1 else None,
                                    history=history, cold=cold, **kw)
            if "next_document" not in res:          # skipped, or the review call failed
                results.append(res)
                stopped = (res["review"].get("error") or res["review"].get("skipped")
                           or "no review")
                break
            if progress:
                progress.put_state("round_done", {"res": res, "history": history,
                                                  "snap": _snapshot(d), "judged": d.judged})
            if out is not None:
                for name, text in output_files(res["document"], res["review"],
                                               res["qc_report"], res.get("markdown"),
                                               round_no=k).items():
                    (Path(out) / f"round-{k}" / name).write_text(text)
        results.append(res)
        table.append(_round_row(k, res, history, d.hyp_id))
        log(f"review round {k}: {table[-1]['committed']} edit(s) committed, "
            f"{table[-1]['open_critical_major']} critical/major left in the cold review, "
            f"{table[-1]['total_shift_bits']:.2f} bits moved in all")
        stopped = stop_reason(history, res, k, rounds)
        if stopped:
            break
        doc = res["next_document"]
        qc = {"final": (res["review"].get("sweep") or {}).get("final") or {}}
        cold = ColdReviewResult.model_validate(res["review"]["cold_review"])
    log(f"review: stopped after round {len(results)} — {stopped}")
    last = results[-1]
    if "next_document" not in last:
        return last
    u0 = d.client.usage_total()
    cold_conf = confirm_last_cold(d, last, progress, log=log)
    u1 = d.client.usage_total()
    conf_usage = {k: (u1.get(k, 0) - u0.get(k, 0)) for k in u1
                  if isinstance(u1.get(k), (int, float))}
    review = {**last["review"], "edits": history.edits, "rounds": table, "stopped": stopped,
              "plan_entries": history.plan_edits,
              "earlier_rounds": [r["review"] for r in results[:-1]],
              "last_cold_confirmation": cold_conf}
    qc_out = dict(qc_report or {})
    # the review of the whole structure: the last round's report
    qc_out["final_report"] = last["qc_report"].get("round_report")
    qc_out["review"] = {**(last["qc_report"].get("review") or {}),
                        "rounds": len(results), "stopped": stopped,
                        "committed": sum(r["committed"] for r in table),
                        "usage": _sum_usage([*(r["review"]["usage"] for r in results),
                                             conf_usage])}
    review["usage"] = qc_out["review"]["usage"]
    try:
        review["final_issues"] = review_issues.build(
            last["document"], sweep_final=(last["review"].get("sweep") or {}).get("final"),
            pre_review=(document, (qc_report or {}).get("final")),
            edited={_item_label(kind, ref) for kind, ref in history.edited},
            edits=history.edits, last_round=last["review"], rnd=len(results),
            cold=last["review"]["cold_review"]["findings"], cold_confirmation=cold_conf,
            rounds=history.rounds)
    except Exception as e:  # noqa: BLE001 — the outsider file never fails a review
        log(f"review: the outsider issues file failed: {e!r}")
        review["final_issues_error"] = repr(e)
    md = [f"# Whole-graph review: {len(results)} round(s)", "",
          f"Stopped: {stopped}", "", *rounds_table_md(table), ""]
    for k, r in enumerate(results, 1):
        md += [f"# Round {k}", "", r.get("markdown") or ""]
    return {"document": last["document"], "pre_review_document": document, "review": review,
            "qc_report": qc_out, "markdown": "\n".join(md)}


def confirm_last_cold(d, res, progress=None, log=print):
    """The last cold review's critical and major findings, confirmed as the
    review's step 1 confirms (`confirm_findings`: two judgments, a third on
    a split, the majority's severity) before the outsider issues file is
    written (user, 2026-11-04: a flag only one judgment raised is not an
    issue, and the cold review is one read). Returns {cold id: record};
    saved in the last round's progress."""
    if progress is not None and "cold_confirmed" in progress.state:
        log("review: the last cold review's confirmation reused from saved progress")
        return progress.state["cold_confirmed"]
    cold = ColdReviewResult.model_validate(res["review"]["cold_review"])
    todo = [f for f in cold.findings if (f.severity or "").lower() in ("critical", "major")]
    out = {}
    if todo:
        d.ctx("review:confirm-cold")
        ctx = SimpleNamespace(client=d.client, d=d)
        out = confirm_findings(ctx, strip_for_cold(res["next_document"]), todo,
                               workers=d.workers, only=True)
        log(f"review: the last cold review's {len(todo)} critical/major finding(s): "
            f"{sum(c['real'] for c in out.values())} confirmed")
    if progress is not None:
        progress.put_state("cold_confirmed", out)
    return out


def _sum_usage(usages):
    out = {}
    for u in usages:
        for k, v in (u or {}).items():
            if isinstance(v, (int, float)):
                out[k] = out.get(k, 0) + v
    return out


def _round_row(k, res, history, hyp):
    review, rep = res["review"], res["qc_report"].get("round_report") or {}
    conf = ((review["step1"].get("hybrid") or {}).get("confirmation") or {})
    after = review["cold_review"]["findings"]
    h_end = None
    if history.h_start is not None:
        h_end = causal_graph.full_reveal_credence(
            causal_graph.graph_from_document(res["next_document"]), hyp)
    # minor findings are counted apart from the critical and major ones
    found, left = severity_counts(review["step1"]["findings"]), severity_counts(after)
    return {"round": k, "findings": found["critical_major"],
            "minor_findings": found["minor"],
            "confirmed": sum(bool(c.get("real")) for c in conf.values()),
            "not_confirmed": sum(not c.get("real") for c in conf.values()),
            "committed": len(review.get("edits") or []),
            "cold_verdict": review["cold_review"]["verdict"],
            "open_critical_major": left["critical_major"],
            "open_minor": left["minor"], "issues": rep.get("issues"),
            "total_shift_bits": (abs(causal_graph.logit2(h_end)
                                     - causal_graph.logit2(history.h_start))
                                 if h_end is not None else 0.0),
            "calls": (review.get("usage") or {}).get("calls"),
            "cost": (review.get("usage") or {}).get("cost")}


def rounds_table_md(table):
    out = ["| round | critical/major findings | minor findings | confirmed | committed "
           "| cold review verdict | critical/major left | minor left "
           "| issues | bits moved (total) | calls | cost |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in table:
        cost = f"${r['cost']:.2f}" if isinstance(r.get("cost"), (int, float)) else "-"
        out.append(f"| {r['round']} | {r['findings']} | {r.get('minor_findings', '-')} "
                   f"| {r['confirmed']} | {r['committed']} "
                   f"| {r['cold_verdict']} | {r['open_critical_major']} "
                   f"| {r.get('open_minor', '-')} | {r['issues']} "
                   f"| {r['total_shift_bits']:.2f} | {r['calls'] or '-'} | {cost} |")
    return out


def _complete_stances(st, result, document, plist, leg):
    """Every ledger entry needs an endorse-or-dismiss stance (a ruling the
    rubric states and code now checks): entries the review left out get ONE
    follow-up call; whatever is still missing is returned and recorded."""
    given = {s.ref for s in result.findings_list}
    missing = [p for p in plist if p["ref"] not in given]
    if not missing:
        return []
    extra = st.d.try_("review stances", lambda: st.client.structured(
        kind="review_stances", schema=StanceList, system=review_system(),
        user=(review_message(document, plist, leg, earlier_rounds_text(st.history))
              + "\n\nNO STANCE YET — you gave no stance on these automated findings; "
                "return endorse or dismiss, with a reason, for each:\n"
              + findings_list_text(missing))))
    want = {p["ref"] for p in missing}
    if extra is not None:
        result.findings_list += [s for s in extra.findings_list if s.ref in want]
    left = sorted(want - {s.ref for s in result.findings_list},
                  key=lambda r: int(r[1:]))
    if left:
        st.say(f"review: still no stance on {', '.join(left)} after one follow-up")
    return left


def _report_only(st, document, qc_report, plist, result, u0):
    """`--report-only` (spec §2): step 1 alone — the review's verdict,
    stances and findings with the actions it WOULD take, pre-screened for
    legality but never staged; no permission check, no sweep, no cold
    review after edits. The document is returned unchanged."""
    _units, planned = prescreen(st, result)
    u1 = st.d.client.usage_total()
    review = {
        "report_only": True,
        "step1": {"verdict": result.verdict, "case_map_notes": result.case_map_notes,
                   "findings_list": [s.model_dump() for s in result.findings_list],
                   "ledger": plist,
                   "hybrid": st.hybrid,
                   "stances_missing": getattr(st, "stances_missing", []),
                   "findings": [f.model_dump() for f in result.findings],
                   "plan": [{"id": p.finding.id,
                             "action": p.action.model_dump() if p.action else None,
                             "fallback_used": p.fallback_used, "size": p.size,
                             "would_be": p.status, "reason": p.reason}
                            for p in planned]},
        "usage": {k: (u1.get(k, 0) - u0.get(k, 0)) for k in u1
                  if isinstance(u1.get(k), (int, float))},
    }
    qc_out = dict(qc_report or {})
    qc_out["review"] = {"report_only": True, "usage": review["usage"],
                        "step1_verdict": result.verdict,
                        "findings": severity_counts(result.findings)}
    lines = ["# Whole-graph review (report only)", "",
             f"Verdict: **{result.verdict}** · {counts_text(result.findings)}", "",
             "## Branches", "", result.case_map_notes or "-", "", "## Findings", ""]
    for f in result.findings:
        a = f.action
        band = f" → {a.to_band}" if a.to_band else ""
        act = f"{a.type} {list(a.items)}{band}" if a.type else "-"
        cn = _confirmation_note(st, f.id)
        lines.append(f"- **{f.id}** ({f.severity}, {f.category}) [{', '.join(f.items)}]"
                     + (f" {{{cn}}}" if cn else "")
                     + f": {f.why_it_misleads} — quoted: \"{f.quote}\" — would do: {act}")
    lines += ["", "## Stances on the pipeline's findings", ""]
    lines += [f"- {s.ref}: {s.stance} — {s.reason}" for s in result.findings_list] or ["- none"]
    st.say(f"review (report only): verdict {result.verdict}, {counts_text(result.findings)}")
    return {"document": document, "pre_review_document": document, "review": review,
            "qc_report": qc_out, "markdown": "\n".join(lines) + "\n"}


def load_folder(folder, client, *, workers=8, log=print, scratch=None):
    """Rebuild a finished run's Decoration from its folder (document +
    checkpoint), without touching the folder's own checkpoint."""
    import shutil

    from . import pipeline
    from .decoration import Decoration
    folder = Path(folder)
    doc = (folder / pipeline.DOCUMENT_FILE).read_text()
    loaded = causal_graph.load(doc)
    graph = causal_graph.skeleton(loaded, evidence_observed=causal_graph.EVIDENCE_OBSERVED)
    ck_src = folder / "decoration_checkpoint.json"
    ck = Path(scratch or folder) / "review_checkpoint.json"
    shutil.copyfile(ck_src, ck)
    hyp_id = pf_core.hypothesis_id(graph["nodes"])
    if pipeline._load_checkpoint(str(ck), graph, hyp_id) is None:
        raise SystemExit(f"{ck_src}: the checkpoint does not match this document")
    p = pipeline._prepare(client, graph, checkpoint_path=str(ck), resume=True,
                          concurrency=workers, log=log)
    pre = p["preload"] or {}
    d = Decoration(client, graph, p["topic"], p["hyp_id"], p["annotations"],
                   p["reannotate"], workers, gates=True, preload=pre, ckpt=None,
                   log=log)
    d.relations = dict(pre.get("relations") or {})
    d.blurbs = dict(pre.get("blurbs") or {})
    d.evidence_texts = dict(pre.get("evidence_texts") or {})
    d.gate_texts = dict(pre.get("gate_texts") or {})
    d.constituent_texts = dict(pre.get("constituent_texts") or {})
    qc = json.loads((folder / "qc_report.json").read_text())
    return d, doc, qc


#: the review's files (user, 2026-10-30): the reviewed graph, and our
#: summary of every finding still standing after it (review-summary.*;
#: each round's own: round-summary.*). Only the files an outsider is given
#: carry "final" (user, 2026-11-04): final-graph.json, final-issues.json /
#: .md, final-graph.png, final-viewer.html (`review_issues`).
REVIEWED_FILE = "reviewed-graph.json"
SUMMARY_FILES = ("review-summary.json", "review-summary.md")
ROUND_SUMMARY_FILES = ("round-summary.json", "round-summary.md")


def review_summary(review, report):
    """Every finding still standing after the review (or after one round),
    from every source: the last cold review of the reviewed graph; the
    pipeline checks the sweep still flags (persisting, newly flagged on
    edited items, newly flagged elsewhere); the last round's findings not
    fixed (recorded, proposed, refused, over the limit, failed, or still
    raised by the cold review), each with its reason; the structure
    proposals."""
    report = report or {}
    cold = (review.get("cold_review") or {}).get("findings") or []
    not_fixed = [r for r in report.get("step1") or [] if r.get("outcome") != "fixed"]
    return {
        "verdict": report.get("verdict"),
        "issues": report.get("issues"),
        "edits_committed": len(review.get("edits") or []),
        # minor findings counted apart from the critical and major ones
        "counts": {"cold_review": severity_counts(cold),
                   "step1_not_fixed": severity_counts(not_fixed)},
        "cold_review": cold,
        "cold_confirmation": review.get("last_cold_confirmation") or {},
        "pipeline_checks": {k: report.get(k) or {}
                            for k in ("persisting", "regressions", "spill_over")},
        "step1_not_fixed": not_fixed,
        "structure_proposals": report.get("proposals") or [],
        "advisory": report.get("advisory") or {},
        "rounds": review.get("rounds") or [],
        "stopped": review.get("stopped"),
        "plan_entries": review.get("plan_entries") or {},
    }


def render_summary_md(s, title="Review summary: the findings still standing"):
    sev = {"critical": 0, "major": 1, "minor": 2}
    lines = [f"# {title}", "",
             f"Verdict (the last cold review): **{s['verdict']}** · issues: {s['issues']} · "
             f"edits committed: {s['edits_committed']}", ""]
    if s.get("rounds"):
        lines += ["## Rounds", "", f"Stopped: {s['stopped']}", "",
                  *rounds_table_md(s["rounds"]), ""]
        if s.get("plan_entries"):
            lines += [f"Plan entries replaced by the review: "
                      f"{', '.join(sorted(s['plan_entries'], key=slots._nat))}", ""]
    lines += ["## The last cold review of the reviewed graph (rubric Part A, no pipeline "
              f"findings): {counts_text(s['cold_review'])}", ""]
    conf = s.get("cold_confirmation") or {}

    def confirmed(f):
        c = conf.get(f["id"])
        if not c:
            return ""
        n = sum(bool(v.get("real")) for v in c.get("verdicts") or [])
        return (f" {{confirmed {n} of {len(c.get('verdicts') or [])}"
                + (f", {c['severity_before']} → {c['severity']}"
                   if c.get("severity") != c.get("severity_before") else "") + "}"
                if c.get("real") else
                f" {{NOT confirmed: {n} of {len(c.get('verdicts') or [])} found it real}}")
    lines += split_md(sorted(s["cold_review"], key=lambda f: sev.get(f["severity"], 3)),
                      lambda f: f"- **{f['id']}** ({f['severity']}, {f['category']}) "
                                f"[{', '.join(f['items'])}]{confirmed(f)}: {f['why_it_misleads']}"
                                + (f" — quoted: \"{f['quote']}\"" if f.get("quote") else ""))
    for title, key in (("Pipeline checks still flagging (flagged before the review too)",
                        "persisting"),
                       ("Pipeline checks newly flagging items the review edited",
                        "regressions"),
                       ("Pipeline checks newly flagging items the review left alone",
                        "spill_over")):
        lines += ["", f"## {title}", ""]
        lines += [f"- {k}: " + "; ".join(v)
                  for k, v in s["pipeline_checks"][key].items()] or ["- none"]
    lines += ["", "## Findings of the last round not fixed: "
              f"{counts_text(s['step1_not_fixed'])}", ""]
    lines += split_md(sorted(s["step1_not_fixed"], key=lambda r: sev.get(r["severity"], 3)),
                      lambda r: f"- **{r['id']}** ({r['severity']}, {r['category']}) "
                                f"[{', '.join(r['items'])}] "
                                f"— {r['action'] or 'record'}: {r['outcome']}"
                                + (f" — {r['reason']}" if r.get("reason") else ""))
    lines += ["", "## Structure proposals (never carried out)", ""]
    lines += [f"- {x['id']}: {x['action']} {x['items']} — {x['note']}"
              for x in s["structure_proposals"]] or ["- none"]
    if s["advisory"]:
        lines += ["", "## Advisory categories (recorded, never edited)", ""]
        lines += [f"- {cat}: {n['review']} in the last review, {n['cold_review']} in the "
                  f"last cold review" for cat, n in s["advisory"].items()]
    return "\n".join(lines) + "\n"


def output_files(document, review, qc_report, markdown=None, *, round_no=None):
    """{file name: text} of the review's outputs, for every writer (this
    module's, the pipeline CLI's `--review`, the harness drivers): always
    the full record (review.json, review.md); after a review that ran its
    edits, the reviewed graph (`reviewed-graph.json`) and our summary of
    every finding still standing (review-summary.json / .md; for one round,
    `round_no`, round-summary.json / .md); after the last round, the
    outsider files final-graph.json and final-issues.json / .md
    (`review_issues`; their pictures: `review_issues.write_final_pictures`).
    The pipeline's own document and QC report are never replaced."""
    files = {"review.json": json.dumps(review, indent=2, default=str)}
    if markdown:
        files["review.md"] = markdown
    if review.get("report_only") or review.get("skipped") or review.get("error"):
        return files
    qc_report = qc_report or {}
    s = review_summary(review, qc_report.get("final_report")
                       or qc_report.get("round_report"))
    files[REVIEWED_FILE] = document
    if round_no is None:
        files[SUMMARY_FILES[0]] = json.dumps(s, indent=2, default=str)
        files[SUMMARY_FILES[1]] = render_summary_md(s)
        files.update(review_issues.final_files(document, review))
    else:
        files[ROUND_SUMMARY_FILES[0]] = json.dumps(s, indent=2, default=str)
        files[ROUND_SUMMARY_FILES[1]] = render_summary_md(
            s, title=f"Round {round_no}: the findings still standing")
    return files


def write_outputs(out, res, *, title=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name, text in output_files(res["document"], res["review"], res["qc_report"],
                                   res.get("markdown")).items():
        (out / name).write_text(text)
    (out / "qc_report.json").write_text(json.dumps(res["qc_report"], indent=2, default=str))
    try:
        from . import cg_viewer
        cg_viewer.write_viewer(res["document"], out / "viewer.html", title=title or out.name)
    except Exception as e:  # noqa: BLE001
        print(f"viewer.html skipped: {e!r}", flush=True)
    review_issues.write_final_pictures(out, title=title or out.name,
                                       log=lambda m: print(m, flush=True))


def review_folder(folder, client, *, out=None, seed=0, report_only=False,
                  workers=8, log=print, resume=False, plan_from=None, rounds=ROUNDS):
    """Review a finished run folder into `out`, in at most `rounds` rounds
    (`review_rounds`; each round's record in out/round-k/). `resume`
    continues from the saved progress in `out`; `plan_from` (a review.json
    of an earlier review of this run) supplies round 1's step-1 result
    instead of a review call."""
    out = Path(out or Path(folder) / "review")
    out.mkdir(parents=True, exist_ok=True)
    d, doc, qc = load_folder(folder, client, workers=workers, log=log, scratch=out)
    plan = plan_from_review(plan_from) if plan_from else None
    key = hashlib.sha256("\n".join([
        doc, str(seed), str(report_only),
        json.dumps(plan["result"], sort_keys=True) if plan else ""]).encode()).hexdigest()[:16]
    if report_only:
        progress = Progress(out, key, resume=resume, log=log)
        res = review_decoration(d, doc, qc, seed=seed, report_only=True, log=log,
                                progress=progress, plan_from=plan)
    else:
        res = review_rounds(d, doc, qc, rounds=rounds, out=out, resume=resume, key=key,
                            log=log, plan_from=plan, seed=seed)
    write_outputs(out, res, title=Path(folder).name)
    return res


def main():
    import argparse

    from . import pipeline
    from .client import LLMClient
    ap = argparse.ArgumentParser(description="whole-graph review of a finished run")
    ap.add_argument("folder", help="a run folder (decorated document + checkpoint + QC report)")
    ap.add_argument("-o", "--out", default=None, help="output folder (default <folder>/review)")
    ap.add_argument("--seed", type=int, default=0, help="seed of the band-median noise")
    ap.add_argument("--report-only", action="store_true", help="review only; no edits")
    ap.add_argument("--resume", action="store_true",
                    help="continue from the review's saved progress in the output folder")
    ap.add_argument("--plan-from", default=None,
                    help="an earlier review.json of this run: reuse its round-1 result "
                         "instead of a new review call")
    ap.add_argument("--rounds", type=int, default=ROUNDS,
                    help=f"at most this many review rounds (default {ROUNDS})")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--provider", default=pipeline._DEF_PROVIDER)
    ap.add_argument("--model", default=None)
    ap.add_argument("--mock", action="store_true", help="offline oracle mock")
    ap.add_argument("--env-file", default=None)
    args = ap.parse_args()
    if args.env_file:
        pipeline._load_env_file(args.env_file)
    folder = Path(args.folder)
    log_path = str(Path(args.out or folder / "review") / "llm_log.csv")
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    if args.mock:
        doc = json.loads((folder / pipeline.DOCUMENT_FILE).read_text())
        client = LLMClient(provider=args.provider, model=args.model,
                           mock=pipeline.oracle_mock(doc), log_path=log_path)
    else:
        client = LLMClient(provider=args.provider,
                           model=args.model or pipeline._DEF_MODEL, log_path=log_path)
    res = review_folder(folder, client, out=args.out, seed=args.seed,
                        report_only=args.report_only,
                        workers=args.concurrency, log=lambda m: print(m, flush=True),
                        resume=args.resume, plan_from=args.plan_from, rounds=args.rounds)
    if res["review"].get("report_only"):
        r1 = res["review"]["step1"]
        print(f"\n=== REVIEW DONE (report only): verdict {r1['verdict']}, "
              f"{counts_text(r1['findings'])} ===", flush=True)
        return
    rep = res["qc_report"].get("final_report") or {}
    print(f"\n=== REVIEW DONE: {len(res['review'].get('rounds') or [])} round(s), last cold "
          f"verdict {rep.get('verdict')}, {rep.get('issues')} issue(s) ===", flush=True)


if __name__ == "__main__":
    main()
