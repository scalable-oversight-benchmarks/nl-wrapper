"""The live check of every prompt example (cleanup G9.B.3): each example of
the register (`tests/data/prompt_examples.json`) through every JUDGED check
its kind of text meets in a run, with the production check functions — so
the production prompts, schemas and vote rules (one judgment; a flag gets a
confirming one; a split a third) are what runs.

    python tools/judge_prompt_examples.py                      # dry run: the plan and its cost
    python tools/judge_prompt_examples.py --run --backend mock # offline, end to end
    python tools/judge_prompt_examples.py --run --backend claude-code [--yes]

Only the GOOD examples that are whole texts run (user, 2026-11-07: no
example we show a model may trip a check; the BAD ones are the zero-call
test's, tests/test_prompt_examples.py). Each plays its role in the SMALLEST
case its check needs — a graph dict, a glossary and the texts, in the shapes
the check functions take — its context filling the other roles; a role the
context lacks is a neutral filler, recorded as `built`. Identical cases are
judged once. Expected: every check passes; a flag (or an advisory) is a
mismatch to settle by hand. The checks stage 2 gained after the first
build (the hypothesis tie, the unstated premise, the cause order, the gate
strand) are planned where an example's case meets them in a run; today no
registered example gives two causes unequal strengths or a gate a claim
behind it, so the last two plan nothing. An example no check can be built for is listed
with the reason, never skipped silently. (OVERRIDES still carries the BAD
rows' owner checks from the first draft; they are not planned.)

The dry run (the default) builds no client. `--run` writes `<out>.json`
(every (example, check) pair: expected, got, the judges' notes, the calls)
and `<out>.md` (mismatches first, then a per-check summary), and the call
log `<out>.llm_log.csv`. A model backend is built as the runner builds it
(`runner.BACKENDS`, the call budget from `--concurrency`), WITHOUT the run's
JudgmentMemo: every judgment is asked. A model run prints the plan and asks
before the first call (`--yes` skips the question).
"""
import argparse
import contextvars
import json
import re
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
for _p in (ROOT, ROOT / "tools"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from nl_wrapper import calibration as C  # noqa: E402
from nl_wrapper import describe, errors, util  # noqa: E402
from nl_wrapper import qc as Q  # noqa: E402
from nl_wrapper.client import DEFAULT_MODEL  # noqa: E402
from nl_wrapper.reasons.assembly import assemble_factor_relation  # noqa: E402
from nl_wrapper.reasons.evidence import assemble_evidence  # noqa: E402
from nl_wrapper.reasons.gates import assemble_gate_relation  # noqa: E402

DATA = ROOT / "tests" / "data" / "prompt_examples.json"
#: the setting a built definition case is read in: what every real case's
#: setting tells the definition judge, and nothing of its own
BUILT_SETTING = ("One inquiry into one episode: every claim below is about the same events, "
                 "in the same place and season.")
DEFAULT_OUT = ROOT / "docs" / "prompt-review-2026-11" / "example-verdicts"
HARNESS = Path.home() / "Claude" / "claude-code-harness"

# ── the checks ─────────────────────────────────────────────────────────────
#: every judged check this tool runs, in report order: (call kind(s), what it
#: judges). Stage 2's claim checks, its text checks, then stage 1's plan check
CHECKS = {
    "restatement": ("qc_restatement", "a link's two claims (a part and its whole: rewording)"),
    "isolation": ("qc_isolation", "a claim against every claim it must not inform"),
    "hyp_tie": ("qc_hyp_tie", "a claim against the question in dispute, its causes held"),
    "premise": ("qc_premise", "an outcome's links, from their claims: a fact neither states"),
    "cause_order": ("qc_cause_order", "an outcome's causes of unequal strength, from their claims"),
    "coparent": ("qc_coparents", "an outcome's causes, parallel and independent"),
    "cluster": ("qc_cluster + qc_coupling", "two strands' claims (screen, then confirmation)"),
    "gate_family": ("qc_gate_family", "a gate against the cause of its link"),
    "gate_alone": ("qc_gate_alone", "a gate against the outcome of its link"),
    "gate_strand": ("qc_gate_strand", "the claims behind a gate against its link"),
    "definition": ("qc_definition", "a whole and its parts' claims"),
    "edge": ("qc_factors", "a link text: its two factors and reliance"),
    "mechanism": ("qc_mechanism", "a link text against its claims as stated"),
    "link_consistency": ("qc_link_consistency", "one outcome's link texts together"),
    "gate_text": ("qc_factors + qc_gate_effect", "a gate text: its gated factors and change"),
    "evidence": ("qc_evidence", "a report: the factor it conveys"),
    "observation": ("qc_observation + qc_screening", "a report's observation, and screening off"),
    "credence": ("qc_credence", "a starting-credence text"),
    "constituent": ("qc_constituent", "a whole's part texts"),
    "plan_isolation": ("plan_isolation", "a plan entry against the entries it must not inform"),
    "plan_gate_alone": ("plan_gate_alone", "a planned gate against its link's outcome"),
    "entry_audit": ("subtopic_audit", "the plan's entries and links (two judgments, a third on a split)"),
    "shape_audit": ("subtopic_audit", "the plan's strands (two judgments, a third on a split)"),
}

#: (calls on a clean pass, calls at most) per judged item: `majority` asks
#: once, twice on a flag, three times on a split; a gate text and a report's
#: observation are two judgments each; an audit always asks twice
COST = {"gate_text": (2, 6), "observation": (2, 6), "entry_audit": (2, 3),
        "shape_audit": (2, 3)}

#: a flag's expected extra calls, for the point estimate
FLAG_EXTRA = 1.3

# ── the fillers and reasons ────────────────────────────────────────────────
#: an unrelated claim, for an isolation check whose case has no target
FILLER_OTHER = "A travelling choir sang in the town hall on the first Sunday of that winter."
GRAIN = "Grain prices in the town doubled that winter."
VESTRY = "The vestry door was forced open on the night of the chapel theft."
#: an observation that reads at about a substantial step on VESTRY (the live
#: run read "fresh splinters around the lock" as dramatic, G9 2026-11-07)
VESTRY_OBS = "The verger's night log notes a bent latch-plate on the vestry door at dawn"
LEASE = "The Hallam wharf lease changed hands in the spring of 1890."
WATCH = {"cause": "the night watch was stood down", "outcome": "the strongroom was entered",
         "gate": "the strongroom corridor lay outside the beat the night watch patrolled"}

FRAGMENT = "a fragment, not a whole text: the prompt quotes part of one"
DESCRIBES = "it describes a defect in words of the prompt's own, not a text any check reads"
LONE_ENTRY = ("a lone plan entry: the plan check and both audits judge an entry against its "
              "plan's linked slots and hypothesis, none in context, and a built plan would "
              "decide the verdict (its wording is the zero-call screen test's)")
JUDGE_NOTE = ("a judge's own wrong reasoning, which its prompt tells it not to count: no check "
              "judges it as a text")
REVIEW_LINE = ("a reviewer's reasoning or edit in the rubric's words; the review's "
               "confirmation judge (review_confirm) reads a whole decorated case and a "
               "finding on it, and this line names neither")
PHRASE = "a quoted phrase, not a whole text"


def no_owner(rule):
    return f"no judged check owns its rule ({rule})"


#: per example: "owner" (the check a bad example must fail), "skip" (why no
#: case can be built), or the pieces of its case the register's context does
#: not give in a usable shape: "context" (merged over the row's), "text" (the
#: text as it plays its role), "pair" / "parts" (the claims judged with it,
#: "@<id>" for another example's text), "relation", "consistency",
#: "cluster", "plan", "observation", "source", "built" (what was made up)
OVERRIDES = {
    # stage 1: the worked plan (BRANCH_SYSTEM) is read from the prompt itself
    "stage1-40": {"owner": "entry_audit", "plan": "holds_off_ledger"},
    "stage1-69": {"owner": "entry_audit", "plan": "holds_off_ledger"},
    "stage1-80": {"owner": "gate_alone"},
    "stage1-14": {"skip": LONE_ENTRY}, "stage1-15": {"skip": LONE_ENTRY},
    "stage1-48": {"skip": LONE_ENTRY + "; an argumentative entry is no audit's question (D-07)"},
    "stage1-53": {"skip": LONE_ENTRY}, "stage1-84": {"skip": LONE_ENTRY},
    "review-34": {"skip": LONE_ENTRY},
    # claims
    "claims-6": {"owner": "restatement"},
    "claims-10": {"skip": no_owner("a vague claim: the claim writer's rule")},
    "claims-13": {"owner": "restatement", "context": {"outcome": "The clerk drowned in the river."},
                  "built": ["outcome: the case's question, from the claim's own words"]},
    "claims-18": {"skip": no_owner("a truism: the claim writer's rule")},
    "claims-19": {"skip": no_owner("a bare absence: the claim writer's rule")},
    "claims-22": {"owner": "restatement",
                  "context": {"outcome": "The spring campaign was paid for."}},
    "claims-23": {"context": {"outcome": "The spring campaign was paid for."}},
    "claims-24": {"skip": no_owner("a bare verdict with no outcome given: the zero-call verdict screen")},
    "claims-25": {"skip": no_owner("a partial verdict with no outcome given: the zero-call verdict screen")},
    "claims-26": {"skip": no_owner("an attributed verdict with no outcome given: the zero-call verdict screen")},
    "claims-32": {"owner": "coparent", "pair": ["@claims-32", "@claims-33"],
                  "context": {"outcome": GRAIN}, "built": ["outcome"]},
    "claims-33": {"owner": "coparent", "pair": ["@claims-32", "@claims-33"],
                  "context": {"outcome": GRAIN}, "built": ["outcome"]},
    "claims-37": {"pair": ["@claims-37", "@claims-39"]},
    "claims-38": {"owner": "coparent", "pair": ["@claims-37", "@claims-38"]},
    "claims-39": {"pair": ["@claims-37", "@claims-39"]},
    "claims-52": {"skip": no_owner("a dangling reference: the zero-call dangling screen")},
    "claims-55": {"skip": DESCRIBES},
    "claims-56": {"cluster": {
        "other": "The Holm parish court entered the miller's debts in its roll.",
        "x_effect": "The underwriters cut the mill's insured value at its renewal.",
        "other_effect": "The miller's creditors pressed him for payment that quarter.",
        "hypothesis": "The mill fire was set deliberately."},
        "built": ["the other strand's claim (the Holm court roll, from the prompt)",
                  "each strand's outcome", "the hypothesis"]},
    "claims-57": {"owner": "restatement"},
    "claims-64": {"skip": no_owner("two claims joined by 'and': the claim writer's rule")},
    "claims-67": {"skip": no_owner("a claim about its record: the claim writer's rule")},
    "claims-72": {"skip": no_owner("the tense: the claim writer's rule")},
    "claims-74": {"owner": "isolation"},
    "claims-77": {"owner": "isolation"},
    "claims-81": {"context": {"outcome": "The mill fire was set deliberately."}},
    "claims-89": {"relation": {"if_true": "@claims-89", "if_false": "@claims-90",
                               "up": "dramatic", "down": "moderate"}},
    "claims-90": {"relation": {"if_true": "@claims-89", "if_false": "@claims-90",
                               "up": "dramatic", "down": "moderate"}},
    "claims-91": {"owner": "mechanism",
                  "context": {"cause": "The cooperage's owner renewed its fire policy at a "
                                       "fresh valuation that spring.",
                              "outcome": "The fire that destroyed the cooperage was started "
                                         "deliberately."},
                  "relation": {"if_true": "@claims-91", "if_false": "@claims-90",
                               "up": "dramatic", "down": "moderate"},
                  "built": ["cause, outcome and the other clause: the worked split's own"]},
    "claims-102": {"parts": ["@claims-102", "@claims-103"]},
    "claims-103": {"parts": ["@claims-102", "@claims-103"]},
    "claims-108": {"owner": "definition", "text": "the limit was below 30 mph"},
    "claims-110": {"parts": ["@claims-110", "@claims-111"]},
    "claims-111": {"parts": ["@claims-110", "@claims-111"]},
    "claims-120": {"owner": "gate_alone",
                   "context": {"gated_cause": "A frost warning was posted for the valley's orchards.",
                               "gated_outcome": "The orchard's crop was lost to frost that spring."},
                   "built": ["cause", "outcome"]},
    "messages-39": {"owner": "gate_alone",
                    "context": {"cause": "A frost warning was posted for the valley's orchards.",
                                "outcome": "The orchard's crop was lost to frost that spring."},
                    "built": ["cause", "outcome"]},
    # the judges' prompts
    **{f"judges-{n}": {"owner": "restatement"} for n in (5, 6, 7, 8, 9, 10, 19, 20, 21, 25)},
    "judges-26": {"parts": ["@judges-26", "@judges-27"]},
    "judges-27": {"parts": ["@judges-26", "@judges-27"]},
    "judges-29": {"parts": ["@judges-29", "the mill paid for wages outside its budget",
                            "the mill paid for legal fees outside its budget"],
                  "built": ["the whole's two other heads, as parts"]},
    "judges-31": {"skip": JUDGE_NOTE}, "judges-42": {"skip": JUDGE_NOTE},
    "judges-45": {"skip": JUDGE_NOTE}, "judges-51": {"skip": JUDGE_NOTE},
    "judges-33": {"owner": "coparent",
                  "pair": ["the shortage was the product of a coordinated squeeze",
                           "foreign merchants coordinated a restriction of shipments"],
                  "context": {"outcome": GRAIN}, "built": ["outcome"]},
    "judges-34": {"owner": "coparent",
                  "pair": ["a late frost struck the valley in April",
                           "the orchard's blossom was killed in April"],
                  "context": {"outcome": "The valley's apple harvest failed that year."},
                  "built": ["outcome"]},
    "judges-43": {"owner": "gate_family"},
    "judges-58": {"owner": "gate_alone"},
    **{f"judges-{n}": {"skip": DESCRIBES} for n in (70, 71, 72, 73, 74, 75, 79, 80)},
    # the review's rubric and messages
    "review-9": {"skip": DESCRIBES},
    "review-13": {"skip": FRAGMENT}, "review-21": {"skip": FRAGMENT},
    "review-22": {"skip": FRAGMENT}, "review-23": {"skip": FRAGMENT},
    "review-24": {"skip": FRAGMENT}, "review-35": {"skip": FRAGMENT},
    "review-40": {"skip": FRAGMENT}, "review-42": {"skip": FRAGMENT},
    "review-43": {"skip": FRAGMENT}, "review-44": {"skip": FRAGMENT},
    "review-45": {"skip": FRAGMENT}, "review-47": {"skip": FRAGMENT},
    "review-58": {"skip": FRAGMENT},
    "review-27": {"skip": no_owner("an invented fact in an effect sentence: the review's A6.12; "
                                   "stage 2's evidence judge grades the factor only")},
    "review-39": {"skip": no_owner("a term of art: the review's A6.18")},
    "review-62": {"skip": DESCRIBES + " (its parts are described, not given)"},
    "review-51": {"skip": REVIEW_LINE}, "review-52": {"skip": REVIEW_LINE},
    "review-64": {"skip": REVIEW_LINE},
    "review-17": {"owner": "definition", "parts": ["@review-17", "@review-18"],
                  "context": {"whole": "@review-16", "operator": "and"},
                  "built": ["whole: the rubric's sound whole (review-16)"]},
    "review-18": {"owner": "definition", "parts": ["@review-17", "@review-18"],
                  "context": {"whole": "@review-16", "operator": "and"},
                  "built": ["whole: the rubric's sound whole (review-16)"]},
    "review-54": {"owner": "link_consistency", "consistency": "bells"},
    "review-55": {"owner": "link_consistency", "consistency": "bells"},
    "review-56": {"owner": "gate_alone",
                  "context": {"cause": "The spring flood cracked the mill's sluice."},
                  "built": ["cause"]},
    "review-61": {"owner": "gate_alone",
                  "context": {"cause": "Floodwater loosened the toll bridge's planking."},
                  "built": ["cause"]},
    "review-74": {"context": {"claim": VESTRY}, "observation": VESTRY_OBS,
                  "built": ["claim", "observation"]},
    "review-84": {"text": "the claim's odds rise considerably", "context": {"claim": VESTRY},
                  "observation": VESTRY_OBS,
                  "built": ["claim", "observation", "its 'Given this,' frame left to assembly"]},
    "review-1": {"context": {"claim": LEASE}, "built": ["claim"]},
    "review-82": {"owner": "gate_alone"},
    "messages-14": {"owner": "definition"},
    "messages-19": {"owner": "definition",
                    "context": {"whole": "the driver was going over 30 mph", "operator": "AND"},
                    "built": ["whole: the same message's (messages-14)"]},
    "messages-17": {"parts": ["@messages-17", "@messages-18"]},
    "messages-18": {"parts": ["@messages-17", "@messages-18"]},
    "messages-21": {"parts": ["@messages-21", "@messages-22"]},
    "messages-22": {"parts": ["@messages-21", "@messages-22"]},
    "messages-42": {"skip": FRAGMENT},
    "messages-44": {"context": {"claim": VESTRY}, "observation": VESTRY_OBS,
                    "built": ["claim", "observation"]},
    # the text writers
    "texts-24": {"gate_world": True, "built": ["the gate, its cause and outcome",
                                               "the other clause"]},
    "texts-38": {"observation": "@texts-37", "source": "a smith's bill"},
    "texts-39": {"skip": no_owner("an effect presuming a finding no claim states: the evidence "
                                  "writer's rule; stage 2's evidence judge grades the factor only")},
    "texts-41": {"source": "Miller Ysolde Brack's intake ledger"},
    "texts-42": {"owner": "observation", "source": "the reeve's barn book"},
    "texts-46": {"skip": FRAGMENT}, "texts-49": {"skip": FRAGMENT},
    "texts-50": {"skip": FRAGMENT}, "texts-54": {"skip": FRAGMENT},
    "texts-47": {"context": {"claim": LEASE}, "built": ["claim"]},
    "texts-51": {"skip": no_owner("a blurb without 'this': the zero-call blurb validator")},
    "texts-52": {"skip": no_owner("a blurb without 'this': the zero-call blurb validator")},
    "texts-55": {"owner": "credence",
                 "context": {"band": "likely",
                             "claim": "The guild ledger shows the treasurer's own hand in the "
                                      "missing sums."},
                 "built": ["claim", "band (its own word)"]},
    "texts-60": {"skip": no_owner("a blurb with no reason: the zero-call blurb-echo screen")},
}

#: the stage-1 plans built for single entries: a hypothesis, its graph and
#: each slot's (entry, if_false); "@<id>" for an example's text
PLANS = {
    "holds_off_ledger": {
        "hypothesis": "The guild treasurer embezzled the guild's funds.",
        "graph": {"nodes": [{"id": "H", "hypothesis": True}, {"id": "x"}],
                  "edges": [{"source": "H", "target": "x", "lr": 0.5}]},
        "entries": {"x": ("@stage1-40", "no ledger burned in the weeks after the disputed audit")},
        "built": ["the hypothesis", "the entry's if_false"]},
}

#: two causes of one outcome whose link texts assume opposite things
#: (rubric B3 align_links): each example is one clause of its cause's text
CONSISTENCY = {
    "bells": {
        "outcome": "The parish church installed a new ring of bells that decade.",
        "causes": [
            ("review-54", "The diocese held the parish's bell grant at the sum fixed a century before.",
             "{x}, so the outcome's odds fall moderately",
             "a grant raised with the times could pay for a new ring, so the outcome's odds rise "
             "moderately"),
            ("review-55", "The parish engaged the county bell-founder to keep its bells in repair.",
             "{x}, so a whole new ring is moderately less likely",
             "cracked bells wait for a new ring, so the outcome's odds rise moderately")],
        "built": ["the outcome, both causes and the rest of both texts"]},
}

# ── reading the register ───────────────────────────────────────────────────


def load_rows(path=DATA):
    return json.loads(Path(path).read_text())


def eligible(row):
    """Whether the dry run must plan `row` (or list it as not buildable): a
    GOOD example that is a whole text (user, 2026-11-07: no example we show a
    model may trip a check; the BAD ones are left to the zero-call test)."""
    return row["label"] == "good" and row["text_kind"] != "phrase"


def is_fragment(text):
    return "…" in text or "..." in text


def factor_of(band, default="moderate"):
    """A band name (or a phrase holding one) -> its representative factor (>= 1)."""
    names = sorted((b[2] for b in C.FACTOR_BINS), key=len, reverse=True)
    low = str(band or "").lower()
    name = next((n for n in names if n in low), default)
    return next(b[4] for b in C.FACTOR_BINS if b[2] == name)


def credence_of(band):
    """A likelihood band (or a phrase opening with one) -> its representative
    credence, or None."""
    low = str(band or "").lower().strip()
    for lo, hi, name, _words, rep in sorted(C.CREDENCE_BINS, key=lambda b: -len(b[2])):
        if low.startswith(name):
            return rep
    return None


ADVERB = {"faint": "faintly", "weak": "weakly", "moderate": "moderately",
          "substantial": "substantially", "powerful": "powerfully",
          "dramatic": "dramatically", "overwhelming": "overwhelmingly"}


def band_name(factor):
    return C.factor_to_phrase(factor)[1] if factor != 1 else "none"


def effect_of(text):
    """A gate's change, as pf records it, from the context's words."""
    low = str(text or "").lower()
    for key, eff in (("weaken", "weakened"), ("strength", "strengthened"),
                     ("revers", "reversed")):
        if key in low:
            return eff
    return "removed"


def clean(text):
    """A context string as a claim: the register's "(implied …)" asides dropped."""
    return re.sub(r"\s*\(implied[^)]*\)", "", str(text or "")).strip()


# ── the cases ──────────────────────────────────────────────────────────────
@dataclass
class Scene:
    """A small case: claims by id, the hypothesis, links, gates, definitions."""
    claims: dict = field(default_factory=dict)
    hyp: str = None
    edges: list = field(default_factory=list)
    gates: list = field(default_factory=list)
    conjunctions: list = field(default_factory=list)
    evidence: dict = field(default_factory=dict)
    credence: dict = field(default_factory=dict)

    def graph(self):
        nodes = [{"id": n, "credence": self.credence.get(n, 0.5), "hypothesis": n == self.hyp}
                 for n in self.claims]
        g = {"nodes": nodes, "edges": [dict(e) for e in self.edges]}
        if self.gates:
            g["gates"] = [dict(x) for x in self.gates]
        if self.conjunctions:
            g["conjunctions"] = [dict(c) for c in self.conjunctions]
        if self.evidence:
            g["evidence"] = dict(self.evidence)
        return g

    def link(self, s, t, up, down, gate=None, effect="removed"):
        e = {"source": s, "target": t, "up": up, "down": down}
        if gate:
            e["gate_id"], e["gate"] = gate, {"effect": effect}
            self.gates.append({"node": gate, "source": s, "target": t,
                               "up": 1.0, "down": 1.0, "effect": effect})
        self.edges.append(e)

    def anchor(self, text):
        return {n for n, p in self.claims.items() if p == text}


def link_factors(ctx):
    """(up, down) of a link from the context's band and direction (default:
    moderate, promoting)."""
    f = factor_of(ctx.get("band"))
    down = factor_of("moderate")
    if "inhibit" in str(ctx.get("direction", "")).lower():
        return 1 / f, down
    return f, 1 / down


@dataclass
class Case:
    """One judged unit: a production check function on one built case.
    `pairs` {check: [example ids]}; `anchors` {example id: the case's node
    ids that are the example's}; `items` {check: judged items}; `run(client)`
    -> [(check, failure)]; `repeat` independent judgments of the whole."""
    key: str
    pairs: dict
    anchors: dict
    items: dict
    run: object
    nodes: set
    built: list = field(default_factory=list)
    repeat: int = 1
    expect_flag: dict = field(default_factory=dict)   # {check: items expected to flag}

    def cost(self, check):
        base, top = COST.get(check, (1, 3))
        n = self.items.get(check, 0) * self.repeat
        if check == "cluster":
            # one screen; each flagged cross pair up to two confirmations
            return n, n + 2 * self.items.get("cluster_pairs", 1) * self.repeat
        return base * n, top * n

    def point(self, check):
        lo, _hi = self.cost(check)
        return lo + FLAG_EXTRA * self.expect_flag.get(check, 0) * self.repeat


def _judged(checked, key):
    keys = {tuple(k) if isinstance(k, list) else k for k in checked}
    return key in keys


def _run_one(check, fn, key):
    """A production batch runner's result as (check, failure) rows; an item
    the runner did not judge is an error row."""
    def run(client):
        checked, fails = fn(client)
        out = [(check, f) for f in fails]
        if not _judged(checked, key):
            out.append((check, {"kind": "not_judged", "note": f"{check} did not judge {key!r}"}))
        return out
    return run


class Planner:
    """Builds every eligible example's cases, merging identical ones."""

    def __init__(self, rows, workers=8, only=None, checks=None):
        self.rows = rows
        self.by_id = {r["id"]: r for r in rows}
        self.workers = workers
        self.cases = {}
        self.skipped = {}            # example id -> reason
        self.planned = {}            # example id -> {check}
        self.only, self.checks = only, checks
        self.expected = {}           # example id -> owner check (bad), None (good), "any"
        for r in rows:
            if not eligible(r):
                continue
            if only and r["id"] not in only:
                continue
            self.plan_row(r)

    # ── helpers
    def text(self, ref):
        return self.by_id[ref[1:]]["text"] if isinstance(ref, str) and ref.startswith("@") else ref

    def add(self, check, sig, row_id, anchors, items, run, nodes, built=(), repeat=1,
            bundle=None):
        """Add (or merge into) the case `sig` judged by `check`; `bundle`
        names a case whose one run several checks share (the plan check)."""
        if self.checks and check not in self.checks:
            return
        key = bundle or f"{check}:{sig}"
        c = self.cases.get(key)
        if c is None:
            c = self.cases[key] = Case(key, {}, {}, dict(items), run, set(nodes), list(built),
                                       repeat)
        c.pairs.setdefault(check, [])
        if row_id not in c.pairs[check]:
            c.pairs[check].append(row_id)
        c.anchors.setdefault(row_id, set()).update(anchors)
        for b in built:
            if b not in c.built:
                c.built.append(b)
        self.planned.setdefault(row_id, set()).add(check)

    def skip(self, row, reason):
        self.skipped[row["id"]] = reason

    # ── one row
    def plan_row(self, r):
        ov = OVERRIDES.get(r["id"], {})
        label = r["label"]
        owner = ov.get("owner")
        if "skip" in ov:
            return self.skip(r, ov["skip"])
        if r["text_kind"] == "phrase":
            return self.skip(r, PHRASE)
        text = ov.get("text", r["text"])
        if is_fragment(text):
            return self.skip(r, FRAGMENT)
        if label == "bad" and not owner:
            return self.skip(r, no_owner(r.get("breaks") or "unstated"))
        self.expected[r["id"]] = owner if label == "bad" else (None if label == "good" else "any")
        ctx = {**(r.get("context") or {}), **ov.get("context", {})}
        ctx = {k: self.text(v) if isinstance(v, str) else v for k, v in ctx.items()}
        built = list(ov.get("built", []))
        kind = r["text_kind"]
        before = set(self.planned.get(r["id"], ()))
        handler = {"claim": self.claim, "part": self.part, "plan_entry": self.plan_entry,
                   "relation": self.relation, "gate_text": self.gate_text,
                   "observation": self.report, "effect": self.report,
                   "credence": self.credence}.get(kind)
        if handler is None:
            reason = {"finding": JUDGE_NOTE, "action": REVIEW_LINE}.get(kind, f"kind {kind!r}")
            return self.fail(r, reason)
        why = handler(r, text, ctx, ov, built)
        if why:
            return self.fail(r, why)
        got = set(self.planned.get(r["id"], ())) - before
        if not got and not self.checks:
            return self.fail(r, "no judged check applies to its case")
        if owner and owner not in self.planned.get(r["id"], ()) and not self.checks:
            raise ValueError(f"{r['id']}: its owner check {owner!r} is not planned for it")
        if owner and r["id"] in self.planned:
            for c in self.cases.values():
                if r["id"] in c.pairs.get(owner, ()):
                    c.expect_flag[owner] = 1

    def fail(self, r, reason):
        self.expected.pop(r["id"], None)
        self.skip(r, reason)

    # ── claims
    def claim(self, r, text, ctx, ov, built):
        if ov.get("pair"):
            return self.coparents(r, [self.text(t) for t in ov["pair"]], ctx, built)
        if ov.get("cluster"):
            return self.cluster(r, text, ov["cluster"], built)
        if self.is_gate(r, ctx):
            return self.gate_claim(r, text, ctx, built)
        if isinstance(ctx.get("parts"), list) and ctx.get("operator"):
            return self.definition(r, text, [self.text(p) for p in ctx["parts"]],
                                   ctx["operator"], built, whole_is_example=True)
        if ctx.get("fellow_coparent") and ctx.get("outcome"):
            return self.coparents(r, [text, ctx["fellow_coparent"]], ctx, built)
        sc = Scene()
        sc.claims["x"] = text
        up, down = link_factors(ctx)
        if ctx.get("outcome"):
            sc.claims["y"] = clean(ctx["outcome"])
            sc.hyp = "y"
            sc.link("x", "y", up, down)
        if ctx.get("cause"):
            sc.claims["c"] = clean(ctx["cause"])
            sc.link("c", "x", up, down)
        other = ctx.get("other_claim") or ctx.get("question_in_dispute")
        if other:
            sc.claims["o"] = clean(other)
            sc.hyp = sc.hyp or "o"
        for e in sc.edges:
            self.restatement(r, sc, (e["source"], e["target"]), built)
        for t in sorted({e["target"] for e in sc.edges}):
            self.premise(r, sc, t, built)
            self.cause_order(r, sc, t, built)
        self.isolation(r, sc, "x", built)

    def is_gate(self, r, ctx):
        role = str(ctx.get("role", ""))
        return bool(ctx.get("gated_cause") or ctx.get("gate_effect")
                    or "gate" in role.lower() or role.startswith("G,")
                    or r["prompt"].startswith(("GATE_ALONE", "GATE_FAMILY", "review_gate_alone")))

    def gate_claim(self, r, text, ctx, built):
        cause = clean(ctx.get("gated_cause") or ctx.get("X") or ctx.get("cause") or "")
        outcome = clean(ctx.get("gated_outcome") or ctx.get("Y") or ctx.get("outcome") or "")
        if not (cause and outcome):
            return "a gate claim with no gated link (cause and outcome) in context"
        eff = effect_of(ctx.get("gate_effect") or ctx.get("effect") or ctx.get("change")
                        or ctx.get("role"))
        sc = Scene({"g": text, "s": cause, "t": outcome}, hyp="t")
        sc.link("s", "t", factor_of("moderate"), 1 / factor_of("moderate"), gate="g", effect=eff)
        behind = clean(ctx.get("gate_cause") or ctx.get("caused_by") or "")
        if behind:                        # a claim behind the gate: its strand
            sc.claims["gc"] = behind
            sc.link("gc", "g", factor_of("moderate"), 1 / factor_of("moderate"))
        g = sc.graph()
        gl = dict(sc.claims)
        # in a run the claims behind a gate are read against its link (D-151).
        # (No registered gate example names a claim behind it today.)
        if Q.gate_strand_claims(g, "g"):
            self.add("gate_strand", self.sig(g, gl, "strand"), r["id"], {"g"}, {"gate_strand": 1},
                     _run_one("gate_strand", lambda cl: Q.run_gate_strand_check(
                         cl, g, gl, self.workers, only={("g", "s", "t")}, prime=False),
                         ("g", "s", "t")), gl, built)
        self.add("gate_alone", self.sig(g, gl), r["id"], {"g"}, {"gate_alone": 1},
                 _run_one("gate_alone", lambda cl: Q.run_gate_alone_check(
                     cl, g, gl, self.workers, only={("g", "s", "t")}, prime=False),
                     ("g", "s", "t")), gl, built)
        self.add("gate_family", self.sig(g, gl), r["id"], {"g"}, {"gate_family": 1},
                 _run_one("gate_family", lambda cl: Q.run_gate_family_check(
                     cl, g, gl, self.workers, only={("s", "t")}, prime=False), ("s", "t")),
                 gl, built)
        self.isolation(r, sc, "g", built)

    def coparents(self, r, pair, ctx, built):
        outcome = clean(ctx.get("outcome") or "")
        if not outcome:
            return "co-parents with no outcome in context"
        sc = Scene({"a": pair[0], "b": pair[1], "y": outcome}, hyp="y")
        up, down = link_factors(ctx)
        sc.link("a", "y", up, down)
        sc.link("b", "y", up, down)
        g, gl = sc.graph(), dict(sc.claims)
        mine = sc.anchor(r["text"]) or sc.anchor(self.text(OVERRIDES.get(r["id"], {})
                                                           .get("text", r["text"])))
        if not mine:                      # a row quoting both co-parents
            mine = {"a", "b"}
        self.add("coparent", self.sig(g, gl), r["id"], mine, {"coparent": 1},
                 _run_one("coparent", lambda cl: Q.run_coparent_check(
                     cl, g, gl, self.workers, only={"y"}, prime=False), "y"), gl, built)
        self.premise(r, sc, "y", built)
        self.cause_order(r, sc, "y", built)
        for n in sorted(mine):
            self.restatement(r, sc, (n, "y"), built)
            self.isolation(r, sc, n, built)

    def cluster(self, r, text, spec, built):
        sc = Scene({"x": text, "y1": spec["x_effect"], "o": spec["other"],
                    "y2": spec["other_effect"], "H": spec["hypothesis"]}, hyp="H")
        m = factor_of("moderate")
        for s, t in (("x", "y1"), ("y1", "H"), ("o", "y2"), ("y2", "H")):
            sc.link(s, t, m, 1 / m)
        g, gl = sc.graph(), dict(sc.claims)
        from nl_wrapper.stage1 import strands, structure
        topic = SimpleNamespace(
            branch_hints=[SimpleNamespace(branch_id=b["branch_id"])
                          for b in structure.top_level_branches(g)],
            gate_strands=[], subtopic_overlaps=[])
        pairs = strands.cluster_pairs(g, topic, gl, "H")
        if len(pairs) != 1:
            return f"the built strands make {len(pairs)} strand pairs, not one"
        key = tuple(pairs[0]["key"])
        geo = Q.pair_geometry(gl, g, "H")
        cross = sum(1 for a in pairs[0]["a"] for b in pairs[0]["b"] if not geo.exempt(a, b))
        self.add("cluster", self.sig(g, gl), r["id"], {"x"}, {"cluster": 1, "cluster_pairs": cross},
                 _run_one("cluster", lambda cl: Q.run_cluster_check(
                     cl, pairs, gl, self.workers, only={key}, prime=False, geometry=geo), key),
                 gl, built)
        self.restatement(r, sc, ("x", "y1"), built)
        self.isolation(r, sc, "x", built)

    def restatement(self, r, sc, pair, built):
        g, gl = sc.graph(), dict(sc.claims)
        anchors = {pair[0], pair[1]} & self.anchors_of(r, sc)
        self.add("restatement", self.sig(g, gl, pair), r["id"], anchors or set(pair),
                 {"restatement": 1},
                 _run_one("restatement", lambda cl: Q.run_restatement_check(
                     cl, g, gl, self.workers, only={pair}, prime=False), pair), gl, built)

    def anchors_of(self, r, sc):
        ov = OVERRIDES.get(r["id"], {})
        return sc.anchor(self.text(ov.get("text", r["text"]))) or sc.anchor(r["text"])

    def isolation(self, r, sc, node, built):
        g = sc.graph()
        ctxs = Q.isolation_contexts(g)
        built = list(built)
        if node not in ctxs:
            sc = Scene(dict(sc.claims), sc.hyp, list(sc.edges), list(sc.gates),
                       list(sc.conjunctions))
            sc.claims["u"] = FILLER_OTHER
            built.append("an unrelated claim to check against (the case gives the claim "
                         "no isolation target)")
            g = sc.graph()
            ctxs = Q.isolation_contexts(g)
        gl = dict(sc.claims)
        self.add("isolation", self.sig(g, gl, node), r["id"], {node}, {"isolation": 1},
                 _run_one("isolation", lambda cl: Q.run_isolation_check(
                     cl, g, gl, self.workers, only={node}, prime=False, contexts=ctxs), node),
                 gl, built)
        # in a run the same claim is also read against the question in
        # dispute, when it is neither a cause nor a consequence of it (D-168)
        if node in Q.hyp_tie_pairs(g, ctxs):
            self.add("hyp_tie", self.sig(g, gl, node), r["id"], {node}, {"hyp_tie": 1},
                     _run_one("hyp_tie", lambda cl: Q.run_hyp_tie_check(
                         cl, g, gl, self.workers, only={node}, prime=False), node), gl, built)

    def premise(self, r, sc, outcome, built):
        """The unstated-premise check on `outcome`'s links, when the example
        is one of the claims it reads (D-147)."""
        g, gl = sc.graph(), dict(sc.claims)
        causes = [c for c, _way in Q.premise_links(g).get(outcome, [])]
        mine = {outcome, *causes} & self.anchors_of(r, sc)
        if not causes or not mine:
            return
        self.add("premise", self.sig(g, gl, ("premise", outcome)), r["id"], mine, {"premise": 1},
                 _run_one("premise", lambda cl: Q.run_premise_check(
                     cl, g, gl, self.workers, only={outcome}, prime=False), outcome), gl, built)

    def cause_order(self, r, sc, outcome, built):
        """The cause-order check on `outcome`, when two of its causes differ
        in strength by the check's gap and the example is one of them. (No
        registered example gives two causes their strengths today.)"""
        g, gl = sc.graph(), dict(sc.claims)
        pairs = Q.cause_order_pairs(g).get(outcome) or []
        mine = {x for a, b, _s in pairs for x in (a, b)} & self.anchors_of(r, sc)
        if not mine:
            return
        self.add("cause_order", self.sig(g, gl, ("order", outcome)), r["id"], mine,
                 {"cause_order": 1},
                 _run_one("cause_order", lambda cl: Q.run_cause_order_check(
                     cl, g, gl, self.workers, only={outcome}, prime=False), outcome), gl, built)

    # ── definitions and parts
    def part(self, r, text, ctx, ov, built):
        whole = clean(ctx.get("whole") or "")
        if not whole:
            return "a part with no whole in context"
        op = str(ctx.get("operator") or ctx.get("rule") or "and").lower()
        op = op if op in ("and", "or") else "and"
        if ctx.get("part") or r["prompt"].startswith("constituent_system"):
            return self.part_text(r, text, ctx, whole, op, built)
        parts = [self.text(p) for p in ov.get("parts", [])] or [text]
        if text not in parts:
            parts.append(text)
        return self.definition(r, whole, parts, op, built, whole_is_example=False, part=text)

    def definition(self, r, whole, parts, op, built, whole_is_example, part=None):
        op = str(op).lower()
        ids = [f"p{i + 1}" for i in range(len(parts))]
        sc = Scene({"w": whole, **dict(zip(ids, parts, strict=True))}, hyp="w")
        sc.conjunctions.append({"target": "w", "sources": ids, "operator": op})
        g, gl = sc.graph(), dict(sc.claims)
        mine = {"w"} if whole_is_example else sc.anchor(part)
        # the judge reads a definition in its case (D-227). An example has
        # no case, so it gets a setting that says only what every real one
        # does: the claims are about one episode. With none, the judge reads
        # a part that omits the whole's year as true of another year (the
        # Merrow ferry, flagged 2 of 4 with no setting and 0 of 4 with one,
        # 2026-11-14).
        self.add("definition", self.sig(g, gl), r["id"], mine, {"definition": 1},
                 _run_one("definition", lambda cl: Q.run_definition_check(
                     cl, g, gl, self.workers, only={"w"}, prime=False,
                     setting=BUILT_SETTING), "w"), gl, [*built, "setting"])
        for p in (ids if whole_is_example else sorted(mine)):
            self.restatement_pair(r, sc, (p, "w"), mine, built)
        for n in sorted(mine):
            self.isolation(r, sc, n, built)

    def restatement_pair(self, r, sc, pair, mine, built):
        g, gl = sc.graph(), dict(sc.claims)
        self.add("restatement", self.sig(g, gl, pair), r["id"], set(pair) & mine,
                 {"restatement": 1},
                 _run_one("restatement", lambda cl: Q.run_restatement_check(
                     cl, g, gl, self.workers, only={pair}, prime=False), pair), gl, built)

    def part_text(self, r, text, ctx, whole, op, built):
        part = clean(ctx.get("part") or "")
        if not part:
            return "a part text with no part claim in context"
        sc = Scene({"w": whole, "p1": part}, hyp="w")
        sc.conjunctions.append({"target": "w", "sources": ["p1"], "operator": op})
        g, gl = sc.graph(), dict(sc.claims)
        texts = {("p1", "w"): text}
        self.add("constituent", self.sig(g, gl, texts), r["id"], {"p1"}, {"constituent": 1},
                 _run_one("constituent", lambda cl: Q.run_constituent_check(
                     cl, g, gl, texts, self.workers, only={"w"}, prime=False), "w"), gl, built)

    # ── link texts
    def relation(self, r, text, ctx, ov, built):
        if ov.get("consistency"):
            return self.consistency(r, CONSISTENCY[ov["consistency"]], built)
        cause, outcome = clean(ctx.get("cause") or ""), clean(ctx.get("outcome") or "")
        if not (cause and outcome):
            return "a link text with no cause and outcome in context"
        rel = ov.get("relation")
        if rel:
            if_true, if_false = self.text(rel["if_true"]), self.text(rel["if_false"])
            up, down = factor_of(rel["up"]), 1 / factor_of(rel["down"])
        else:
            where = f"{ctx.get('clause', '')} {ctx.get('direction', '')}".lower()
            band = factor_of(ctx.get("band"))
            m = factor_of("moderate")
            if "if_false" in where:
                if_true, if_false = "the outcome's odds rise moderately", text
                up, down = m, 1 / band
            else:
                if_true, if_false = text, "the outcome's odds fall moderately"
                up, down = band, 1 / m
            built = built + ["the other clause (moderate)"]
        sc = Scene({"s": cause, "t": outcome}, hyp="t")
        sc.link("s", "t", up, down)
        rels = {("s", "t"): assemble_factor_relation(if_true, if_false)}
        self.link_checks(r, sc, rels, ("s", "t"), {"s", "t"}, built)

    def link_checks(self, r, sc, rels, key, anchors, built):
        g, gl = sc.graph(), dict(sc.claims)
        self.add("edge", self.sig(g, gl, rels, key), r["id"], anchors, {"edge": 1},
                 _run_one("edge", lambda cl: Q.run_edge_check(
                     cl, g, gl, rels, self.workers, only={key}, prime=False), key), gl, built)
        marks = Q.claim_marks(g, gates=False)
        self.add("mechanism", self.sig(g, gl, rels, key), r["id"], anchors, {"mechanism": 1},
                 _run_one("mechanism", lambda cl: Q.run_mechanism_check(
                     cl, gl, rels, self.workers, only={key}, prime=False, setting=None,
                     marks=marks), key), gl, built)

    def consistency(self, r, spec, built):
        sc = Scene({"t": spec["outcome"]}, hyp="t")
        rels, mine = {}, None
        m = factor_of("moderate")
        for i, (rid, cause, if_true, if_false) in enumerate(spec["causes"]):
            n = "ab"[i]
            sc.claims[n] = cause
            sc.link(n, "t", 1 / m, m)
            rels[(n, "t")] = assemble_factor_relation(
                if_true.format(x=self.by_id[rid]["text"]), if_false)
            if rid == r["id"]:
                mine = n
        if mine is None:
            return "the consistency case does not hold this example"
        g, gl = sc.graph(), dict(sc.claims)
        built = built + spec["built"]
        self.add("link_consistency", self.sig(g, gl, rels), r["id"], {mine},
                 {"link_consistency": 1},
                 _run_one("link_consistency", lambda cl: Q.run_link_consistency_check(
                     cl, g, gl, rels, self.workers, only={"t"}, prime=False), "t"), gl, built)
        self.link_checks(r, sc, rels, (mine, "t"), {mine}, built)

    def gate_text(self, r, text, ctx, ov, built):
        eff = effect_of(ctx.get("effect"))
        sc = Scene({"g": WATCH["gate"], "s": WATCH["cause"], "t": WATCH["outcome"]}, hyp="t")
        m = factor_of("moderate")
        sc.link("s", "t", m, 1 / m, gate="g", effect=eff)
        if eff != "removed":
            return f"a {eff} gate's text: no built gate world for it"
        other = "the outcome's odds stay where they are as well"
        if_true, if_false = ((other, text) if "if_false" in str(ctx.get("clause", ""))
                             else (text, other))
        gts = {("g", "s", "t"): {"text": assemble_gate_relation(
            describe.quote(WATCH["cause"]), if_true, if_false, describe.quote(WATCH["gate"]))}}
        g, gl = sc.graph(), dict(sc.claims)
        built = built or ["the gate, its cause and outcome", "the other clause"]
        key = ("g", "s", "t")
        self.add("gate_text", self.sig(g, gl, gts), r["id"], set(key), {"gate_text": 1},
                 _run_one("gate_text", lambda cl: Q.run_gate_text_check(
                     cl, g, gl, gts, self.workers, only={key}, prime=False), key), gl, built)

    # ── reports and credences
    def report(self, r, text, ctx, ov, built):
        claim = clean(ctx.get("claim") or "")
        if not claim:
            return "a report with no claim in context"
        band = ctx.get("band")
        down = "down" in str(ctx.get("direction", "")).lower()
        f = factor_of(band)
        factor = 1 / f if down else f
        word = ADVERB[band_name(f)]
        if r["text_kind"] == "observation":
            obs, effect = text, f"the claim's odds {'fall' if down else 'rise'} {word}"
            built = built + [f"the effect ({band_name(f)}, {'down' if down else 'up'})"]
        else:
            obs, effect = self.text(ov.get("observation", "")), text
            if not obs:
                return "an effect with no observation in context"
        source = ov.get("source") or "the record on file"
        if not ov.get("source"):
            built = built + ["the source"]
        sc = Scene({"c": claim})
        sc.evidence["c"] = {"p_if": factor / (factor + 1), "p_if_not": 1 / (factor + 1),
                            "factor": factor, "observed": True}
        g, gl = sc.graph(), dict(sc.claims)
        ets = {"c": {"source": source, "observation": obs, "effect": effect,
                     "text": assemble_evidence(obs, effect)}}
        self.add("evidence", self.sig(g, gl, ets), r["id"], {"c"}, {"evidence": 1},
                 _run_one("evidence", lambda cl: Q.run_evidence_check(
                     cl, g, gl, ets, self.workers, only={"c"}, prime=False), "c"), gl, built)
        if r["text_kind"] == "observation":
            self.add("observation", self.sig(g, gl, ets), r["id"], {"c"}, {"observation": 1},
                     _run_one("observation", lambda cl: Q.run_observation_check(
                         cl, g, gl, ets, self.workers, only={"c"}, prime=False), "c"),
                     gl, built)

    def credence(self, r, text, ctx, ov, built):
        claim = clean(ctx.get("claim") or "")
        if not claim or claim.startswith("("):
            return "a starting-credence text with no claim in context"
        p = credence_of(ctx.get("band"))
        if p is None:
            return "a starting-credence text with no likelihood band in context"
        sc = Scene({"c": claim}, credence={"c": p})
        g, gl = sc.graph(), dict(sc.claims)
        blurbs = {"c": text}
        self.add("credence", self.sig(g, gl, blurbs), r["id"], {"c"}, {"credence": 1},
                 _run_one("credence", lambda cl: Q.run_credence_check(
                     cl, g, gl, blurbs, self.workers, only={"c"}, prime=False), "c"),
                 gl, built)

    # ── plan entries
    def plan_entry(self, r, text, ctx, ov, built):
        if ov.get("plan"):
            return self.mini_plan(r, PLANS[ov["plan"]])
        slot = ctx.get("slot")
        if not slot or not r["prompt"].startswith("BRANCH_SYSTEM"):
            return LONE_ENTRY
        return self.worked_plan(r, text, slot, ctx.get("field"))

    def worked_plan(self, r, text, slot, fld):
        from check_plan_example import example_plan

        from nl_wrapper.stage1 import slots
        graph, sk, hyp, plan = example_plan()
        ent = slots.entries_of(plan)
        falses = {s.node_id: s.if_false for h in plan.branch_hints + plan.gate_strands
                  for s in h.slots}
        want = falses.get(slot) if fld == "if_false" else ent.get(slot)
        if want is None or " ".join(want.split()) != " ".join(text.split()):
            return (f"slot {slot}'s {fld or 'entry'} in BRANCH_SYSTEM's worked example is not "
                    f"this text (the prompt and the register disagree)")
        self.plan_checks(r, "worked", graph, sk, hyp, plan, {slot}, [])
        if r.get("judged_run") and slot in Q.gated_outcomes(graph):
            n = int(re.search(r"x\s*(\d+)", r["judged_run"]).group(1))
            self.gate_alone_runs(r, graph, sk, hyp, plan, slot, n - 1)

    def mini_plan(self, r, spec):
        from nl_wrapper.stage1 import slots
        graph = spec["graph"]
        sk = slots.sketch(graph)
        entries = {n: (self.text(e), self.text(f)) for n, (e, f) in spec["entries"].items()}
        plan = make_plan(sk, entries)
        mine = {n for n, (e, _f) in entries.items() if e == r["text"]}
        self.plan_checks(r, f"mini:{json.dumps(spec, sort_keys=True)}", graph, sk,
                         spec["hypothesis"], plan, mine, spec["built"])

    def plan_checks(self, r, sig, graph, sk, hyp, plan, mine, built):
        from nl_wrapper.stage1 import slots
        from nl_wrapper.stage1.check import audit_plan
        ent = slots.check_texts(plan, hyp, sk["hyp"])
        ctxs = Q.isolation_contexts(graph)
        jobs = [a for a, (_h, _u, t) in ctxs.items() if a in ent and any(x in ent for x in t)]
        gated = [(g, s, t) for g, links in Q.gated_outcomes(graph).items() for s, t in links]
        nodes = set(ent)

        def run_check(client):
            fails, judged = Q.run_plan_isolation(client, graph, ent, self.workers)
            out = []
            for a, rows in fails.items():
                for f in rows:
                    f = {**f, "node": f.get("node", a)}
                    out.append(("plan_gate_alone" if f.get("check") == "gate_alone"
                                else "plan_isolation", f))
            for a in jobs:
                if a not in judged:
                    out.append(("plan_isolation", {"kind": "not_judged", "node": a,
                                                   "note": f"slot {a} was not judged"}))
            out += audit_rows("entry_audit", audit_plan(client, sk, hyp, plan, "entries"), sk)
            return out
        items = {"plan_isolation": len(jobs), "plan_gate_alone": len(gated), "entry_audit": 1}
        key = "plan:" + sig
        if mine & set(jobs):
            self.add("plan_isolation", key, r["id"], mine, items, run_check, nodes, built,
                     bundle=key)
        if mine & {g for g, _s, _t in gated}:
            self.add("plan_gate_alone", key, r["id"], mine, items, run_check, nodes, built,
                     bundle=key)
        self.add("entry_audit", key, r["id"], mine, items, run_check, nodes, built, bundle=key)
        if any(len(s["slots"]) > 1 for s in sk["strands"] + sk["gates"]):
            self.add("shape_audit", "shape:" + sig, r["id"], mine, {"shape_audit": 1},
                     lambda cl: audit_rows("shape_audit",
                                           audit_plan(cl, sk, hyp, plan, "shape"), sk),
                     nodes, built)

    def gate_alone_runs(self, r, graph, sk, hyp, plan, g, n):
        """`n` more plan_gate_alone judgments of gate `g` (the register's
        `judged_run`), beside the one inside the plan check."""
        from nl_wrapper import gating
        from nl_wrapper.stage1 import slots
        ent = slots.check_texts(plan, hyp, sk["hyp"])
        links = Q.gated_outcomes(graph)[g]

        def run(client):
            out = []
            for s, t in links:
                eff = gating.effect_of(graph, g, s, t)
                for f in Q.run_guarded({"check": "gate_alone", "node": g},
                                       lambda s=s, t=t, eff=eff: Q.check_gate_alone(
                                           client, g, s, t, ent, eff)) or []:
                    out.append(("plan_gate_alone", f))
            return out
        self.add("plan_gate_alone", f"again:{g}", r["id"], {g}, {"plan_gate_alone": len(links)},
                 run, set(ent), ["judged again on its own (the register's judged_run)"],
                 repeat=n)

    @staticmethod
    def sig(*parts):
        def norm(x):
            if isinstance(x, dict):
                return {json.dumps(k) if isinstance(k, tuple) else k: norm(v) for k, v in x.items()}
            if isinstance(x, (list, tuple, set)):
                return [norm(v) for v in x]
            return x
        return json.dumps(norm(parts), sort_keys=True, default=str)


def make_plan(sk, entries):
    """A BranchPlan over the sketch `sk`: one entry per slot, {slot: (entry, if_false)}."""
    from nl_wrapper.schemas import BranchHint, BranchPlan, GateHint, SlotEntry
    from nl_wrapper.stage1.plan import plan_error

    def slot_entries(ids):
        return [SlotEntry(node_id=n, entry=entries[n][0], if_false=entries[n][1]) for n in ids]
    plan = BranchPlan(
        branch_hints=[BranchHint(branch_id=s["label"], slots=slot_entries(s["slots"]))
                      for s in sk["strands"]],
        gate_strands=[GateHint(edge=g["edge"], slots=slot_entries(g["slots"]))
                      for g in sk["gates"]])
    err = plan_error(plan, sk)
    if err:
        raise ValueError(err)
    return plan


def audit_rows(check, result, sk):
    """An audit's confirmed findings as failure rows (`audit_plan`'s lists),
    and its unconfirmed count as one advisory row naming no slot."""
    _arg, one_obj, xrefs, unconf, links = result
    label = {s["label"]: s["slots"] for s in sk["strands"] + sk["gates"]}
    out = []
    for kind, xs in (("one_object", one_obj), ("cross_ref", xrefs), ("broken_link", links)):
        for x in xs:
            row = {"check": check, "kind": getattr(x, "kind", "") or kind, "confirmed": True,
                   "where": x.where, "note": getattr(x, "note", "")}
            if kind == "one_object":
                row["nodes"] = label.get(x.where, [])
            else:
                row["other"] = x.other
            out.append((check, row))
    if unconf:
        out.append((check, {"check": check, "advisory": True,
                            "note": f"{unconf} finding(s) not confirmed (no slot named)"}))
    return out


# ── the plan's cost ────────────────────────────────────────────────────────
def summary(planner):
    """{check: {"pairs", "cases", "lo", "hi", "point"}} and the totals."""
    out = {c: {"pairs": 0, "cases": 0, "lo": 0, "hi": 0, "point": 0.0} for c in CHECKS}
    for case in planner.cases.values():
        for check, rows in case.pairs.items():
            s = out[check]
            lo, hi = case.cost(check)
            s["pairs"] += len(rows)
            s["cases"] += 1
            s["lo"] += lo
            s["hi"] += hi
            s["point"] += case.point(check)
    out = {c: s for c, s in out.items() if s["pairs"]}
    total = {k: sum(s[k] for s in out.values()) for k in ("pairs", "cases", "lo", "hi", "point")}
    return out, total


def print_plan(planner, say=print):
    per, total = summary(planner)
    say("Judged checks planned for the prompt examples (one case = one judged item, "
        "identical cases merged):")
    say(f"  {'check':<17} {'pairs':>5} {'cases':>5}   calls (pass .. worst)   point")
    for c, s in per.items():
        say(f"  {c:<17} {s['pairs']:>5} {s['cases']:>5}   {s['lo']:>5} .. {s['hi']:<5}"
            f"           {s['point']:>6.1f}")
    say(f"  {'TOTAL':<17} {total['pairs']:>5} {total['cases']:>5}   {total['lo']:>5} .. "
        f"{total['hi']:<5}           {total['point']:>6.1f}")
    none = [c for c in CHECKS if c not in per and (not planner.checks or c in planner.checks)]
    if none:
        say(f"  no registered example's case meets: {', '.join(none)}")
    say(f"\n{len(planner.planned)} example(s) planned; {len(planner.skipped)} not buildable:")
    by_reason = {}
    for rid, why in planner.skipped.items():
        by_reason.setdefault(why, []).append(rid)
    for why, ids in sorted(by_reason.items(), key=lambda kv: -len(kv[1])):
        say(f"  - {why}: {', '.join(ids)}")
    return per, total


# ── the run ────────────────────────────────────────────────────────────────
_CASE = contextvars.ContextVar("judge_examples_case", default=None)


class CountingClient:
    """The run's client, counting each case's calls (`_CASE`); every call
    and attribute goes to the wrapped client unchanged (no memo)."""

    def __init__(self, inner):
        self._inner, self._lock, self.calls = inner, threading.Lock(), {}

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def structured(self, *, kind, schema, system, user):
        key = _CASE.get()
        with self._lock:
            self.calls[key] = self.calls.get(key, 0) + 1
        return self._inner.structured(kind=kind, schema=schema, system=system, user=user)


def make_client(backend, model, effort, concurrency, log_path, harness=HARNESS):
    """The client a run would build for `backend` (`runner.BACKENDS`), with
    the run's process-wide call budget, and no JudgmentMemo."""
    from nl_wrapper import runner, settings
    if backend == "claude-code" and "claude-code" not in runner.BACKENDS:
        if str(harness) not in sys.path:
            sys.path.insert(0, str(harness))
        from claude_code_harness import nl_backend
        nl_backend.register(default=False)
    if backend not in runner.BACKENDS:
        raise SystemExit(f"backend {backend!r} is not registered")
    cfg = settings.default_config()
    cfg.run.backend, cfg.run.model, cfg.run.effort = backend, model, effort
    cfg.run.concurrency = concurrency
    cfg.run.out = str(Path(log_path).parent)
    runner.apply_advanced(cfg)
    # the mock's oracle reads no graph for a judge's answer: a bare one
    doc = {"nodes": [{"id": "H", "hypothesis": True}], "edges": []}
    return runner.BACKENDS[backend](cfg, str(log_path), doc)


def standing(f):
    if f.get("kind") in ("gate_error", "internal_error", "not_judged", "case_error"):
        return "error"
    if f.get("confirmed"):
        return "flag"
    if f.get("advisory"):
        return "advisory"
    return "flag"


ID_KEYS = {"node", "other", "source", "target", "whole", "part", "offending", "nodes", "gate",
           "key", "edge", "pair", "parts", "weaker", "stronger", "beyond_claim",
           "beyond_claims", "other_claim", "where", "source_of"}


def involved(f, ids):
    """The case's node ids a failure row names (its id-bearing fields)."""
    out = set()

    def walk(v, keyed):
        if isinstance(v, dict):
            for k, x in v.items():
                walk(x, k in ID_KEYS)
        elif isinstance(v, (list, tuple)):
            for x in v:
                walk(x, keyed)
        elif keyed and isinstance(v, str) and v in ids:
            out.add(v)
    walk(f, False)
    return out


def run_cases(planner, client, concurrency, say=print):
    """Judge every case; returns {case key: {"rows", "calls", "error", "s"}}."""
    results = {}
    lock = threading.Lock()
    done = [0]

    def one(case):
        _CASE.set(case.key)
        getattr(client, "set_context", lambda _l: None)(f"examples:{case.key[:60]}")
        t0 = time.monotonic()
        rows = []
        try:
            for _ in range(case.repeat):
                rows += case.run(client)
            err = None
        except Exception as e:  # noqa: BLE001 — a failed case is reported, not fatal
            # a programming error raises here in a strict (mock) run
            errors.internal(e, f"case {case.key[:60]}")
            err = f"{type(e).__name__}: {str(e)[:300]}"
            rows.append((next(iter(case.pairs)), {"kind": "case_error", "note": err}))
        with lock:
            done[0] += 1
            results[case.key] = {"rows": rows, "error": err, "s": round(time.monotonic() - t0, 1)}
            if done[0] % 25 == 0 or done[0] == len(planner.cases):
                say(f"  {done[0]}/{len(planner.cases)} case(s) judged")
    with util.ThreadPool(max_workers=max(1, concurrency)) as ex:
        list(ex.map(one, list(planner.cases.values())))
    for key, res in results.items():
        res["calls"] = client.calls.get(key, 0)
    return results


def verdicts(planner, results):
    """Every (example, check) pair: expected, got, notes, calls."""
    by_pair = {}
    for case in planner.cases.values():
        res = results.get(case.key) or {"rows": [], "calls": 0}
        for check, rows in case.pairs.items():
            for rid in rows:
                anchors = case.anchors.get(rid, set())
                p = by_pair.setdefault((rid, check), {"got": set(), "notes": [], "cases": [],
                                                      "calls": 0, "built": []})
                p["cases"].append(case.key)
                p["calls"] += res.get("calls", 0)
                for b in case.built:
                    if b not in p["built"]:
                        p["built"].append(b)
                for c, f in res["rows"]:
                    if c != check:
                        continue
                    # a row naming the case's claims counts for the examples
                    # it names; one naming none (an error, an audit's
                    # unconfirmed count) for every example of the case
                    ids = involved(f, case.nodes)
                    if ids and not ids & anchors:
                        continue
                    st = standing(f)
                    p["got"].add(st)
                    p["notes"].append(f"[{st}] {f.get('kind', '')}: "
                                      f"{str(f.get('note', ''))[:400]}".strip())
    out = []
    for (rid, check), p in sorted(by_pair.items()):
        row = planner.by_id[rid]
        exp = planner.expected.get(rid)
        expected = ("any" if exp == "any" else "flag" if exp == check else "pass")
        got = ("error" if "error" in p["got"] else "flag" if "flag" in p["got"]
               else "advisory" if "advisory" in p["got"] else "pass")
        if expected == "any" or got == "error":
            verdict = "error" if got == "error" else "illustration"
        elif row["label"] == "good":
            verdict = ("GOOD flagged" if got == "flag" else
                       "GOOD advisory" if got == "advisory" else "ok")
        elif expected == "flag":
            verdict = "ok" if got == "flag" else "BAD passed its own check"
        else:
            verdict = "BAD also flagged elsewhere" if got == "flag" else "ok"
        out.append({"id": rid, "check": check, "label": row["label"], "kind": row["text_kind"],
                    "prompt": row["prompt"], "text": row["text"], "owner": exp if exp != "any"
                    else None, "expected": expected, "got": got, "verdict": verdict,
                    "notes": p["notes"], "calls": p["calls"], "built": p["built"],
                    "cases": p["cases"]})
    return out


MISMATCHES = ("GOOD flagged", "GOOD advisory", "error")


def write_md(path, pairs, planner, meta):
    lines = ["# Prompt examples through the judged checks (G9.B.3)", "",
             f"Backend {meta['backend']}, model {meta['model']}, effort {meta['effort']}; "
             f"{meta['cases']} case(s), {meta['calls']} call(s), {meta['wall_s']} s. "
             f"Generated by `tools/judge_prompt_examples.py`.", ""]
    for group in MISMATCHES:
        rows = [p for p in pairs if p["verdict"] == group]
        lines += [f"## {group} ({len(rows)})", ""]
        for p in rows:
            lines.append(f"- **{p['id']}** · {p['check']} · {p['prompt']} — expected "
                         f"{p['expected']}, got {p['got']}" + (f" (owner: {p['owner']})"
                                                               if p["owner"] else ""))
            lines.append(f"  - text: “{p['text']}”")
            for n in p["notes"][:4]:
                lines.append(f"  - {n}")
            if p["built"]:
                lines.append(f"  - built: {'; '.join(p['built'])}")
        lines.append("")
    lines += ["## Per check", "", "| check | pairs | ok | GOOD flagged | GOOD advisory | "
              "error | calls |", "|---|---|---|---|---|---|---|"]
    for c in CHECKS:
        rows = [p for p in pairs if p["check"] == c]
        if not rows:
            continue

        def n(v, rows=rows):
            return sum(1 for p in rows if p["verdict"] == v)
        calls = sum(r["calls"] for r in meta["case_calls"].get(c, []))
        lines.append(f"| {c} | {len(rows)} | {n('ok')} | {n('GOOD flagged')} | "
                     f"{n('GOOD advisory')} | {n('error')} | {calls} |")
    lines += ["", f"## Not buildable ({len(planner.skipped)})", ""]
    by_reason = {}
    for rid, why in planner.skipped.items():
        by_reason.setdefault(why, []).append(rid)
    for why, ids in sorted(by_reason.items(), key=lambda kv: -len(kv[1])):
        lines.append(f"- {why}: {', '.join(ids)}")
    Path(path).write_text("\n".join(lines) + "\n")


def execute(args, planner, say=print):
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    log = out.with_name(out.name + ".llm_log.csv")
    from nl_wrapper import runner
    t0 = time.monotonic()
    inner = make_client(args.backend, args.model, args.effort, args.concurrency, log,
                        Path(args.harness))
    client = CountingClient(inner)
    with errors.collecting(strict=args.backend not in runner.MODEL_BACKENDS) as internal:
        results = run_cases(planner, client, args.concurrency, say)
    pairs = verdicts(planner, results)
    case_calls = {}
    for case in planner.cases.values():
        for check in case.pairs:
            case_calls.setdefault(check, []).append(
                {"case": case.key, "calls": results.get(case.key, {}).get("calls", 0)})
    meta = {"backend": args.backend, "model": args.model, "effort": args.effort,
            "cases": len(planner.cases), "calls": sum(client.calls.values()),
            "wall_s": round(time.monotonic() - t0, 1), "internal_errors": internal,
            "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "log": str(log),
            "case_calls": case_calls}
    json_path, md_path = out.with_name(out.name + ".json"), out.with_name(out.name + ".md")
    json_path.write_text(json.dumps(
        {"meta": meta, "pairs": pairs, "not_buildable": planner.skipped,
         "cases": [{"key": c.key, "checks": c.pairs, "built": c.built,
                    "calls": results.get(c.key, {}).get("calls", 0),
                    "error": results.get(c.key, {}).get("error"),
                    "rows": [{"check": ch, **f} for ch, f in
                             results.get(c.key, {}).get("rows", [])]}
                   for c in planner.cases.values()]},
        indent=1, default=str))
    write_md(md_path, pairs, planner, meta)
    bad = [p for p in pairs if p["verdict"] in MISMATCHES]
    say(f"\n{len(pairs)} pair(s) judged in {meta['calls']} call(s); {len(bad)} mismatch(es) or "
        f"error(s). Wrote {json_path} and {md_path}")
    return pairs, meta


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", default=True,
                      help="print the plan and its cost; no client (the default)")
    mode.add_argument("--run", action="store_true", help="judge every planned case")
    ap.add_argument("--backend", choices=["claude-code", "api", "mock"], default="mock")
    ap.add_argument("--model", default=DEFAULT_MODEL, help=f"default {DEFAULT_MODEL}")
    ap.add_argument("--effort", choices=["low", "medium", "high"], default="medium")
    ap.add_argument("--concurrency", type=int, default=20, help="calls in flight (the budget)")
    ap.add_argument("--out", default=str(DEFAULT_OUT),
                    help="path stem: <out>.json, <out>.md and <out>.llm_log.csv")
    ap.add_argument("--data", default=str(DATA), help="the example register")
    ap.add_argument("--only", default="", help="comma-separated example ids")
    ap.add_argument("--check", default="", help="comma-separated check names")
    ap.add_argument("--harness", default=str(HARNESS), help="the claude-code-harness checkout")
    ap.add_argument("--yes", action="store_true", help="a model run: do not ask before it")
    return ap.parse_args(argv)


def build(args):
    only = {x.strip() for x in args.only.split(",") if x.strip()} or None
    checks = {x.strip() for x in args.check.split(",") if x.strip()} or None
    unknown = (checks or set()) - set(CHECKS)
    if unknown:
        raise SystemExit(f"unknown check(s): {', '.join(sorted(unknown))}")
    return Planner(load_rows(args.data), workers=args.concurrency,
                   only=only, checks=checks)


def main(argv=None, say=print):
    args = parse_args(argv)
    planner = build(args)
    _per, total = print_plan(planner, say)
    if not args.run:
        return 0
    if args.backend != "mock" and not args.yes:
        ans = input(f"\nRun about {total['point']:.0f} call(s) ({total['lo']}..{total['hi']}) "
                    f"on {args.backend} / {args.model}? [y/N] ")
        if ans.strip().lower() not in ("y", "yes"):
            say("not run")
            return 1
    execute(args, planner, say)
    return 0


if __name__ == "__main__":
    sys.exit(main())
