"""The state the review works on (`ReviewState`), its history across rounds
(`History`), one planned edit (`Planned`), and the graph lookups they share."""
from dataclasses import dataclass, field

from .catalogue import severity_rank


@dataclass
class History:
    """What one round leaves the next (D-55). Per-round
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
    #: ("w", x, y) -> the link's band before the review touched it (recorded
    #: the first time a number edit on it is checked; `K_SHIFT_TOTAL`)
    bands0: dict = field(default_factory=dict)
    #: (type, items, to_band) -> [(round, why)]: edits refused by the
    #: permission check or failed
    dead_ends: dict = field(default_factory=dict)
    #: edit signature -> {"round", "note"}: what a failed edit's last attempt
    #: wrote and what was wrong with it, for the writer of the same edit in
    #: a later round (D-194)
    failed_writes: dict = field(default_factory=dict)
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
    #: {claims: {"round", "fp"}}: findings the confirmation rejected, kept
    #: rejected while nothing they read changes (`review.rejected`, D-130)
    rejected: dict = field(default_factory=dict)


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
    #: report -> the NEW report a `regen_observation` wrote that passed its
    #: check but read off its number: kept for the `shift_report` that takes
    #: the finding over, which moves the number under it (D-195)
    kept_reports: dict = field(default_factory=dict)
    #: the hypothesis's full-reveal credence as the review found it, and
    #: after the committed units (None until a model edit is measured)
    h_start: float = None
    h_now: float = None
    #: the pipeline's final QC section (the sweep carries its verdicts on
    #: what it does not re-judge)
    pre_final: dict = field(default_factory=dict)
    #: what earlier rounds left (a fresh one for a single round)
    history: History = field(default_factory=History)
    #: tests only: replaces the one-item re-check (`run_recheck`)
    recheck: object = None
    #: the edit gate (D-184): the round's starting case as its judges read
    #: it and its texts ({label: text}); each kept unit's verdicts
    #: ([{"finding", "conf", "purview"}]); what a unit's second attempt is
    #: told of its first (`stage.note_for` adds it to every note)
    case0: str = ""
    texts0: dict = None
    gate_checks: list = field(default_factory=list)
    #: per cold review of the round: {"kind", "readings": [findings per
    #: reading], "repeats", "union", "joined"} (D-196)
    cold_readings: list = field(default_factory=list)
    retry_note: str = ""
    #: each claim's q, read from the round's document (`review_decoration`)
    q: dict = field(default_factory=dict)
    #: ledger entries the reviewer gave no stance (`complete_stances`)
    stances_missing: list = field(default_factory=list)
    #: the outcomes a unit's structure edits touch (`execute_unit`)
    _struct_outcomes: set = field(default_factory=set)

    @property
    def client(self):
        return self.d.client

    def say(self, line):
        self.d.lines.append(line)
        self.log(f"    {line}")


def hyp_of(d):
    return d.hyp_id


def gate_key(d, g, y):
    """The (gate, source, target) key of gate `g` on a link into `y`. A
    gate sits on one link, so its cause names that link as well: where no
    link under `g` ends at `y` and exactly one starts there, that one is
    meant (a reviewer naming the gate and the link's cause)."""
    for key in d.gate_keys:
        if key[0] == g and key[2] == y:
            return key
    out_of = [key for key in d.gate_keys if key[0] == g and key[1] == y]
    return out_of[0] if len(out_of) == 1 else None


def whole_of(d, part):
    for w, ps in d.parts_of.items():
        if part in ps:
            return w
    return None


def links_at(d, x):
    """Every causal link with `x` at one end (skeleton keys)."""
    return [k for k in d.emap if x in k]


def gate_cluster(d, g):
    """The claims of gate `g`'s cluster (its tag and tags nested under it)."""
    tag = next((n.get("cluster") for n in d.graph["nodes"] if n["id"] == g), None)
    if tag is None:
        return {g}
    return {n["id"] for n in d.graph["nodes"]
            if n.get("cluster") == tag or str(n.get("cluster", "")).startswith(f"{tag}.")}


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
    #: one of the finding's further rewrites (`ReviewFinding.also`, D-211):
    #: it stays in one unit with the finding's chosen edit
    also: bool = False
    #: the finding's other legal candidates, tried in order when a model
    #: edit's unit fails (an add_edge chosen over a claim rewrite; a text
    #: rewrite when a number edit moves the hypothesis too far)
    alts: list = field(default_factory=list)
    #: its unit failed on the review's impact limit (`OverImpact`)
    over_impact: bool = False
    #: its unit was deferred: a text it rewrites was rewritten earlier this
    #: round (`RewrittenThisRound`); never a settled edit (D-171)
    deferred: bool = False
    #: the reason its merged unit failed, when it then ran on its own
    split_from: str = ""
    #: a refusal's amendment, and whether the edit was asked again with it
    #: (or took a warning's suggested change as its rationale)
    amendment: str = ""
    amended: bool = False
    #: what the permission check expects to go wrong with a granted edit
    #: (`permission.warnings`, D-187): the lines its writer reads, and the
    #: problem it fears the edit creates, judged at the edit gate
    warnings: list = field(default_factory=list)
    feared: str = ""
    #: the number moves a model edit makes ({quantity: (round, type, sign,
    #: swapped pair)}), read before it is staged
    moved: dict = field(default_factory=dict)
    #: the permission check's verdicts on this edit (`permission`)
    permission: list = None
    #: why its unit failed, step by step (`execute_unit`)
    failure_log: list = None

    @property
    def severity(self):
        return severity_rank(self.finding.severity)


class UnitFailed(Exception):
    """A unit's edits cannot be kept. `feedback`: what was wrong with the
    text it wrote, in the writer's words, when one more attempt told so
    might pass (a judged check on the new text, or the edit gate: D-184);
    None for a failure no rewrite answers (a limit, a lost call, a number).
    `again` False: this round makes no second attempt (a new report kept
    for its number to move, D-195)."""

    def __init__(self, message, feedback=None, again=True):
        super().__init__(message)
        self.feedback = feedback
        self.again = again


class RewrittenThisRound(UnitFailed):
    """A unit's text was already rewritten by an earlier unit of this round
    (`stage.write_once`): the edit was deferred, never tried and failed."""


class OverImpact(UnitFailed):
    """A unit's model edits would move the hypothesis's full-reveal credence past
    the review's total limit: the one failure a text fitted to the old number
    answers (`plan.alternative_units`)."""
