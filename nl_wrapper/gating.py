"""Effect-aware wording for GATE nodes (probability-flow 1.x).

A gate replaces the gated edge's weight by its own while it holds, and so
may switch the link OFF, WEAKEN it, STRENGTHEN it or REVERSE it
(`causal_graph.GateInfo.classify`, carried on the skeleton as
`edge["gate"]["effect"]` and in `graph["gates"]`). Every prompt site that
names what a gate does goes through this module, keyed by the effect; a
gate with no recorded effect reads as a hard off-switch ("removed").

Rulings behind the wording (2026-10-06): an unrevealed gate source folds
in at q = 0 (probability-flow's `reveal.implicit_prior`: the link runs
ungated until the gate is revealed true); a gate's sub-graph is DISJOINT
from the main graph — it touches it only through the gated edge's target CPT; and the
gate is not independent of the gated edge's source GIVEN THE TARGET (the
two interact in that CPT), while marginally — the target left unsettled —
they are, which is what the gate-family gate tests."""
EFFECTS = ("removed", "weakened", "strengthened", "reversed")

# what the gate does to the link, as a verb phrase (3rd person singular)
_VERB = {"removed": "switches off", "weakened": "weakens",
         "strengthened": "strengthens", "reversed": "reverses"}

# what the gate does to the link, as the change the gate writer and the
# gate-effect judge name it (qc.factors.CHANGE_OF)
_CHANGE = {"removed": "switched off", "weakened": "weakened",
           "strengthened": "strengthened", "reversed": "reversed"}

# the mechanism to invent, per effect
_PHRASING = {
    "removed": (
        "phrase this node as a condition that, while it holds, SWITCHES "
        "THAT edge's causal link OFF — the cause then has no bearing on "
        "the outcome either way (think 'the channel the cause acts "
        "through was sealed off', 'a standby arrangement made the cause "
        "irrelevant', 'the arrangement the cause works through was never "
        "in force')"),
    "weakened": (
        "phrase this node as a condition that, while it holds, DAMPS "
        "THAT edge's causal link — the cause still acts "
        "on the outcome in the same direction, but with markedly less "
        "force (think 'the channel was partly blocked', 'a buffer "
        "absorbed most of the effect', 'the arrangement applied only "
        "part of the time')"),
    "strengthened": (
        "phrase this node as a condition that, while it holds, "
        "AMPLIFIES THAT edge's causal link — the cause acts on the "
        "outcome in the same direction, but with markedly more force "
        "(think 'the check that normally limits the cause was absent', "
        "'the channel stood wide open', 'the mechanism ran "
        "unchecked')"),
    "reversed": (
        "phrase this node as a condition that, while it holds, REVERSES "
        "THAT edge's causal link — the cause then acts on the outcome "
        "the OTHER way round: where it normally makes the outcome more "
        "likely it makes it less, and vice versa (think 'the mechanism "
        "was wired backwards', 'the remedy that normally follows the "
        "cause made things worse', 'the valve's flow was set to run the "
        "other way')"),
}

_PHRASING_TAIL = (
    "; it argues neither for nor against either of the edge's "
    "propositions. The test: in the absence of the cause claim, your "
    "claim ALONE must not make the outcome more or less likely — and it "
    "must not by itself make the cause more or less likely to hold "
    "either; it speaks only to HOW the cause's influence on the outcome "
    "carries. It may change that influence through the process the link's "
    "relation text (in the case above) describes or through a route of its "
    "own by which the cause acts on the outcome, and it may speak of either "
    "end's people, instruments or procedures (\"the lock keeper's water gauge "
    "had not been set against the sill for two seasons\", gating "
    "\"the lock keeper let the barge through on the gauge's reading of a "
    "full lock\" -> \"the barge grounded on the lock sill\": it bears on how "
    "far the reading could be trusted). What it must never do is act ON ITS "
    "OWN: a claim that by itself makes the outcome possible or impossible, "
    "easier or harder — a limit on the equipment the outcome needs, a "
    "condition the outcome must meet — or that by itself tells the reader "
    "whether the cause holds, is not a gate (\"the orchard's trees were a "
    "strain that survives all but the deepest frost\" makes a lost crop "
    "unlikelier with the frost warning still unknown). Its grounding is a "
    "self-contained gate strand, disjoint from the main case except for "
    "the link it gates. Name the gated "
    "link's own arrangements, institutions, or apparatus with the exact "
    "names its cause and outcome use — never a bare definite whose "
    "referent lives in another claim; beyond those, invent your own and "
    "never borrow a place, institution, register or person from any "
    "other strand")



def gate_effect(edge):
    """The recorded effect of the gate on this skeleton edge ("removed"
    when a gate rides on it without a record), or None for an ungated edge."""
    g = edge.get("gate")
    if not g:
        return "removed" if edge.get("gate_id") or edge.get("gate_ids") else None
    eff = g.get("effect")
    return eff if eff in EFFECTS else "removed"


def gates_of(edge):
    """The gate ids attached to a skeleton edge (see pf_core.edge_gates)."""
    from .pf_core import edge_gates
    return edge_gates(edge)


def effect_of(graph, gate_node, source=None, target=None):
    """The effect recorded for gate `gate_node` (on the (source, target) edge when
    given, else on the first edge it gates), or None."""
    for e in graph["edges"]:
        if gate_node in gates_of(e) and (
                source is None or (e["source"], e["target"]) == (source, target)):
            return gate_effect(e)
    return None


#: what a gate's mechanism must do, per effect (r3 review: n4's rubric
#: explained a switch-off for a REVERSED link; n11's term-day delay
#: explained a slowdown for a link weakened almost to nothing)
_MECHANISM = {
    "removed": ("a condition under which the cause stops mattering to the "
                "outcome at all"),
    "weakened": ("a condition that blunts the cause's effect — it still "
                 "pushes the same way, only less"),
    "strengthened": ("a condition that amplifies the cause's effect — the "
                     "same direction, more"),
    "reversed": ("a condition under which the cause now pushes the outcome "
                 "the OTHER way"),
}


def mechanism_line(effect, gated_up=None, gated_down=None, up=None, down=None):
    """The gate writer's MECHANISM line for one gate: what its condition
    must do to the link, with the faint and weak cases spelled out (a faint
    or weak reversal is a small push the other way; a link weakened to
    faint keeps a trace). Its own words keep to the gate's band: "faintly"
    and "weakly" are those bands' words, and nothing here claims
    near-certainty (G9 T-09)."""
    from . import calibration as C
    effect = effect if effect in _MECHANISM else "removed"
    line = f"MECHANISM — {_MECHANISM[effect]}"
    gband = (max(C.factor_band(gated_up) or 0, C.factor_band(gated_down) or 0)
             if gated_up is not None and gated_down is not None else None)
    if effect == "reversed" and gband is not None and gband <= 1:
        how = "faintly: a small tip" if gband == 0 else "weakly: a small push"
        line += (f", and only {how} the other way, not a full flip. A "
                 f"condition that merely stops the cause mattering describes "
                 f"a switch-off, not a reversal")
    elif effect == "weakened" and gband == 0 and up is not None and down is not None \
            and max(C.factor_band(up) or 0, C.factor_band(down) or 0) >= 1:
        line += (" — here almost to nothing: a condition that leaves the "
                 "cause a trace of its effect, not one that merely delays it")
    return line + ". Both clauses stay consistent with the gate claim."


def change_word(effect):
    """'switched off' / 'weakened' / 'strengthened' / 'reversed': the
    change as the gate writer's message names it (never pf's "removed")."""
    return _CHANGE.get(effect, _CHANGE["removed"])


def verb(effect):
    """'switches off' / 'weakens' / 'strengthens' / 'reverses'."""
    return _VERB.get(effect, _VERB["removed"])


def phrasing(effect):
    """The node-writing instruction for a gate / gate node head."""
    return _PHRASING.get(effect, _PHRASING["removed"]) + _PHRASING_TAIL


def head_line(edge, eid, effect):
    """The YOUR NODE line for the gate's own call."""
    s, t = edge["source"], edge["target"]
    return (f"  - it GATES edge {eid} [{s} -> {t}] (while it holds it "
            f"{verb(effect)} that link) — the causal link and its relation "
            f"text appear in the case above: {phrasing(effect)}")


def notice(eid, s, t, gate_node, status, effect):
    """The sub-line at an endpoint's call announcing the gate on its edge."""
    effect = effect or "removed"
    return (f"    the edge {eid} [{s} -> {t}] is GATED by {gate_node}: a separate "
            f"claim that {verb(effect)} this link while it holds "
            f"({status})")


def repair_line(nid, s, t, note, effect, others=()):
    """The gate-family repair line for one member of a gated link's
    family: a gate, or the link's cause (G9 MSG-24), correlated with the
    `others` beyond the shared machinery. The change is named in the
    change question's words, never pf's "removed" (G9 MSG-15)."""
    who = " and ".join(others) if others else "another claim of that family"
    apart = ("they all hold or fail independently" if len(others) > 1
             else "the two hold or fail independently")
    if nid == s:
        return (f"- your claim {s}, the cause of the gated link {s} -> {t}, "
                f"reads as correlated with {who} beyond the shared machinery "
                f"({note}); remove what ties it to {who}, so {apart}.")
    do = {"removed": "switch the link off", "weakened": "damp the link",
          "strengthened": "amplify the link",
          "reversed": "reverse the link"}.get(effect or "removed", "switch the link off")
    return (f"- your claim {nid} gates the link {s} -> {t} (while it holds "
            f"it {verb(effect)} the link) but reads as correlated with {who} "
            f"beyond the shared machinery ({note}); remove what ties it to "
            f"{who}, so {apart} — it must still {do}.")


def judge_role(effect):
    """The role tag for a gate claim in the gate-family gate's user message."""
    effect = effect or "removed"
    return f"   (gate — {verb(effect)} the link while it holds)"
