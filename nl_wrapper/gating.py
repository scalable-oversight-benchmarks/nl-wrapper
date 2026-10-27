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
    "end's people, instruments or procedures (\"two of the five microscopes "
    "used in the study were malfunctioning\", gating \"microbes with "
    "pseudopods were identified under the study's microscopes\" -> \"the "
    "organism was classified as an amoeba\": it bears on how far the "
    "identification can be trusted). What it must never do is act ON ITS "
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

ALL_EFFECTS_PHRASE = ("switches it off, weakens, strengthens or reverses "
                      "it")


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


def effect_of(graph, uc, source=None, target=None):
    """The effect recorded for gate `uc` (on the (source, target) edge when
    given, else on the first edge it gates), or None."""
    for e in graph["edges"]:
        if uc in gates_of(e) and (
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
    must do to the link, with the faint cases spelled out (a faint reversal
    is a small tip the other way; a link weakened to faint keeps only a
    trace)."""
    from . import calibration as C
    effect = effect if effect in _MECHANISM else "removed"
    line = f"MECHANISM — {_MECHANISM[effect]}"
    gband = (max(C.factor_band(gated_up) or 0, C.factor_band(gated_down) or 0)
             if gated_up is not None and gated_down is not None else None)
    if effect == "reversed" and gband is not None and gband <= 1:
        line += (", and only SLIGHTLY: a small tip the other way, not a "
                 "dramatic flip. A condition that merely stops the cause "
                 "mattering describes a switch-off, not a reversal")
    elif effect == "weakened" and gband == 0 and up is not None and down is not None \
            and max(C.factor_band(up) or 0, C.factor_band(down) or 0) >= 1:
        line += (" — here almost to nothing: a condition that leaves only a "
                 "trace of the cause's effect, not one that merely delays it")
    return line + ". Both clauses must stay consistent with the gate claim."


def verb(effect):
    """'switches off' / 'weakens' / 'strengthens' / 'reverses'."""
    return _VERB.get(effect, _VERB["removed"])


def phrasing(effect):
    """The node-writing instruction for a gate / gate node head."""
    return _PHRASING.get(effect, _PHRASING["removed"]) + _PHRASING_TAIL


def head_line(edge, eid, effect):
    """The YOUR NODE line for the gate's own call."""
    s, t = edge["source"], edge["target"]
    effect = effect or "removed"
    return (f"  - it GATES edge {eid} [{s} -> {t}] ({effect}: while it "
            f"holds it {verb(effect)} that link) — the causal link and "
            f"its relation text appear in the case above: "
            f"{phrasing(effect)}")


def notice(eid, s, t, uc, status, effect):
    """The sub-line at an endpoint's call announcing the gate on its edge."""
    effect = effect or "removed"
    return (f"    the edge {eid} [{s} -> {t}] is GATED by {uc}: a separate "
            f"claim that {verb(effect)} this link while it holds "
            f"({status})")


def side_debate_line(effects):
    """The GATE STRAND line of a gate / gate node chunk; `effects` are
    the effects of the gates the chunk's heads carry."""
    known = sorted({e or "removed" for e in effects}) or ["removed"]
    what = (f"{verb(known[0])} it" if len(known) == 1
            else ALL_EFFECTS_PHRASE)
    return (f"  - it belongs to a GATE STRAND: a self-contained "
            f"strand of claims, disjoint in grounding from the main case, "
            f"whose head claim GATES a causal link elsewhere — while it "
            f"holds it {what} (the cause then acts differently on its "
            f"outcome; the gate node's own line says exactly how). It "
            f"meets the main case only at that link. When your claim "
            f"touches the gated link's own arrangements, institutions, or "
            f"apparatus, NAME them with the exact names its cause and "
            f"outcome use — never a bare definite ('the network's "
            f"digitisers', 'the certified recording chain') whose "
            f"referent lives in another claim. Everything else your "
            f"strand needs, invent: never borrow a place, institution, "
            f"register or person from another strand")


def mint_header(effects):
    """The NAME THE GATE NODE STRAND(S) paragraph; `effects` are the
    effects of the links being minted."""
    return ("NAME THE GATE STRAND — the claim you write in this call is "
            "a GATE on the causal link(s) below (both ends and the link's "
            "text are already in the case): it heads its own gate strand, "
            "whose claims set out a condition under which the cause's "
            "influence on the outcome CHANGES — each link below says how "
            "(switched off, weakened, strengthened or reversed) — arguing "
            "neither for nor against either endpoint. Write this claim "
            "inside that strand, and for each link return one "
            "`gate_domains` entry — a short noun-phrase label plus a "
            "one-line description of the territory your claim and the "
            "claims written after it for its causes draw on. It must be "
            "about HOW that link operates, yet draw through a channel "
            "DISJOINT from every strand in the STRAND MAP — their domains "
            "AND their planned materials — and from the grounding of the "
            "link's own two claims: different records, different "
            "instruments, different people. It must NOT be another discretionary action by an "
            "actor or institution whose conduct any strand reads (one "
            "actor's decisions all flow from one underlying assessment "
            "and would rise and fall together); prefer definitional, "
            "procedural, technical, or third-party conditions. Name "
            "SUBJECT MATTER (a procedure, record, arrangement, "
            "condition), never a conclusion, a reading of the facts, "
            "or what people say about the case.")


def mint_item(mkey, ucs, effect):
    """One minted-link bullet under the header."""
    effect = effect or "removed"
    return (f"  - the {mkey} link, gated by {', '.join(ucs)} — while the "
            f"gate holds it {verb(effect)} the link ({effect}) (return "
            f"key \"{mkey}\")")


def repair_line(nid, s, t, note, effect):
    """The gate-gate repair feedback for a dependent gate head."""
    effect = effect or "removed"
    do = {"removed": "switch the link off", "weakened": "damp the link",
          "strengthened": "amplify the link",
          "reversed": "reverse the link"}[effect]
    return (f"- {nid} gates the {s} -> {t} causal link ({effect}: it "
            f"{verb(effect)} the link while it holds) but reads as "
            f"correlated with another claim in that link's family "
            f"beyond the shared machinery ({note}); remove what ties it "
            f"to that claim, so its truth would not rise or fall with that "
            f"claim's — it must still {do}.")


def stage1_count_line(n_branch, n_uc, gated, n_effect=0, n_mixed=0):
    """The stage-1 structure line handed to the topic call: `n_branch`
    cause strands acting on the hypothesis, `n_effect` strands of its
    consequences, `n_mixed` strands holding both, `n_uc` gate strands."""
    parts = [f"{n_branch} independent strands of causes acting on it"]
    if n_effect:
        parts.append(f"{n_effect} independent strands of its consequences")
    if n_mixed:
        parts.append(f"{n_mixed} mixed strands holding causes of it and "
                     f"consequences of it")
    return (f"The graph has 1 hypothesis (the outcome in question), "
            f"{', '.join(parts)}, and {n_uc} gate strands (each headed by "
            f"a side-condition that switches off, weakens, strengthens or "
            f"reverses one causal link while it holds).")


def judge_role(effect):
    """The role tag for a gate claim in the gate-family gate's user message."""
    effect = effect or "removed"
    return f"   (gate — {verb(effect)} the link while it holds)"
