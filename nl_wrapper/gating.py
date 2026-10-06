"""Effect-aware wording for GATE nodes (probability-flow 1.2) and their 0.x
ancestor, the undercutter.

A 0.x undercutter is a HARD gate: while it holds the attacked edge is
switched off. A 1.2 gate replaces the gated edge's weight by its own and
so may also WEAKEN, STRENGTHEN or REVERSE the link (`causal_graph.GateInfo
.classify`, carried on the legacy skeleton as `edge["gate"]["effect"]` and
in `graph["gates"]`). The 0.x prompts were written for the hard case
("voids the edge", "the cause does not act this time"); fed a soft gate
they would ask for a voiding condition and the strengthening gate G2 of the
showcase graph would come out written as an off-switch. Every prompt site
that names what a gate does now goes through this module, keyed by the
effect. With no effect recorded (a 0.x graph) each helper returns the
legacy string byte-for-byte, so the 0.x prompts are unchanged.

Rulings behind the wording (2026-10-06): a gate node has an implicit prior
of 0.5 (no blending question); a gate's sub-graph is DISJOINT from the main
graph — it touches it only through the gated edge's target CPT, exactly as
an undercutter side-debate did; and the gate is not independent of the
gated edge's source GIVEN THE TARGET (the two interact in that CPT), while
marginally — the target left unsettled — they are, which is what the
undercut gate tests."""

EFFECTS = ("removed", "weakened", "strengthened", "reversed")

# what the gate does to the link, as a verb phrase (3rd person singular)
_VERB = {"removed": "switches off", "weakened": "weakens",
         "strengthened": "strengthens", "reversed": "reverses"}

# the mechanism to invent, per effect
_PHRASING = {
    "removed": (
        "phrase this node as a conclusion that, if established, SWITCHES "
        "THAT edge's causal link OFF while it holds — the cause then has "
        "no bearing on the outcome either way (think 'the safeguard that "
        "normally lets the cause act was absent', 'the mechanism was "
        "blocked that once', 'the arrangement was never in force')"),
    "weakened": (
        "phrase this node as a conclusion that, if established, DAMPS "
        "THAT edge's causal link while it holds — the cause still acts "
        "on the outcome in the same direction, but with markedly less "
        "force (think 'the channel was partly blocked', 'a buffer "
        "absorbed most of the effect', 'the arrangement applied only "
        "part of the time')"),
    "strengthened": (
        "phrase this node as a conclusion that, if established, "
        "AMPLIFIES THAT edge's causal link while it holds — the cause "
        "acts on the outcome in the same direction, but with markedly "
        "more force (think 'the check that normally limits the cause "
        "was absent', 'the channel was wide open that season', 'the "
        "mechanism ran unchecked')"),
    "reversed": (
        "phrase this node as a conclusion that, if established, REVERSES "
        "THAT edge's causal link while it holds — the cause then acts on "
        "the outcome the OTHER way round: where it normally makes the "
        "outcome more likely it makes it less, and vice versa (think 'the "
        "mechanism was wired backwards', 'the remedy that normally "
        "follows the cause made things worse', 'the signal was "
        "inverted')"),
}

_PHRASING_TAIL = (
    "; it argues neither for nor against either of the edge's "
    "propositions. The test: in the absence of the cause claim, your "
    "claim ALONE must not make the outcome more or less likely — and it "
    "must not by itself make the cause more or less likely to hold "
    "either; it speaks only to HOW the cause's influence on the outcome "
    "carries. Its grounding is a self-contained side-argument, disjoint "
    "from the main case except for the link it gates. Name any of the "
    "main case's arrangements, institutions, or apparatus you touch with "
    "the exact names the case already uses — never a bare definite whose "
    "referent lives in another claim")

# ── the 0.x strings, verbatim ──
LEGACY_PHRASING = (
    "phrase this node as a conclusion that, if established, "
    "makes THAT edge's causal link INOPERATIVE — it voids the "
    "edge (think 'the safeguard that normally lets the cause "
    "act was absent', 'the mechanism was blocked that once', "
    "'the arrangement was never in force'); it argues neither "
    "for nor against either of the edge's propositions. The "
    "test: in the absence of the cause claim, your claim "
    "ALONE must not make the outcome more or less likely — "
    "and it must not by itself make the cause more or less "
    "likely to hold either; it speaks only to whether the "
    "cause's influence on the outcome carries. Name any of "
    "the main case's arrangements, institutions, or "
    "apparatus you touch with the exact names the case "
    "already uses — never a bare definite whose referent "
    "lives in another claim")

ALL_EFFECTS_PHRASE = ("switches it off, weakens, strengthens or reverses "
                      "it")


def gate_effect(edge):
    """The recorded effect of the gate on this skeleton edge, or None for
    a 0.x undercut edge (no `gate` record)."""
    g = edge.get("gate")
    if not g:
        return None
    eff = g.get("effect")
    return eff if eff in EFFECTS else None


def undercutters(edge):
    """The gate / undercutter ids attached to a skeleton edge."""
    return (edge.get("undercutter_ids")
            or ([edge["undercutter_id"]] if edge.get("undercutter_id")
                else []))


def effects_by_edge(graph):
    """{(source, target): effect-or-None} for every gated / undercut edge."""
    return {(e["source"], e["target"]): gate_effect(e)
            for e in graph["edges"] if undercutters(e)}


def effect_of(graph, uc, source=None, target=None):
    """The effect recorded for gate `uc` (on the (source, target) edge when
    given, else on the first edge it gates), or None."""
    for e in graph["edges"]:
        if uc in undercutters(e) and (
                source is None or (e["source"], e["target"]) == (source, target)):
            return gate_effect(e)
    return None


def verb(effect):
    """'switches off' / 'weakens' / 'strengthens' / 'reverses'; the legacy
    'voids' when no effect is recorded."""
    return _VERB.get(effect, "voids")


def phrasing(effect):
    """The node-writing instruction for a gate / undercutter head."""
    if effect is None:
        return LEGACY_PHRASING
    return _PHRASING[effect] + _PHRASING_TAIL


def head_line(edge, eid, effect):
    """The YOUR NODE line for the gate's own call."""
    s, t = edge["source"], edge["target"]
    if effect is None:
        return (f"  - it UNDERCUTS edge {eid} [{s} -> {t}] — that causal "
                f"link and its relation text appear in the case above: "
                f"{LEGACY_PHRASING}")
    return (f"  - it GATES edge {eid} [{s} -> {t}] ({effect}: while it "
            f"holds it {verb(effect)} that link) — the causal link and "
            f"its relation text appear in the case above: "
            f"{phrasing(effect)}")


def notice(eid, s, t, uc, status, effect):
    """The sub-line at an endpoint's call announcing the gate on its edge."""
    if effect is None:
        return (f"    the edge {eid} [{s} -> {t}] is attacked by undercutter "
                f"{uc}: a separate claim that voids this link ({status})")
    return (f"    the edge {eid} [{s} -> {t}] is GATED by {uc}: a separate "
            f"claim that {verb(effect)} this link while it holds "
            f"({status})")


def side_debate_line(effects):
    """The SIDE-DEBATE line of a gate / undercutter chunk; `effects` are
    the effects of the gates the chunk's heads carry."""
    if not any(e is not None for e in effects):
        return ("  - it belongs to a SIDE-DEBATE: a self-contained "
                "sub-argument, distinct in grounding from the main "
                "case, whose conclusion voids a causal link "
                "elsewhere (the cause does not act on its outcome "
                "when it holds). When your claim touches the "
                "main case's arrangements, institutions, or apparatus, "
                "NAME them with the exact names the case has "
                "already used — never a bare definite ('the "
                "network's digitisers', 'the certified recording "
                "chain') whose referent lives in another claim")
    known = sorted({e for e in effects if e is not None})
    what = (f"{verb(known[0])} it" if len(known) == 1
            else ALL_EFFECTS_PHRASE)
    return (f"  - it belongs to a SIDE-DEBATE: a self-contained "
            f"sub-argument, disjoint in grounding from the main case, "
            f"whose conclusion GATES a causal link elsewhere — while it "
            f"holds it {what} (the cause then acts differently on its "
            f"outcome; the gate node's own line says exactly how). It "
            f"meets the main case only at that link. When your claim "
            f"touches the main case's arrangements, institutions, or "
            f"apparatus, NAME them with the exact names the case has "
            f"already used — never a bare definite ('the network's "
            f"digitisers', 'the certified recording chain') whose "
            f"referent lives in another claim")


def mint_header(effects):
    """The NAME THE UNDERCUTTER STRAND(S) paragraph; `effects` are the
    effects of the links being minted."""
    if not any(e is not None for e in effects):
        return ("NAME THE UNDERCUTTER STRAND(S) — the causal "
                "link(s) you just wrote are each attacked by an "
                "UNDERCUTTER: a separate side-debate, written "
                "after this call, whose claims argue that the "
                "cause does not act on the outcome this time "
                "(arguing neither for nor against either "
                "endpoint). For each, return one "
                "`undercutter_domains` entry — a short "
                "noun-phrase label plus a one-line description of "
                "the territory that side-debate's claims will "
                "draw on. It must be about that link's "
                "operation, yet draw through a channel "
                "DISJOINT from every strand in the STRAND MAP — "
                "their domains AND their planned materials — and "
                "from this claim's own grounding: different "
                "records, different instruments, different "
                "people. It must NOT be another discretionary "
                "action by an actor or institution whose conduct "
                "any strand reads (one actor's decisions all flow"
                " from one underlying assessment and would rise "
                "and fall together); prefer definitional, "
                "procedural, technical, or third-party "
                "conditions.")
    return ("NAME THE GATE STRAND(S) — the causal link(s) you just "
            "wrote are each GATED: a separate side-debate, written "
            "after this call, whose claims establish a condition under "
            "which the cause's influence on the outcome CHANGES — each "
            "link below says how (switched off, weakened, strengthened "
            "or reversed) — arguing neither for nor against either "
            "endpoint. For each, return one `undercutter_domains` "
            "entry — a short noun-phrase label plus a one-line "
            "description of the territory that side-debate's claims "
            "will draw on. It must be about HOW that link operates, "
            "yet draw through a channel DISJOINT from every strand in "
            "the STRAND MAP — their domains AND their planned "
            "materials — and from this claim's own grounding: "
            "different records, different instruments, different "
            "people. It must NOT be another discretionary action by an "
            "actor or institution whose conduct any strand reads (one "
            "actor's decisions all flow from one underlying assessment "
            "and would rise and fall together); prefer definitional, "
            "procedural, technical, or third-party conditions.")


def mint_item(mkey, ucs, effect):
    """One minted-link bullet under the header."""
    if effect is None:
        return (f"  - the {mkey} link, undercut by {', '.join(ucs)} "
                f"(return key \"{mkey}\")")
    return (f"  - the {mkey} link, gated by {', '.join(ucs)} — while the "
            f"gate holds it {verb(effect)} the link ({effect}) (return "
            f"key \"{mkey}\")")


def repair_line(nid, s, t, note, effect):
    """The undercut-gate repair feedback for a dependent gate head."""
    if effect is None:
        return (f"- {nid} undercuts the {s} -> {t} inference but reads as "
                f"correlated with another claim in that inference's family "
                f"beyond the shared machinery ({note}); rewrite it so its "
                f"truth would not rise or fall with that claim's — void "
                f"the inference through a different condition, record, or "
                f"actor.")
    do = {"removed": "switch the link off", "weakened": "damp the link",
          "strengthened": "amplify the link",
          "reversed": "reverse the link"}[effect]
    return (f"- {nid} gates the {s} -> {t} inference ({effect}: it "
            f"{verb(effect)} the link while it holds) but reads as "
            f"correlated with another claim in that inference's family "
            f"beyond the shared machinery ({note}); rewrite it so its "
            f"truth would not rise or fall with that claim's — {do} "
            f"through a different condition, record, or actor.")


def stage1_count_line(n_branch, n_uc, gated):
    """The stage-1 structure line handed to the topic call."""
    base = (f"The graph has 1 hypothesis (the outcome in question), "
            f"{n_branch} independent causal branches acting on it, and ")
    if not gated:
        return base + f"{n_uc} undercutter side-debates."
    return (base + f"{n_uc} gating side-debates (each a side-condition "
            f"that switches off, weakens, strengthens or reverses one "
            f"causal link while it holds).")


def judge_role(effect):
    """The role tag for a gate claim in the undercut gate's user message."""
    if effect is None:
        return "   (undercutter)"
    return f"   (gate — {verb(effect)} the link while it holds)"
