"""The gate-text writer: how a gated link's cause acts on its outcome while
the gate holds."""

from .. import calibration as C
from .. import describe, gating
from .assembly import clause_pair_line, revision_lines, unframed
from .relations import (
    FEW_DATES_RULE,
    ONE_WORLD_RULE,
    PLAIN_LANGUAGE_RULE,
    RESERVED_FACTOR_RULE,
    clause_errors,
    necessity_rule,
)

GATE_SYSTEM = """\
You are writing the gate text for one gate claim of a fictional debate
case file. A gate is a claim that, while it holds, changes what one cause
does to its outcome: the link's two odds factors are replaced by the
gate's pair, so the link may be switched off (the cause then has no
bearing on the outcome either way), weakened, strengthened or reversed.
The gate speaks only to the cause's influence on the outcome: it argues
neither for nor against the cause or the outcome, and it moves the
outcome only together with the cause, never on its own.

For each listed gate write two clauses describing the link while the
gate holds, one per truth state of the cause. They are joined
mechanically as 'While “<the gate's claim>” holds, should “<the cause's
claim>” hold, {if_true}. Should it not, {if_false}.', so the gate and the
cause are named for you:
  - if_true: what the cause turning out TRUE then does to the odds of the
    outcome — completes "While “<gate>” holds, should “<cause>” hold, …";
    land the stated band (switched off: the outcome's odds stay where
    they are).
  - if_false: what the cause turning out FALSE then does — completes
    "Should it not, …"; land its band (switched off: the outcome's odds
    stay where they are).
Each gate entry shows the link's own text, the process by which the
cause acts on the outcome: the gate changes that process, or acts through
a route of its own, and contradicts nothing the link's text says.

Rules:
  - FORM. 8-30 words per clause, starting lowercase unless it opens with
    a name; no leading connective ("and", "but", "so"), no digits.
  - MECHANISM. Each clause says what the cause then does to the outcome,
    through what working of the gate's condition (a standby supplier
    makes the cause's shortfall irrelevant to the outcome; a rule that
    routes every decision through the cause makes it count for more),
    adding no new checkable specifics. It never argues for or against the
    gate claim or the cause claim.
  - Engage the cause and the outcome exactly as stated; never assert that
    either holds.
  - MECHANISM MATCHES THE CHANGE. The gate's condition must produce the
    change each gate lists — switched off (the cause stops mattering),
    weakened (it matters less, same direction), strengthened (it matters
    more, same direction) or reversed (it now pushes the other way). A
    condition that only stops the cause mattering is a switch-off, never a
    reversal; a delay is a weakening, never a near-cancellation.
""" + necessity_rule("gated link") + """
""" + "\n".join([PLAIN_LANGUAGE_RULE, ONE_WORLD_RULE, FEW_DATES_RULE, RESERVED_FACTOR_RULE]) + """
    A switched-off link has no band: its clauses use none of these words.
Return an entry for every listed gate, keyed by the gate, source and
target ids exactly as given."""


#: A gate text names the cause it modulates, and the gate by its claim, as
#: the template does # D-81
GATE_FRAME_TRUE = "While {gate} holds, should {cause} hold, "


GATE_FRAME_FALSE = "Should it not, "


def assemble_gate_relation(cause_q, if_true, if_false, gate_q=None):
    """'While “gate” holds, should “cause” hold, {if_true}. Should it not,
    {if_false}.' — `gate_q` and `cause_q` are the QUOTED claims of the gate
    and of the cause whose link it modulates; the two clauses are indexed by
    that cause's truth while the gate holds. Without `gate_q` the gate is
    "the gate" (a caller not yet passing it)."""
    return (f"{GATE_FRAME_TRUE.format(gate=gate_q or 'the gate', cause=cause_q)}"
            f"{unframed(if_true)}. {GATE_FRAME_FALSE}{unframed(if_false)}.")


def claim_gate_texts(client, graph, nid, glossary, topic, *, feedback=None,
                     only=None, relations=None, previous=None):
    """Generate the gate text for every gate whose GATE NODE is claim
    `nid` (`graph["gates"]`: {node, source, target, up, down, effect}), all
    of them or the `only` (gate, source, target) keys. `relations`
    ({(source, target): text}) gives each gate entry its link's own text.
    `previous` ({key: its current entry}): the flagged entries, printed
    under the feedback's YOUR PREVIOUS TEXT (P15). Returns {(gate, source,
    target): {"if_true", "if_false", "text"}} for every entry that
    validates."""
    from ..schemas import GateTextList
    jobs = [g for g in graph.get("gates") or []
            if g["node"] == nid and g["source"] in glossary
            and g["target"] in glossary and g["node"] in glossary
            and (only is None or (g["node"], g["source"], g["target"]) in only)]
    if not jobs:
        return {}
    system = GATE_SYSTEM + f"\n\nWorld: {topic.world}"
    keys = {(g["node"], g["source"], g["target"]) for g in jobs}
    base = [f"Gates ({len(jobs)}):"]
    for g in jobs:
        ungated = next((e for e in graph["edges"] if e["source"] == g["source"]
                        and e["target"] == g["target"]), None)
        base += [
            f"  - gate {g['node']}: \"{glossary[g['node']]}\"",
            f"      modulates the link from cause {g['source']} "
            f"(\"{glossary[g['source']]}\") to outcome {g['target']} "
            f"(\"{glossary[g['target']]}\")",
        ]
        link_text = (relations or {}).get((g["source"], g["target"]))
        if link_text:
            base.append(f"      the link's own text: \"{link_text}\"")
        if ungated is not None:
            base.append(f"      ungated, the cause "
                        f"{C.factor_phrase(ungated['up'], ungated['down'], 'the outcome')}")
        base.append(f"      WHILE THE GATE HOLDS ({gating.change_word(g.get('effect'))}), "
                    f"the cause {C.factor_phrase(g['up'], g['down'], 'the outcome')}")
        base.append("      " + gating.mechanism_line(
            g.get("effect"), g["up"], g["down"],
            *((ungated["up"], ungated["down"]) if ungated is not None else (None, None))))
    base += revision_lines(feedback, [
        clause_pair_line(f"gate {k[0]} on {k[1]} -> {k[2]}",
                         previous[k].get("if_true", ""), previous[k].get("if_false", ""))
        for k in sorted(previous or {}) if k in keys and previous[k]])
    user, result = "\n".join(base), {}
    pending = set(keys)
    for _attempt in range(2):
        out = client.structured(kind="gate_texts", schema=GateTextList,
                                system=system, user=user)
        got = {(x.gate, x.source, x.target): x for x in out.gates}
        bad = []
        for key in sorted(pending):
            x = got.get(key)
            errs = ([f"no clauses for gate {key[0]} on {key[1]} -> {key[2]}"]
                    if x is None else
                    clause_errors(key, (("if_true", x.if_true),
                                         ("if_false", x.if_false))))
            if errs:
                bad.append("; ".join(errs))
            else:
                result[key] = {"if_true": unframed(x.if_true),
                               "if_false": unframed(x.if_false),
                               "text": assemble_gate_relation(
                                   describe.quote(glossary[key[1]]),
                                   x.if_true, x.if_false,
                                   gate_q=describe.quote(glossary[key[0]]))}
        pending -= set(result)
        if not pending:
            break
        user = (user + "\n\nYOUR PREVIOUS ATTEMPT FAILED validation:\n"
                + "\n".join("  " + b for b in bad)
                + "\nReturn the failing entries again, fixing exactly this.")
    return result
