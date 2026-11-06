"""The gate-text writer: how a gated link's cause acts on its outcome while
the gate holds."""

from .. import calibration as C
from .. import describe, gating
from .assembly import unframed
from .relations import ONE_WORLD_RULE, PLAIN_LANGUAGE_RULE, RESERVED_FACTOR_RULE, clause_errors

GATE_SYSTEM = """\
You are writing GATE text for one gate claim of a fictional debate case
file.
Arrows run from CAUSE to EFFECT. A GATE is a claim that, while it holds,
CHANGES what one cause does to its outcome: the cause's two odds factors
are REPLACED by the gate's pair — the link may be switched off entirely
(the cause then has no bearing on the outcome either way), weakened,
strengthened, or even reversed. The gate speaks only to the cause's
influence on the outcome; it argues neither for nor against either of
them on its own.

For each listed gate write TWO clauses describing the modulated link
WHILE THE GATE HOLDS, one per truth state of the cause. They are joined
mechanically as 'While “<the gate's claim>” holds, should “<the cause's
claim>” hold, {if_true}. Should it not, {if_false}.', so the gate and the
cause are named for you:
  - if_true: what the CAUSE turning out TRUE then does to the odds of the
    outcome — completes "While “<gate>” holds, should “<cause>” hold, …";
    land the stated band (for a switched-off link: the odds are left where
    they stand).
  - if_false: what the CAUSE turning out FALSE then does — completes
    "Should it not, …"; land its band (switched off: unchanged).
Each clause is about what the cause does to the outcome under the gate,
not about the gate itself.

Rules:
  - 8-30 words per clause, starting lowercase; no connectives, no digits.
  - Explain the change through the gate's mechanism in the story world
    (a standby supplier makes the cause's shortfall irrelevant to the
    outcome; a rule that routes every decision through the cause makes it
    count for more), adding no new checkable specifics.
  - Engage the cause and the outcome exactly as stated; never assert that
    either holds.
  - MECHANISM MATCHES THE CHANGE. The gate's condition must produce the
    change each gate lists — switched off (the cause stops mattering),
    weakened (it matters less, same direction), strengthened (it matters
    more, same direction) or reversed (it now pushes the other way). A
    condition that only stops the cause mattering is a switch-off, never a
    reversal; a delay is a weakening, never a near-cancellation.
  - The gate claim has no effect of its own on the outcome: only the gate
    together with the cause moves it.
""" + PLAIN_LANGUAGE_RULE + "\n" + ONE_WORLD_RULE + "\n" + RESERVED_FACTOR_RULE + """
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
                     only=None):
    """Generate the gate text for every gate whose GATE NODE is claim
    `nid` (`graph["gates"]`: {node, source, target, up, down, effect}), all
    of them or the `only` (gate, source, target) keys.
    Returns {(gate, source, target): {"if_true", "if_false", "text"}} for
    every entry that validates."""
    from ..schemas import GateTextList
    jobs = [g for g in graph.get("gates") or []
            if g["node"] == nid and g["source"] in glossary
            and g["target"] in glossary and g["node"] in glossary
            and (only is None or (g["node"], g["source"], g["target"]) in only)]
    if not jobs:
        return {}
    system = GATE_SYSTEM + f"\n\nWorld: {topic.world}"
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
        if ungated is not None:
            base.append(f"      ungated, the cause "
                        f"{C.factor_phrase(ungated['up'], ungated['down'], 'the outcome')}")
        base.append(f"      WHILE THE GATE HOLDS ({g.get('effect') or 'changed'}), "
                    f"the cause {C.factor_phrase(g['up'], g['down'], 'the outcome')}")
        base.append("      " + gating.mechanism_line(
            g.get("effect"), g["up"], g["down"],
            *((ungated["up"], ungated["down"]) if ungated is not None else (None, None))))
    if feedback:
        base.append("\nREVISION FEEDBACK — a quality check flagged your "
                    "previous entries as follows; fix exactly this:\n"
                    + feedback)
    user, result = "\n".join(base), {}
    pending = {(g["node"], g["source"], g["target"]) for g in jobs}
    for _attempt in range(2):
        out = client.structured(kind="gate_texts", schema=GateTextList,
                                system=system, user=user)
        got = {(x.gate, x.source, x.target): x for x in out.gates}
        bad = []
        for key in sorted(pending):
            x = got.get(key)
            errs = (["missing entry"] if x is None else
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
