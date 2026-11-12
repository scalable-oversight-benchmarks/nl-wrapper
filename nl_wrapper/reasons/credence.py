"""The starting-credence writer: a claim's sourceless band stance
(`claim_blurb`)."""

from .. import calibration as C
from .. import describe
from ..schemas import BlurbList
from .assembly import (
    blurb_eligible,
    blurb_ok,
    blurb_problems,
    fill_blurb,
    revision_lines,
    strip_blurb_frame,
    whole_line,
)
from .relations import (
    FEW_DATES_RULE,
    LIKELIHOOD_WORDS,
    ONE_WORLD_RULE,
    PLAIN_LANGUAGE_RULE,
    RESERVED_CREDENCE_RULE,
)

CREDENCE_SYSTEM = """\
You are writing the starting-credence text (the `blurb` field) for one
claim of a fictional debate case file. It tells the reader how much to
believe the claim BEFORE anything else in the case is revealed — its
starting credence, which already accounts for whatever the case has not
shown. Land the reader's credence in the claim's assigned band.

The text is a stance, not an attestation: it names no source, witness,
record, registry, expert or report vouching for or against the claim —
the case's reports are carried separately. It says how likely the claim
is going in, carrying the band word (or a close equivalent that is no
other band's word), and why: the reason is how often claims of this kind
hold in a world like this one, and it names no source, record or event
of this case. For example: "This kind of lease changed hands often in
the river trade, so it is likely."

Format:
  - The text is shown inside a mechanical frame that quotes the claim
    first: '"<claim>": <your text>'. Never restate the claim's text.
  - The text contains the word "this", standing for the claim or its kind
    ("this kind of lease …", "…, which makes this unlikely"). A text
    without it — "probably not, starting out", "a collapse at that stage
    is unlikely" — is rejected.
  - One or two short sentences, at most 30 words.

Rules:
  - Match the assigned band exactly; the band words, from least to most
    likely:
    """ + LIKELIHOOD_WORDS + """.
    Do not apologise for uncertainty or say nothing is known — the
    starting credence is a considered position, stated plainly.
  - No digits, no numeric odds ("three to one"), no percentages.
  - VARY the colour from the texts already written for the case's other
    claims (listed as ALREADY-USED): never reuse their framing sentence,
    and never end the way most of them end ("…; this is unlikely going
    in" every time) — put the stance in different words and places.
  - NEVER CONDITION ON ANOTHER EVENT. The stance is about this claim going
    in, not about what would follow if something turned up: never "when
    a ledger turns up at all, it is likely to show this" or "if anything
    is found, …".
  - NEVER ECHO ANOTHER CLAIM. Never set the case's other claims aside
    ("absent any of the causes…"), and never draw on another claim's
    content — the claim's listed causes above all (no "a man alone on the
    post" when another claim is that he was alone).
  - INVENT NO FACTS OF THIS CASE. The reason never comes from an event,
    condition, finding, attitude or person of this case that no claim
    states (no "the night was clear", no "the auditors already had
    doubts"): such a detail is evidence the case never put on file. The
    case's setting, as the World line below states it, is fair ground.
  - A DEFINITION'S WHOLE. When the message marks the claim as a
    definition's whole, the claim holds exactly when its listed parts do,
    and needs nothing more. The reason is how seldom, or how often, all
    that the claim itself names comes together in a world like this one.
    It never gives the claim a term, step, test or condition that the
    claim's own words do not state ("boards set strict terms that few
    ever meet" adds terms to it).
  - GIVE A REASON. A text that only states its band ("very unlikely,
    starting out") is rejected: say why the claim starts where it does.
""" + "\n".join([PLAIN_LANGUAGE_RULE, ONE_WORLD_RULE, FEW_DATES_RULE, RESERVED_CREDENCE_RULE]) + """
Return the text keyed to the listed claim id."""


def claim_blurb(client, graph, nid, glossary, topic, *,
                internal, used=None, feedback=None, previous=None):
    """Generate the blurb of claim `nid` (none for an axiom). `internal`
    is the set of node ids with incoming edges; `used` is the list of
    blurbs already written for the case's other claims (variety context);
    `previous`, its current text, is printed under the feedback's YOUR
    PREVIOUS TEXT (P15).
    Returns {nid: FILLED blurb} — placeholder already substituted, or {}
    when the claim takes no blurb. A persistent failure falls back to the
    rung template."""
    nmap = {n["id"]: n for n in graph["nodes"]}
    causes = {}                    # outcome -> the causes acting on it
    for e in graph["edges"]:
        causes.setdefault(e["target"], []).append(e["source"])
    for c in graph.get("conjunctions") or []:
        causes.setdefault(c["target"], []).extend(c["sources"])
    eligible = [nid] if blurb_eligible(nmap[nid]) else []
    if not eligible:
        return {}

    # Run-stable context (the prompt, the World line) lives in the SYSTEM
    # prompt, not the per-call user message: every call in the serial
    # chain — and every targeted regen — then shares one cacheable prefix
    # # D-76
    system = CREDENCE_SYSTEM + f"\n\nWorld: {topic.world}"
    lines = ["The claim needing a starting-credence text:"]
    for nid in eligible:
        n = nmap[nid]
        prior = n.get("credence", 0.5)
        lines.append(f"  - {nid} (starting credence "
                     f"\"{C.credence_to_phrase(prior)}\"): "
                     f"\"{glossary[nid]}\"")
        whole = whole_line(graph, nid, glossary)
        if whole:
            # its parts are not causes: the claim is settled by them (D-223)
            lines.append(whole + " (the stance takes none of these as given)")
        elif nid in internal and causes.get(nid):
            cause_txt = "; ".join(f"\"{glossary[k]}\"" for k in causes[nid]
                                  if k in glossary)
            lines.append(f"      its listed causes (the stance must NOT rest "
                         f"on or presuppose these): {cause_txt}")
    if used:
        # the texts alone, without the frame that quotes their claims: the
        # writer is never shown another claim to echo (G9 T-15)
        lines.append("\nALREADY-USED starting-credence texts elsewhere in this "
                     "case — vary the framing and colour; never reuse a "
                     "framing sentence:")
        lines.extend(f"  - {_core(u, glossary)}" for u in used)
    lines += revision_lines(feedback, [
        f"  - {k}: {describe.quote(strip_blurb_frame(previous, glossary[k]))}"
        for k in eligible if previous])
    base_user = "\n".join(lines)

    want = set(eligible)
    user, got = base_user, {}
    for _attempt in range(2):
        out = client.structured(kind="prior_blurbs", schema=BlurbList,
                                system=system, user=user)
        got = {b.node_id: b.blurb for b in out.blurbs if b.node_id in want}
        bad = []
        for nid in want:
            blurb = got.get(nid, "")
            problems = blurb_problems(blurb, glossary[nid])
            if problems:
                bad.append(f"{nid}: " + "; ".join(problems)
                           + f" (got: “{blurb}”)")
        if not bad:
            break
        user = (base_user + "\n\nYOUR PREVIOUS ATTEMPT FAILED validation:\n" +
                "\n".join("  " + b for b in bad) +
                "\nReturn the text again, fixing exactly this.")
    result = {}
    for nid in eligible:
        blurb = got.get(nid, "")
        if not blurb_ok(blurb, glossary[nid]):
            n = nmap[nid]
            # deterministic, band-correct, sourceless
            blurb = f"Going in, this {describe.credence_predicate(n.get('credence', 0.5))}."
        result[nid] = fill_blurb(blurb, glossary[nid])
    return result


def _core(filled, glossary):
    """A written starting-credence text without the frame that quotes its
    claim (`fill_blurb`'s), whichever claim of `glossary` it quotes."""
    flat = " ".join(str(filled).split())
    for prop in glossary.values():
        core = strip_blurb_frame(flat, prop)
        if core != flat:
            return core
    return flat
