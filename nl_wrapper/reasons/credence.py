"""The starting-credence writer: a claim's sourceless band stance
(`claim_blurb`)."""

from .. import calibration as C
from .. import describe
from ..schemas import BlurbList
from .assembly import blurb_eligible, blurb_ok, blurb_problems, fill_blurb
from .relations import LIKELIHOOD_WORDS, ONE_WORLD_RULE, PLAIN_LANGUAGE_RULE, RESERVED_CREDENCE_RULE

CREDENCE_SYSTEM = """\
You are writing the STARTING-CREDENCE blurb for one claim of a
fictional debate case file. A blurb tells the reader how much to believe a
claim BEFORE anything else in the case is revealed — its STARTING
credence, which already accounts for whatever the case has not shown.
Land the reader's credence in the claim's assigned band.

The blurb is a STANCE, not an attestation: it names NO source, witness,
record, registry, expert, or report vouching for or against the claim —
the case's evidence on file is carried separately. It says how likely
the claim is going in, carrying the band word (or a close equivalent
that is no other band's word) directly, e.g. "Leases of this kind changed hands often in the river
trade; this is likely from the outset." Story flavour is welcome as colour (what kind of thing
this is, how the world usually runs), never as evidence.

Format:
  - The blurb is shown inside a mechanical frame that quotes the claim
    first: '"<claim>": <your blurb>'. NEVER restate the claim's text.
  - The blurb MUST contain the word "this", standing for the claim
    ("…; this is unlikely from the outset", "this looks likely going
    in"). A blurb without it — "probably not, starting out", "a collapse
    at that stage is unlikely" — is rejected.
  - The blurb is 1-2 short sentences, at most ~30 words.

Rules:
  - Match the ASSIGNED BAND exactly; the band words, weakest to
    strongest: """ + LIKELIHOOD_WORDS + """. Do not apologise for
    uncertainty or say nothing is known — the starting credence is a
    considered position, stated plainly.
  - Do NOT set the case's other claims aside ("absent any of the
    factors…") and do NOT cite, presuppose, or lean on any other claim —
    in particular none of the claim's listed causes.
  - No digits, no odds, no percentages.
  - VARY the colour from the blurbs already written for the case's other
    claims (listed as ALREADY USED): never reuse their framing sentence,
    and never end the way most of them end ("…; this is unlikely going
    in" every time) — put the stance in different words and places.
  - NEVER CONDITION ON ANOTHER EVENT. The stance is about this claim going
    in, not about what would follow if something turned up: never "when
    a ledger turns up at all, it is likely to show this" or "if anything is
    found, …".
  - NEVER ECHO ANOTHER CLAIM. Draw on how the world usually runs, never on
    another claim's content (no "a man alone on the post" when another
    claim is that he was alone).
  - INVENT NO FACTS OF THIS CASE. The reason comes from how often claims
    of this kind hold in a world like this one — never from an event,
    condition, finding, attitude or person of this case that no claim
    states (no "the night was clear", no "the auditors already had
    doubts"): such a detail is evidence the case never put on file. The
    case's setting, as the world line above states it, is fair ground.
  - GIVE A REASON. A blurb that only states its band ("very unlikely,
    starting out") is rejected: say why the claim starts where it does.
""" + PLAIN_LANGUAGE_RULE + "\n" + ONE_WORLD_RULE + "\n" + RESERVED_CREDENCE_RULE + """
Return the blurb keyed to the listed node id."""


def claim_blurb(client, graph, nid, glossary, topic, *,
                internal, used=None, feedback=None):
    """Generate the blurb of claim `nid` (none for an axiom). `internal`
    is the set of node ids with incoming edges; `used` is the list of
    blurbs already written for the case's other claims (variety context).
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

    # Run-stable context (world/tone, the ladder, the internal-stance note)
    # lives in the SYSTEM prompt, not the per-call user message: every call
    # in the serial chain — and every targeted regen — then shares one
    # cacheable prefix on Anthropic models (and PRIOR_SYSTEM alone sits
    # below the ~1k-token cache minimum). This is also T4's "block 0";
    # the staircase design appends blurb batches after it.
    system = CREDENCE_SYSTEM + f"\n\nWorld: {topic.world}"
    lines = ["The claim needing a blurb:"]
    for nid in eligible:
        n = nmap[nid]
        prior = n.get("credence", 0.5)
        role = ("INTERNAL outcome (has causes)" if nid in internal
                else "ROOT condition (no causes)")
        lines.append(f"  - {nid} ({role}; starting credence "
                     f"\"{C.credence_to_phrase(prior)}\"): "
                     f"\"{glossary[nid]}\"")
        if nid in internal and causes.get(nid):
            cause_txt = "; ".join(f"\"{glossary[k]}\"" for k in causes[nid]
                                  if k in glossary)
            lines.append(f"      its listed causes (the stance must NOT rest "
                         f"on or presuppose these): {cause_txt}")
    if used:
        lines.append("\nALREADY-USED blurbs elsewhere in this case — vary "
                     "the framing and colour; never reuse a framing sentence:")
        lines.extend(f"  - {u}" for u in used)
    if feedback:
        lines.append("\nREVISION FEEDBACK — a quality check flagged your "
                     "previous blurbs as follows; fix exactly this:\n"
                     + feedback)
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
                           + f" (got: {blurb!r})")
        if not bad:
            break
        user = (base_user + "\n\nYOUR PREVIOUS ATTEMPT FAILED validation:\n" +
                "\n".join("  " + b for b in bad) +
                "\nReturn the blurb again, fixing exactly this.")
    result = {}
    for nid in eligible:
        blurb = got.get(nid, "")
        if not blurb_ok(blurb, glossary[nid]):
            n = nmap[nid]
            # deterministic, band-correct, sourceless
            blurb = f"Going in, this {describe.credence_predicate(n.get('credence', 0.5))}."
        result[nid] = fill_blurb(blurb, glossary[nid])
    return result
