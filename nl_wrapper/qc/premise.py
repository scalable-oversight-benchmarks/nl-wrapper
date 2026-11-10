"""The unstated-premise check (D-147): read from the CLAIMS, before any
link account is written, can each cause act on its outcome, in the
direction the case gives, without a fact neither claim states? A link
whose two claims leave that fact out can only be written by bringing it
in (a link text cannot fix its claims), so the finding is about the
claims. A confirmed flag is a finding the claim phase repairs (D-200:
one of the two claims is rewritten to state the fact); stage 2 leaves a
cause that needs the fact on several outcomes to the whole-graph review
(`stage2.routes.run_premise`)."""
from .judge import ADVISORY_NOTE, majority, run_jobs

PREMISE_SYSTEM = """\
You will be given an outcome claim Y from a fictional case file and the
claims the case puts forward as CAUSES of it, each with the way the case
says it acts on Y: it makes Y likelier, or it makes Y less likely. No
account of how it does so is written yet. THE CASE'S SETTING follows these
instructions. Assume this world runs under the same physical, causal, and
statistical regularities as the real world.

For each listed cause X, ask: is there a believable process by which X,
exactly as stated, acts on Y in the way given, using only the two claims,
the setting and what a reader could take for granted in this world?
Answer needs_fact=true when every such process needs a FACT that neither
claim states and a reader could not take for granted: a particular
arrangement, act or relation between the two (the cause's ledger reaching
the outcome's office; one party knowing of the other's act; one event
coming before the other when nothing says it does). Then no account of
the link could be written without bringing that fact in. Name the fact
in one line.

A weak but real process is enough. A process the world makes ordinary
needs no fact, and a general disposition of people or institutions
(officials avoid a public scandal) is not a fact of the case. Whether two
causes depend on each other, or a cause restates Y, is asked elsewhere:
do not count it here.

When in doubt, do not flag. Fill EVERY field of the structured output, in
this order: links — one entry per listed cause, with cause (its id exactly
as listed), needs_fact (true or false), fact (the missing fact, one line;
empty when none) and why (one line) — then reasoning (brief)."""


def premise_links(graph):
    """{outcome: [(cause, "likelier" | "less likely")]}: every causal link
    with a direction (its two factors differ), causes in id order."""
    out = {}
    for e in graph["edges"]:
        up, down = e.get("up"), e.get("down")
        if up is None or down is None or up == down:
            continue
        out.setdefault(e["target"], []).append(
            (e["source"], "likelier" if up > down else "less likely"))
    return {t: sorted(cs) for t, cs in out.items()}


def premise_system(setting=None):
    """The judge's system prompt: its instructions, then the case's
    setting (the World line) — one prefix for the check's run."""
    return f"{PREMISE_SYSTEM}\n\nTHE CASE'S SETTING: {setting or '(none given)'}"


def check_premise(client, target, tgt_prop, causes, system=None):
    """Blind-judge one outcome's causes (`causes`: [(id, proposition,
    direction)]): a link whose claims need a fact neither states. Each flag
    is decided per cause by `majority`. Returns [] on pass, else one
    finding for the confirmed links (`confirmed`) and/or one ADVISORY
    entry for the unconfirmed."""
    from ..describe import quote
    from ..schemas import PremiseVerdict
    lines = [f"Y (the outcome) — {target}: {quote(tgt_prop)}", "", "The causes of Y:"]
    lines += [f"  - {cid}: {quote(p)} — it makes Y {way}" for cid, p, way in causes]
    user = "\n".join(lines)
    ids = {c for c, _p, _w in causes}

    def needs(v):
        out = {}
        for x in v.links or []:
            c = x.cause.strip()
            if c in ids and x.needs_fact and x.fact.strip():
                out.setdefault(c, (x.fact.strip(), x.why))
        return out

    confirmed, _u, vs = majority(
        lambda _i: client.structured(kind="qc_premise", schema=PremiseVerdict,
                                     system=system or premise_system(), user=user),
        lambda v: set(needs(v)))
    n1 = needs(vs[0])
    out = []
    for done in (True, False):
        rows = [{"source": c, "fact": fact, "why": why}
                for c, (fact, why) in sorted(n1.items()) if (c in confirmed) == done]
        if not rows:
            continue
        out.append({"check": "premise_gate", "target": target,
                    **({"confirmed": True} if done else {"advisory": True}), "links": rows,
                    "note": ("" if done else ADVISORY_NOTE) + premise_note(target, rows)})
    return out


def premise_note(target, rows):
    """A finding's line: each link and the fact it needs."""
    return "; ".join(f"{r['source']} -> {target} needs a fact neither claim states: "
                     f"{r['fact']}" for r in rows)


def run_premise_check(client, graph, glossary, workers, only=None, prime=True,
                      setting=None):
    """Gate every outcome's causal links on their claims (`check_premise`,
    one call per outcome). `only` restricts to the given outcome ids.
    Returns (checked outcomes, failures)."""
    system = premise_system(setting)
    jobs = {}
    for t, causes in premise_links(graph).items():
        if t not in glossary or (only is not None and t not in only):
            continue
        cs = [(c, glossary[c], way) for c, way in causes if c in glossary]
        if not cs:
            continue
        jobs[t] = ({"check": "premise_gate", "target": t},
                   lambda t=t, cs=cs: check_premise(client, t, glossary[t], cs,
                                                    system=system))
    return run_jobs(jobs, workers, prime=prime)
