"""The checks of link accounts: the mechanism check (an account is about its
two claims as stated and gives a way the cause brings the outcome about),
link consistency (one outcome's accounts read together), and the cause
order (an outcome's causes ranked by the claims against their links).

- The mechanism check (D-21): the edge check reads an account for its
  strength, blind; this one asks whether it is about its two claims as
  stated and gives a way the cause acts. One call per account.
- Link consistency (D-22): two accounts of one outcome can each pass and
  still take opposite views of one unstated fact. One call per outcome
  with two or more written accounts; a conflicting pair rewrites both.
- The cause order (D-23): the numbers fix how strongly each cause moves
  its outcome, and the claims imply a strength of their own. An absolute
  strength is no fair question (context legitimately changes it); a
  COMPARISON of two causes of one outcome is. Every outcome whose
  strongest and weakest links are at least CAUSE_ORDER_GAP bands apart is
  a candidate, and every pair of its causes that far apart is asked. A
  judge that ranks the numerically weaker cause clearly stronger is an
  inversion: recorded for the whole-case review, never repaired.
"""

from .. import calibration as C
from ..util import pmap as _pmap
from .geometry import cause_order_pairs, link_consistency_targets, link_strength_band
from .judge import majority, run_guarded

MECHANISM_SYSTEM = """\
You are checking one LINK ACCOUNT from a fictional case file: a cause
claim X, an outcome claim Y, and the case's two-clause account of how X
acts on Y (what happens to Y's odds should X hold, and should it not). THE
CASE'S CLAIMS, after these instructions, are listed for context. Arrows run
from cause to effect.

Answer three questions: the first two judge only whether the account is
about the two claims AS STATED, the third whether it stays inside the
case's setting.

1. NEARBY VERSION. Does the account work on a fact NEAR one of the claims
   instead of the claim itself — a different object, class of thing,
   party, place or step from the one the claim states (the claim is about
   cargo insurance, the account about pier shore risks; the claim is about
   releasing a lien, the account about the decision to lend; the claim is
   about the master's family, the account about the owners' families)?
   Rewording is not a nearby version: only a change in WHAT it is about.

2. MISSING MECHANISM. Does the account give no way X as stated brings Y
   about (or holds it off) — it asserts that X pushes Y with no process; or
   its process explains only part of Y (Y says the wife bought the stores
   in the market, and the account explains only why they were charged to
   the ship); or it rests on a fact no claim of the case states and a
   reader could not take for granted? A weak but real process is NOT
   missing, nor is one the case's world makes ordinary.

3. AGAINST THE SETTING. Does either half of the account — what follows
   should X hold, or should it not — contradict THE CASE'S SETTING, given
   after these instructions: it relies on something the setting says is
   not so (the setting has an inquiry sitting on the loss, and one half
   says nobody has cause to look into it)? Both halves happen inside the
   setting.

When in doubt, do not flag. Fill every field: reasoning (brief); nearby
(true/false); nearby_why (one line, empty when false); missing
(true/false); missing_why (one line, empty when false); setting
(true/false); setting_why (one line, empty when false)."""


def mechanism_case_system(glossary, setting=None):
    """The mechanism judge's system prompt: its instructions, the case's
    setting (the World line), then every claim of the case — one prefix
    per sweep."""
    from ..describe import quote
    return "\n".join([MECHANISM_SYSTEM, "",
                      f"THE CASE'S SETTING: {setting or '(none given)'}", "",
                      "THE CASE'S CLAIMS:",
                      *[f"  - {nid}: {quote(p)}" for nid, p in glossary.items()]])


def check_mechanism(client, s, t, src_prop, tgt_prop, relation, system=None):
    """Blind-judge one link account (`relation`, the s -> t two-clause
    text) against its claims as stated: a NEARBY version of one of them, or
    a MISSING mechanism. Each flag is decided by `majority`. Returns None on
    pass, else one finding (kind "nearby" or "missing"; both ride on it)."""
    from ..describe import quote
    from ..schemas import MechanismVerdict
    user = (f"X — {s}: {quote(src_prop)}\nY — {t}: {quote(tgt_prop)}\n\n"
            f"THE ACCOUNT: {relation}")
    system = system or MECHANISM_SYSTEM

    def said(v):
        """{kind: (raised, why)} of one judgment, field by field."""
        return {"nearby": (v.nearby, v.nearby_why), "missing": (v.missing, v.missing_why),
                "setting": (v.setting, v.setting_why)}

    def flags(v):
        return {k for k, (raised, _w) in said(v).items() if raised}
    confirmed, _u, vs = majority(
        lambda _i: client.structured(kind="qc_mechanism", schema=MechanismVerdict,
                                     system=system, user=user), flags)
    first = flags(vs[0])
    if not first:
        return None
    on = confirmed or first

    def why(k):
        return next((said(v)[k][1].strip() for v in vs
                     if said(v)[k][0] and said(v)[k][1].strip()), "")
    out = {"check": "mechanism_gate", "source": s, "target": t,
           "kind": next(k for k in ("nearby", "missing", "setting") if k in on),
           "relation": relation, **{k: k in on for k in ("nearby", "missing", "setting")}}
    for k in ("nearby", "missing", "setting"):
        if out[k]:
            out[f"{k}_why"] = why(k)
    out["note"] = "; ".join(x for x in (out.get("nearby_why"), out.get("missing_why"),
                                       out.get("setting_why")) if x)
    if not confirmed:
        return {**out, "advisory": True,
                "note": f"flag NOT confirmed ({out['note']}) — advisory only"}
    return {**out, "confirmed": True}


def run_mechanism_check(client, glossary, relations, workers, only=None,
                       prime=True, setting=None):
    """Judge every written link account (`relations` {(s, t): text}) whose
    two claims are written — `check_mechanism`, one system prompt for the
    sweep. `only` restricts to the given (s, t) keys. Returns (checked
    keys, failures)."""
    system = mechanism_case_system(glossary, setting)
    jobs = {}
    for (s, t), text in relations.items():
        if s not in glossary or t not in glossary or not text:
            continue
        if only is not None and (s, t) not in only:
            continue
        jobs[(s, t)] = (lambda s=s, t=t, text=text: run_guarded(
            {"check": "mechanism_gate", "source": s, "target": t},
            lambda: check_mechanism(client, s, t, glossary[s], glossary[t],
                                    text, system=system)))
    res = _pmap(jobs, workers, prime=prime)
    return list(jobs), [f for f in res.values() if f]


LINK_CONSISTENCY_SYSTEM = """\
You will be given an outcome claim Y from a fictional case file, the
claims the case puts forward as its causes, and the case's account of how
each cause acts on Y. Each account is meant to stand on its own. Assume
this world runs under the same physical, causal, and statistical
regularities as the real world.

Look for a pair of accounts that ASSUME OPPOSITE THINGS about the same
unstated fact — something no listed claim states, which one account takes
to be so and the other takes not to be (one has the shop's stock already
sold, the other has it still on the shelves). Two causes pushing Y in
opposite directions is NOT a conflict, and neither is two accounts
describing different processes: only one unstated fact taken both ways
counts.

Return conflicts: one entry per conflicting pair — a and b (the two
causes' ids exactly as listed), fact (the unstated fact, one line) and
note (one line). Empty when the accounts agree. Brief reasoning first."""


def check_link_consistency(client, target, tgt_prop, causes, accounts):
    """Judge one outcome's link accounts together (`causes`: {id:
    proposition}, `accounts`: {id: relation text}): a pair that assumes
    opposite things about one unstated fact is a finding, decided per pair
    by `majority`. Returns [] on pass, else failures: one confirmed entry
    and/or one advisory entry, each listing its conflicts."""
    from ..describe import quote
    from ..schemas import LinkConsistencyVerdict
    lines = [f"Y (the outcome): {quote(tgt_prop)}", "", "Its causes and the "
             "case's account of each:"]
    for cid in sorted(accounts):
        lines += [f"  - {cid}: {quote(causes.get(cid, ''))}",
                  f"    account: \"{accounts[cid]}\""]
    user = "\n".join(lines)

    def conflicts(v):
        out = {}
        for x in v.conflicts or []:
            a, b = x.a.strip(), x.b.strip()
            if a in accounts and b in accounts and a != b:
                out.setdefault(tuple(sorted((a, b))), (x.fact.strip(), x.note))
        return out

    confirmed, _u, vs = majority(
        lambda _i: client.structured(kind="qc_link_consistency",
                                     schema=LinkConsistencyVerdict,
                                     system=LINK_CONSISTENCY_SYSTEM, user=user),
        lambda v: set(conflicts(v)))
    c1 = conflicts(vs[0])
    if not c1:
        return []
    out = []
    for done in (True, False):
        got = {k: v for k, v in c1.items() if (k in confirmed) == done}
        if not got:
            continue
        tag = "" if done else "NOT confirmed — advisory only: "
        out.append({"check": "link_consistency_gate", "target": target,
                    **({"confirmed": True} if done else {"advisory": True}),
                    "conflicts": [{"pair": list(k), "fact": f, "note": n}
                                  for k, (f, n) in sorted(got.items())],
                    "note": tag + "; ".join(f"{a} -> {target} and {b} -> {target} "
                                            f"assume opposite things about: {f}"
                                            for (a, b), (f, _n) in sorted(got.items()))})
    return out


def run_link_consistency_check(client, graph, glossary, relations, workers,
                              only=None, prime=True):
    """Gate every outcome with two or more written link accounts
    (`check_link_consistency`). Returns (checked outcomes, failures)."""
    jobs = {}
    for t, ss in link_consistency_targets(graph, relations).items():
        if t not in glossary or (only is not None and t not in only):
            continue
        causes = {s: glossary.get(s, "") for s in ss}
        accounts = {s: relations[(s, t)] for s in ss}
        jobs[t] = (lambda t=t, causes=causes, accounts=accounts: run_guarded(
            {"check": "link_consistency_gate", "target": t},
            lambda: check_link_consistency(client, t, glossary[t], causes,
                                           accounts)))
    res = _pmap(jobs, workers, prime=prime)
    fails = []
    for r in res.values():
        fails += r if isinstance(r, list) else ([r] if r else [])
    return list(jobs), fails


CAUSE_ORDER_SYSTEM = """\
You will be given an outcome claim Y from a fictional case file and the
claims the case puts forward as CAUSES of it, each acting on Y on its own.
Assume this world runs under the same physical, causal, and statistical
regularities as the real world.

For each listed PAIR of causes, judge from the claims alone which would
move the odds of Y more, comparing that cause turning out TRUE with it
turning out FALSE. A cause moves Y a lot when, as stated, it nearly
brings Y about or nearly rules it out; a little when it is one minor
condition among many that Y needs. Direction does not matter: a strong
inhibitor moves Y as much as a strong promoter. Judge each cause on what
its own claim states — not on what it would suggest about the other
causes, and not on how vividly it is written.

Answer "first", "second", or "comparable" — and "comparable" whenever
the difference is not clear. Fill EVERY field of the structured output:
reasoning (brief) and pairs — one entry per listed pair, with first and
second exactly as listed, stronger ("first", "second" or "comparable"),
and why (one line)."""


def check_cause_order(client, target, tgt_prop, causes, pairs, bands=None):
    """Blind-judge the order of one outcome's causes (`causes`: {id:
    proposition}) on the listed `pairs` [(a, b, numerically stronger)].
    A pair the judge ranks the other way round — the numerically weaker
    cause clearly stronger — is an inversion, decided per pair by
    `majority`. Every entry is ADVISORY (recorded for the whole-case
    review, never repaired); a confirmed one also says `confirmed`.
    Returns [] on pass, else one entry for the confirmed inversions and/or
    one for the unconfirmed."""
    from ..describe import quote
    from ..schemas import CauseOrderVerdict
    bands = bands or {}
    lines = [f"Y (the outcome): {quote(tgt_prop)}", "", "The causes of Y:"]
    lines += [f"  - {cid}: {quote(p)}" for cid, p in sorted(causes.items())]
    lines += ["", "The pairs to judge:"]
    lines += [f"  - first {a}, second {b}" for a, b, _s in pairs]
    user = "\n".join(lines)
    gold = {(a, b): s for a, b, s in pairs}

    def inversions(v):
        out = {}
        for x in v.pairs or []:
            k = (x.first.strip(), x.second.strip())
            if k not in gold:
                continue
            said = {"first": k[0], "second": k[1]}.get(x.stronger.strip().lower())
            if said and said != gold[k]:
                out[k] = x.why
        return out

    confirmed, _u, vs = majority(
        lambda _i: client.structured(kind="qc_cause_order",
                                     schema=CauseOrderVerdict,
                                     system=CAUSE_ORDER_SYSTEM, user=user),
        lambda v: set(inversions(v)))
    inv1 = inversions(vs[0])
    if not inv1:
        return []
    out = []
    for done in (True, False):
        inv = {k: w for k, w in inv1.items() if (k in confirmed) == done}
        if not inv:
            continue
        rows = []
        for (a, b), why in sorted(inv.items()):
            strong = gold[(a, b)]
            weak = b if strong == a else a
            rows.append({"weaker": weak, "stronger": strong, "why": why,
                         "weaker_band": C.FACTOR_BINS[bands[weak]][2]
                         if weak in bands else "",
                         "stronger_band": C.FACTOR_BINS[bands[strong]][2]
                         if strong in bands else ""})
        tag = ("advisory (for the whole-case review): " if done else
               "NOT confirmed — advisory only: ")
        out.append({"check": "cause_order_gate", "target": target,
                    "advisory": True, **({"confirmed": True} if done else {}),
                    "inversions": rows,
                    "note": tag + "; ".join(
                        f"{r['weaker']} ({r['weaker_band']}) read as moving "
                        f"{target} more than {r['stronger']} "
                        f"({r['stronger_band']}): {r['why']}" for r in rows)})
    return out


def run_cause_order_check(client, graph, glossary, workers, only=None,
                         prime=True):
    """Gate the cause order of every outcome with a pair of causes whose
    links differ by at least CAUSE_ORDER_GAP bands (`check_cause_order`).
    `only` restricts to the given outcome ids. Returns (checked outcomes,
    failures)."""
    bands = {}
    for e in graph["edges"]:
        b = link_strength_band(e)
        if b is not None:
            bands.setdefault(e["target"], {})[e["source"]] = b
    jobs = {}
    for t, pairs in cause_order_pairs(graph).items():
        if t not in glossary or (only is not None and t not in only):
            continue
        ids = {x for a, b, _s in pairs for x in (a, b)}
        if not all(x in glossary for x in ids):
            continue
        causes = {x: glossary[x] for x in bands.get(t, {}) if x in glossary}
        jobs[t] = (lambda t=t, pairs=pairs, causes=causes: run_guarded(
            {"check": "cause_order_gate", "target": t},
            lambda: check_cause_order(client, t, glossary[t], causes, pairs,
                                      bands=bands.get(t, {}))))
    res = _pmap(jobs, workers, prime=prime)
    fails = []
    for r in res.values():          # a list of failures, or a gate_error dict
        fails += r if isinstance(r, list) else ([r] if r else [])
    return list(jobs), fails
