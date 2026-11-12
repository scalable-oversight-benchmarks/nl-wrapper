"""The minimal-edit writers: a flipped or shifted link's clauses, a gate's,
a report's effect, and the regeneration of link, gate, part, credence and
report texts."""
import re

from .. import calibration as C
from .. import describe, reasons
from ..schemas import (
    EditedClauses,
)
from .prompts import EDIT_SYSTEM
from .recheck import run_recheck, said
from .state import UnitFailed


def _edit_clauses(st, what, user):
    """One minimal edit call; returns EditedClauses."""
    return st.client.structured(kind="review_edit", schema=EditedClauses,
                                system=EDIT_SYSTEM + f"\n\nWorld: {st.d.topic.world}",
                                user=user)


def _band_words(factor):
    dr, word = C.factor_to_phrase(factor)
    return f"{'RAISES' if dr == 'up' else 'LOWERS' if dr == 'down' else 'leaves'} the odds ({word})"


def off_band_words(clauses):
    """The band-word screen (qc band_words) on a minimal edit before it is
    taken: a retry line naming each clause that uses another band's
    reserved words, or None. `clauses`: [(name, text, odds factor)]. G2
    run, 2026-11-06: two shifted reports were committed saying "slightly"
    under a dramatic and a weak number, and the screen only flagged them
    after the last round."""
    bad = []
    for name, text, factor in clauses:
        own = C.factor_band(factor)
        words = list(dict.fromkeys(ph for ph, i in C.band_words(text) if i != own))
        if words:
            bad.append(f"{name} says {', '.join(repr(w) for w in words)}, a word of "
                       f"another strength; its strength is "
                       f"\"{C.factor_to_phrase(factor)[1]}\"")
    if not bad:
        return None
    return ("\n\nYour previous answer used the wrong strength words: " + "; ".join(bad)
            + ". Use the stated strength's own scale word.")


def _edit_with_retries(st, kind, user, accept, failure, tries=2):
    """The minimal-edit writers' one loop: ask for the edit, take it if
    `accept(out)` returns (result, None), else ask again with the line it
    returns appended (critique 2.3). `failure`: the UnitFailed message once
    the tries run out."""
    for _ in range(tries):
        result, again = accept(_edit_clauses(st, kind, user))
        if again is None:
            return result
        user += again
    raise UnitFailed(failure)


def _fix_relation(st, s, t, change, instruction, note, what):
    """Rewrite some words of the relation s->t to match its (new) numbers;
    `change` says what changed, `instruction` which words may."""
    d = st.d
    old = d.relations.get((s, t))
    parts = reasons.split_factor_relation(old or "")
    if not parts:
        raise UnitFailed(f"{s}->{t} has no relation text to fix")
    e = d.emap[(s, t)]
    user = (f"The account of how a cause acts on an outcome.\n"
            f"  cause: \"{d.glossary[s]}\"\n  outcome: \"{d.glossary[t]}\"\n"
            f"  if_true (\"Should the cause hold, …\"): {parts[0]}\n"
            f"  if_false (\"Should it not, …\"): {parts[1]}\n\n"
            f"{change} Now: if_true {_band_words(e['up'])}; "
            f"if_false {_band_words(e['down'])}.\n"
            + instruction
            + (f"\nAlso: {note}" if note else ""))

    def accept(out):
        text = reasons.assemble_factor_relation(out.if_true, out.if_false)
        if reasons.is_framed_relation(text) and all(
                4 <= len(c.split()) <= 40 for c in (out.if_true, out.if_false)):
            again = off_band_words([("if_true", out.if_true, e["up"]),
                                    ("if_false", out.if_false, e["down"])])
            if again:
                return None, again
            d.set_text(("reason", (s, t)), text)
            st.edited.add(("edge", (s, t)))
            return text, None
        return None, "\n\nYour previous answer was malformed: return two clauses of 8-30 words."
    return _edit_with_retries(st, "relation", user, accept,
                              f"the {what} fix of {s}->{t} failed validation")


def fix_relation_direction(st, s, t, note=None):
    """Rewrite only the direction words of the relation s->t to match its
    (new) numbers; the account is kept."""
    return _fix_relation(
        st, s, t, "The link's direction was reversed.",
        "INSTRUCTION: keep each clause's account; change only the words "
        "that say which way the odds of the outcome move, so each clause "
        "says the direction above (keep the strength word). Return if_true "
        "and if_false (without the 'Should …' openers).", note, "direction")


def fix_relation_strength(st, s, t, note=None):
    """Rewrite only the STRENGTH words of the relation s->t to match its
    (new) numbers; the account and the direction are kept. Used after a
    swap or a shift (D-63): a swap leaves each text saying the
    other's strength, and a shifted text's old band words pin a blind
    reading to the old number."""
    return _fix_relation(
        st, s, t, "The link's strength changed.",
        "INSTRUCTION: change ONLY the words of degree that say HOW STRONGLY "
        "the odds of the outcome move ('slightly', 'a little longer', "
        "'considerably', 'appreciably', 'mildly'), so each clause carries the "
        "strength above. Every other word stays exactly as written: the "
        "account, its direction, and every fact or quantity in it — 'no new "
        "money' stays 'no new money', never 'little new money'. Return "
        "if_true and if_false (without the 'Should …' openers).", note, "strength")


def fix_gate_direction(st, key, note=None):
    d = st.d
    gt = d.gate_texts.get(key)
    if not gt:
        return None
    g = d.gate_keys[key]
    user = (f"A gate's text: how a cause acts on an outcome WHILE THE GATE HOLDS.\n"
            f"  gate: \"{d.glossary[key[0]]}\"\n  cause: \"{d.glossary[key[1]]}\"\n"
            f"  outcome: \"{d.glossary[key[2]]}\"\n"
            f"  if_true: {gt['if_true']}\n  if_false: {gt['if_false']}\n\n"
            f"The controlled link's direction was reversed. Now, while the gate "
            f"holds: if_true {_band_words(g['up'])}; if_false {_band_words(g['down'])}.\n"
            "INSTRUCTION: keep each clause's account; change only the words that "
            "say which way the odds move. Return if_true and if_false."
            + (f"\nAlso: {note}" if note else ""))

    def accept(out):
        if not all(4 <= len(c.split()) <= 40 for c in (out.if_true, out.if_false)):
            return None, ("\n\nYour previous answer was malformed: return two clauses "
                          "of 8-30 words.")
        again = off_band_words([("if_true", out.if_true, g["up"]),
                                ("if_false", out.if_false, g["down"])])
        if again:
            return None, again
        d.set_text(("gate_text", key), {
            "if_true": reasons.unframed(out.if_true),
            "if_false": reasons.unframed(out.if_false),
            "text": reasons.assemble_gate_relation(
                describe.quote(d.glossary[key[1]]),
                out.if_true, out.if_false,
                gate_q=describe.quote(d.glossary[key[0]]))})
        st.edited.add(("edge", (key[0], key[2])))
        return d.gate_texts[key], None
    return _edit_with_retries(st, "gate", user, accept,
                              f"the direction fix of gate {key[0]} failed validation")


#: the words of a reason or an argument a bare effect sentence may not use:
#: the ones the writer is told are the ones `REASONING_RE` refuses (G9 REV-32)
REASONING_WORDS = ("since", "because", "as", "for", "though", "although", "whereas",
                   "given that", "so that")


_NO_REASON = ("no reason, explanation, cause, circumstance or argument, no "
              + ", ".join(f"'{w}'" for w in REASONING_WORDS[:-1])
              + f" or '{REASONING_WORDS[-1]}', and none of the observation's facts")


#: the effect sentence of a shifted report: its scale word and nothing
#: else # D-63
BARE_STRENGTH = ("The report's STRENGTH changed. Rewrite the clause as a bare statement "
                 "of how far the claim's odds move: the new strength's scale word and "
                 "nothing else — " + _NO_REASON + ". For example: \"the claim's odds rise "
                 "substantially\".")


#: the same, for a report whose number stays (`regen_report_effect`) or a
#: flipped report # D-63
BARE_CURRENT = ("Rewrite the clause as a bare statement of how far the claim's odds move "
                "at the strength stated above: its scale word and nothing else — "
                + _NO_REASON + ".")


REASONING_RE = re.compile(r"\b(" + "|".join(w.replace(" ", r"\s+") for w in REASONING_WORDS)
                          + r")\b", re.I)


def effect_retry(effect, want):
    """The retry line for an effect clause a minimal edit refused: its word
    count or its missing subject, never a bare "malformed" (G9 MSG-19)."""
    n = len(str(effect or "").split())
    if not 4 <= n <= 40:
        return (f"\n\nYour previous effect was {n} words: return {want} words, "
                "starting lowercase, with its own subject.")
    return (f"\n\nYour previous effect {reasons.effect_clause_problem(effect)}; "
            "keep its strength.")


def rewrite_effect(st, x, instruction, *, bare=False):
    """Rewrite only the "Given this, …" clause of x's report (its
    observation fixed). `bare`: the clause carries the strength and nothing
    else — a clause that gives a reason is refused and asked again."""
    d = st.d
    ev = d.evidence_texts.get(x)
    if not ev:
        raise UnitFailed(f"{x} has no report text")
    fac = (d.graph.get("evidence") or {})[x].get("factor") or d.graph["evidence"][x]["lr_plus"]
    user = (f"A report on file and what it does to its claim.\n"
            f"  claim: \"{d.glossary[x]}\"\n  observation: \"{ev['observation']}\"\n"
            f"  effect (\"Given this, …\"): {ev['effect']}\n\n"
            f"The report now {_band_words(fac)} of the claim.\n"
            f"INSTRUCTION: {instruction} Return only `effect` "
            f"({'4-12' if bare else '8-30'} words, "
            "starting lowercase, with its own subject; not starting with 'given').")

    def accept(out):
        n = len(out.effect.split())
        if bare and REASONING_RE.search(out.effect):
            return None, ("\n\nYour previous answer gave a reason or an argument: return "
                          "only how far the claim's odds move, with the scale word.")
        if 4 <= n <= 40 and not reasons.effect_clause_problem(out.effect):
            again = off_band_words([("effect", out.effect, fac)])
            if again:
                return None, again
            new = dict(ev, effect=reasons.effect_clause(out.effect))
            new["text"] = reasons.assemble_evidence(new["observation"], new["effect"])
            d.set_text(("evidence", x), new)
            st.edited.add(("evidence", x))
            return new, None
        return None, effect_retry(out.effect, "4-12" if bare else "8-30")
    return _edit_with_retries(st, "effect", user, accept,
                              f"the effect clause of {x} failed validation",
                              tries=3 if bare else 2)


#: the review's text regenerations show the writer the text being fixed
#: (P15, D-119), after a claim rewrite too (`claim_cascade` fits each text
#: to the new wording, D-202) — except after a replaced fact, whose texts
#: are written anew


#: the first line of the note for a text the REVIEWER asked to have
#: rewritten (a link's account, a gate's text, a part's text, a
#: starting-credence text): the writer is shown the text as it stands, and
#: until 2026-11-12 nothing told it to keep the rest (the user's fixes in
#: the findings audit were deletions of a few words; the review wrote each
#: text anew) # D-208
SMALLEST = ("- make the smallest change that mends this: keep your previous text word for "
            "word and change only the words that carry the fault. Write the whole text "
            "anew only where the whole of it is at fault")


def regen_relations(st, keys, note, *, show_previous=True):
    d = st.d
    by_claim = {}
    for k in keys:
        by_claim.setdefault(d.narr[k], set()).add(k)
    for cid, ks in by_claim.items():
        prev = ({k: d.relations[k] for k in ks if d.relations.get(k)}
                if show_previous else None)
        got = d.write_relations(cid, ks, feedback=note, previous=prev,
                                desc=f"review relation regen for {cid}")
        ok = d.framed(got, "review relation regen")
        missing = ks - set(ok)
        if missing:
            raise UnitFailed("relation text not written: "
                             + ", ".join(f"{s}->{t}" for s, t in sorted(missing)))
        for k, v in ok.items():
            d.set_text(("reason", k), v)
        st.edited |= {("edge", k) for k in ks}
        st._unit_links |= set(ks)


def regen_gate(st, key, note, *, show_previous=True):
    d = st.d
    prev = d.gate_texts.get(key) if show_previous else None
    got = reasons.claim_gate_texts(st.client, d.graph, key[0], d.glossary,
                                   d.topic, feedback=note, only={key},
                                   relations=d.relations,
                                   previous={key: prev} if prev else None)
    if key not in got:
        raise UnitFailed(f"gate text of {key[0]} not written")
    d.set_text(("gate_text", key), got[key])
    st.edited.add(("edge", (key[0], key[2])))


def regen_parts(st, whole, keys, note, *, show_previous=True):
    d = st.d
    prev = ({k: d.constituent_texts[k] for k in keys if d.constituent_texts.get(k)}
            if show_previous else None)
    got = reasons.whole_constituent_texts(st.client, d.graph, whole,
                                          d.glossary, d.topic, feedback=note, only=set(keys),
                                          previous=prev)
    missing = set(keys) - set(got)
    if missing:
        raise UnitFailed("part text not written: " + ", ".join(f"{s}->{t}" for s, t in missing))
    for k, v in got.items():
        d.set_text(("part", k), v)
    st.edited |= {("edge", k) for k in keys}


def regen_credence(st, x, note, *, show_previous=True):
    d = st.d
    other = [b for nid, b in d.blurbs.items() if nid != x]
    got = reasons.claim_blurb(st.client, d.graph, x, d.glossary, d.topic,
                              internal=reasons.internal_ids(d.graph), used=other,
                              feedback=note,
                              previous=d.blurbs.get(x) if show_previous else None)
    if x not in got:
        raise UnitFailed(f"starting-credence text of {x} not written")
    d.set_text(("blurb", x), got[x])
    st.edited.add(("node", x))


def regen_observation(st, x, note):
    d = st.d
    got = reasons.claim_evidence(st.client, d.graph, x, d.glossary,
                                 d.topic, used=d.used_reports(exclude={x}), feedback=note,
                                 names=d.register_names(),
                                 previous=d.evidence_texts.get(x) or None)
    if x not in got:
        raise UnitFailed(f"report of {x} not written")
    d.set_text(("evidence", x), got[x])
    st.edited.add(("evidence", x))


def report_passes_observation(st, x, rewrite):
    """A report the review wrote or fitted (D-155): the observation check
    (it restates or denies its claim, bears on another claim once its own
    is settled, or presupposes one) judges it before the unit is kept.
    A flag gets ONE rewrite with the check's own lines (`rewrite(lines)`);
    a flag left, or no verdict, fails the unit. nested-1008: the review's
    new report on n11 read the statute its claim states, and only the
    sweep, which never repairs, caught it."""
    lines, found, err = run_recheck(st, "observation", x)
    if found and not err:
        rewrite("\n".join(lines))
        lines, found, err = run_recheck(st, "observation", x)
    if err or found:
        raise UnitFailed(f"the rewritten report of {x} fails the observation check"
                         + (": no verdict" if err else ": " + " ".join(
                             (" ".join(lines) or found[0].get("note", "")).split())[:300]))


def report_reads_at_its_number(st, x, rewritten=False):
    """After a report's strength sentence was rewritten bare — its number
    kept, or moved by a `shift_report` — does the report read at its
    number? Once the sentence carries strength only, the observation
    decides the reading (the band-word test), so a report that
    reads elsewhere needs its number moved: the unit fails, and the reading
    is kept for the `shift_report` that takes the finding over
    (`alternative_units`). `rewritten`: the review wrote a NEW report
    (`regen_observation`, D-188): a miss is its writer's to answer, so the
    failure carries the check's reading as `feedback` (one more attempt)."""
    lines, found, err = run_recheck(st, "evidence", x)
    if err:
        raise UnitFailed(f"the report check of {x} gave no verdict")
    miss = next((f for f in found if f.get("kind") == "magnitude"), None)
    if miss is not None:
        st.report_readings[x] = miss.get("graded_factor")
        raise UnitFailed(
            f"the report of {x} reads at {miss.get('graded_factor')}x, not its "
            f"number {miss.get('gold_factor')}x: its number must move to "
            f"the step it reads at",
            feedback=f"the new report of {x} does not read at its strength: "
                     f"{said(lines, [miss])}" if rewritten else None)


def fit_report_to_claim(st, x, instruction):
    """A MINIMAL edit of x's report after its claim was reworded (D-66):
    the source (record, test or witness) and what it observed are kept; only
    the words that no longer fit the claim, or that the report check names,
    change. `regen_observation` (the reviewer's own action) still writes a
    new report."""
    d = st.d
    ev = d.evidence_texts.get(x)
    if not ev:
        raise UnitFailed(f"{x} has no report text")
    fac = (d.graph.get("evidence") or {})[x].get("factor") or d.graph["evidence"][x]["lr_plus"]
    user = (f"A report on file and what it does to its claim. The claim was just "
            f"reworded.\n  claim (as it now stands): \"{d.glossary[x]}\"\n"
            f"  observation: \"{ev['observation']}\"\n"
            f"  effect (\"Given this, …\"): {ev['effect']}\n\n"
            f"The report {_band_words(fac)} of the claim.\n"
            f"INSTRUCTION: {instruction}\nKeep the report's source (the record, test "
            "or witness) and what it observed; change only the words that no longer "
            "fit the claim as it now stands, or that the check above names: what the "
            "observation shows that only the claim's earlier wording stated goes, and "
            "where the claim now states something the observation does not show, the "
            "same record shows that too. Never bring in a new source or record. Return "
            "`observation` (the same record's observation) and `effect` (8-30 words, "
            "starting lowercase, with its own subject; not starting with 'given').")

    def accept(out):
        n = len(out.effect.split())
        if (out.observation.strip() and 4 <= n <= 40
                and not reasons.effect_clause_problem(out.effect)):
            again = off_band_words([("effect", out.effect, fac)])
            if again:
                return None, again
            new = dict(ev, observation=out.observation.strip(),
                       effect=reasons.effect_clause(out.effect))
            new["text"] = reasons.assemble_evidence(new["observation"], new["effect"])
            d.set_text(("evidence", x), new)
            st.edited.add(("evidence", x))
            return new, None
        if not out.observation.strip():
            return None, ("\n\nYour previous answer had no observation: return the "
                          "same record's observation and the effect.")
        return None, effect_retry(out.effect, "8-30")
    return _edit_with_retries(st, "report", user, accept,
                              f"the report of {x} could not be fitted to its reworded claim")
