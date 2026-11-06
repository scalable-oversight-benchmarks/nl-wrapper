"""From findings to a replan: which slots change for which finding
(`assign_changes`), the per-slot history and the lessons of rejected
replans, and the feedback the replan call reads."""

from ..util import natural_key
from . import slots
from .findings import (
    argument_slot,
    carrier_slot,
    def_items,
    def_line,
    gate_pair,
    link_line,
    pair_line,
)
from .plan import plan_lines, strand_slots

#: how many replans may change a slot for one pair before it is left as a
#: plan note # D-13
PAIR_TRIES = 3


#: a slot KEPT while it sits in at least this many of a check's pairs is a
#: hub: every slot changed for one of its pairs is warned off its subject
HUB_PAIRS = 3


#: the `tried` key of the hypothesis's definition: its parts are replanned
#: for it at most PAIR_TRIES times, then it is left as a plan note
DEF_TRIED = ("def", "hypothesis")


def _finding_keys(findings):
    """{key: line} for every finding — a pair by its two slots, an audit
    finding by what it names — the identity the history and the per-pair
    tries are kept under."""
    out = {}
    for (a, b), f in findings["pairs"].items():
        out[("pair", a, b)] = f
    for x in findings["argumentative"]:
        out[("arg", x.strand, x.entry)] = x
    for x in findings["one_object"]:
        out[("obj", x.where)] = x
    for x in findings["cross_refs"]:
        out[("xref", x.where, x.other)] = x
    for x in findings.get("broken_links") or []:
        kind = "borrow" if getattr(x, "kind", "") == "borrowed" else "link"
        out[(kind, x.where, x.other)] = x
    for k, x in def_items(findings):
        out[k] = x
    return out


def assign_changes(findings, sk, plan, tried=None):
    """Each finding of a slot check assigned to the ONE slot a replan may
    change for it. Returns {"by_slot": {slot: [lines]}, "pairs": {pair key:
    slot}, "exhausted": [pair keys], "hubs": {slot: {hub: pairs}}}.

    A pair goes to the slot the judgments put its CARRIER in
    (`carrier_slot`) — the words that make the link — every check afresh,
    so a link still carried by the slot rewritten for it goes back to that
    slot. Only pairs whose votes split (or are missing) are COVERED:
    repeatedly the slot already being changed, else the one in the most of
    them, takes all it sits in; ties go to a slot flagged in its own call,
    then the slot fewer slots depend on, then the later id. A pair a slot
    was changed for PAIR_TRIES times (`tried` {pair key: [slots changed]})
    is EXHAUSTED — no longer replanned, a plan note for its claims. A slot
    KEPT while in HUB_PAIRS or more pairs is a hub: `hubs` names it under
    each slot changed for one of its pairs. An argumentative entry goes to
    its slot (`argument_slot`), a cross-reference to the pointing slot.
    Each pair's line says its attempt: the first changes only the words
    quoted as carrying the link; a later one may change the subject.
    `edit`: the slots whose every finding is a link on its first attempt
    with the words carrying it in that slot — edited in place (passage
    edits), never rewritten whole."""
    hyp, ctx, tried = sk["hyp"], sk["contexts"], tried or {}
    own = findings.get("flagged_in") or set()
    by_slot, chosen, exhausted = {}, {}, []
    edit_ok = {}           # slot -> every finding so far is a first-attempt link here

    def below(n):
        return len(ctx.get(n, ([], [], []))[1])
    split = []
    for (a, b), f in findings["pairs"].items():
        key = ("pair", a, b)
        if len(tried.get(key, [])) >= PAIR_TRIES:
            exhausted.append(key)
        elif (c := carrier_slot(f, (a, b), hyp,
                                (gate_pair(sk, a, b) or (None,))[0])) is not None:
            chosen[key] = c
        else:
            split.append(key)
    _cover(split, chosen, own, below)
    for key, pick in chosen.items():
        by_slot.setdefault(pick, []).append(
            _pair_attempt_line(sk, key, pick, findings["pairs"][key[1:]], tried, edit_ok))
    for x in findings["argumentative"]:
        slot = argument_slot(x, sk, plan)
        if slot is not None:
            by_slot.setdefault(slot, []).append(
                f"[{x.strand}] {x.entry!r} is argumentative: {x.note}")
            edit_ok[slot] = False
    for x in findings["cross_refs"]:
        by_slot.setdefault(x.where, []).append(
            f"{x.where} points at {x.other}, which the sketch does not link "
            f"to it: {x.note}")
        edit_ok[x.where] = False
    for x in findings.get("broken_links") or []:
        by_slot.setdefault(x.where, []).append(link_line(sk, x))
        edit_ok[x.where] = False
    # the hypothesis's definition: its parts are rewritten TOGETHER for any
    # finding on it (one part rewritten alone opens a loophole with the rest;
    # the hypothesis itself is fixed), until DEF_TRIES replans have tried
    defs = def_items(findings)
    if defs and len(tried.get(DEF_TRIED, [])) < PAIR_TRIES:
        for n in slots.hyp_definition(sk)[1]:
            by_slot.setdefault(n, []).extend(def_line(sk, x) for _k, x in defs)
            edit_ok[n] = False
        chosen_def = list(slots.hyp_definition(sk)[1])
    else:
        chosen_def = []
        if defs:
            exhausted.append(DEF_TRIED)
    sits = {}
    for a, b in findings["pairs"]:
        for n in (a, b):
            sits[n] = sits.get(n, 0) + 1
    hubs = {}
    for key, pick in chosen.items():
        for h in key[1:]:
            if (h not in (pick, hyp) and h not in by_slot
                    and sits[h] >= HUB_PAIRS):
                hubs.setdefault(pick, {})[h] = sits[h]
    return {"by_slot": by_slot, "pairs": chosen, "exhausted": exhausted,
            "hubs": hubs, "edit": {n for n, ok in edit_ok.items() if ok and n in by_slot},
            "definition": chosen_def}


def _cover(split, chosen, own, below):
    """Assign the pairs whose votes split: repeatedly the slot already being
    changed, else the one in the most of them, takes all it sits in; ties go
    to a slot flagged in its own call, then the slot fewer slots depend on,
    then the later id."""
    while split:
        count = {}
        for key in split:
            for n in key[1:]:
                count[n] = count.get(n, 0) + 1
        busy = set(chosen.values())
        pick = min(count, key=lambda n: (n not in busy, -count[n], n not in own,
                                         below(n), -natural_key(n)[0]))
        for key in [k for k in split if pick in k[1:]]:
            chosen[key] = pick
            split.remove(key)


def _pair_attempt_line(sk, key, pick, f, tried, edit_ok):
    """One pair's replan line for the slot `pick` that changes for it, with
    its attempt: the FIRST changes only the words carrying the link (when
    they are in this slot), a later one may change the subject — the claim
    phase's passage edit, escalated by the same per-pair count. Records in
    `edit_ok` whether the slot can still be edited in place."""
    a, b = key[1:]
    if pick in (f.get("carriers") or {}):
        # quote the words a judgment found in the slot that changes
        f = {**f, "carrier": f["carriers"][pick], "carrier_in": pick}
    done = tried.get(key, [])
    tries = f" — attempt {len(done) + 1} of {PAIR_TRIES}: "
    edit_ok[pick] = edit_ok.get(pick, True) and not done and f.get("carrier_in") == pick
    if not done:
        again = tries + ("change only the words quoted as carrying it, "
                         "keeping this entry's subject"
                         if f.get("carrier_in") == pick else
                         "the words carrying it are not in this entry: "
                         "write it so it carries no such link")
    else:
        again = tries + ("this slot was rewritten for this pair before and "
                         "still carries the link" if pick == done[-1] else
                         "the other slot was rewritten for this pair "
                         "before; the link is now carried here") + (
            "; you may change this entry's subject")
    return pair_line(sk, a, b, f) + again


def _why(sk, key, f, n):
    """Why a finding cost slot `n` its entry, in a few words — what the
    history shows (the full requirement is in the slot's line)."""
    def name(x):
        return "the hypothesis" if x == sk["hyp"] else x
    if key[0] == "pair":
        other = key[2] if n == key[1] else key[1]
        return f"read as linked to {name(other)}: {_clip(f.get('inference', ''))}"
    if key[0] == "link":
        return f"its link with {name(key[2])} did not hold: {_clip(f.note)}"
    if key[0] == "borrow":
        return f"it took {name(key[2])}'s fact for granted: {_clip(f.note)}"
    if key[0] == "xref":
        return f"pointed at {name(key[2])}: {_clip(f.note)}"
    if key[0] == "obj":
        return f"its strand read as one object: {_clip(f.note)}"
    if key[0] in ("def", "defo"):
        return f"the hypothesis's definition did not fit: {_clip(f['note'])}"
    return f"argumentative: {_clip(f.note)}"


def _clip(s, n=160):
    """`s` cut at a word boundary to about `n` characters."""
    s = " ".join(str(s or "").split())
    return s if len(s) <= n else s[:n].rsplit(" ", 1)[0] + " …"


#: the screening tag: a slot that holds this one as a cause and passes its
#: check now — rewriting a cause it rests on is how it starts to leak # D-13
CLEAN_TAG = "clean now — it rests on yours: keep what yours says that it rests on"


def _links_line(sk, plan, n, rewritten, clean=frozenset()):
    """The entries `n` is linked to, by kind and direction, as they stand:
    a linked slot this same replan rewrites is named, not quoted (its entry
    is about to change); one that holds `n` as a cause (an effect, or a
    whole it is a part of) and is in `clean` — it passes its check now —
    carries CLEAN_TAG."""
    hyp, par, ch, off = sk["hyp"], sk["parents"], sk["children"], sk.get("off", set())
    ent = slots.entries_of(plan)

    def show(xs, below=False):
        out = []
        for x in sorted(xs, key=natural_key):
            tag = (f"; {CLEAN_TAG}" if below and x in clean
                   and x not in rewritten else "")
            if x == hyp:
                out.append(f"the hypothesis ({tag[2:]})" if tag else "the hypothesis")
            elif x in rewritten:
                out.append(f"{x} (also being rewritten)")
            else:
                out.append(f"{x} ({ent.get(x, '')!r}{tag})")
        return "; ".join(out)
    parts = set(sk["defs"].get(n, ("", []))[1])
    wholes = {w for w, (_o, ps) in sk["defs"].items() if n in ps}
    gate_of = {(s, t) for (s, t), ucs in sk["gated"].items() if n in ucs}
    gated_in = {g for (_s, t), ucs in sk["gated"].items() if t == n for g in ucs}
    causes = set(par.get(n, ())) - parts - gated_in
    effects = set(ch.get(n, ())) - wholes - {t for _s, t in gate_of}
    bits = []
    if parts:
        bits.append(f"made of its parts {show(parts)}")
    if wholes:
        bits.append(f"a part of {show(wholes, True)}")
    for s, tt in sorted(gate_of):
        bits.append(f"gates the link {s} -> {tt}: {show([s, tt])}")
    if causes - {c for c in causes if (c, n) in off}:
        bits.append(f"brought about by {show({c for c in causes if (c, n) not in off})}")
    if {c for c in causes if (c, n) in off}:
        bits.append(f"held off by {show({c for c in causes if (c, n) in off})}")
    if {e for e in effects if (n, e) not in off}:
        bits.append(f"brings about {show({e for e in effects if (n, e) not in off}, True)}")
    if {e for e in effects if (n, e) in off}:
        bits.append(f"holds off {show({e for e in effects if (n, e) in off}, True)}")
    if gated_in:
        bits.append(f"its link from a cause is gated by {show(gated_in)}")
    return "    its links: " + "; ".join(bits) if bits else ""


def remember(history, findings, sk, plan, rnd):
    """Add this check's findings to every slot they name: {slot: [{"round",
    "key", "line", "entry"}]} — the entry as it stood when found, so a later
    rewrite of the slot sees what wording failed."""
    ent = slots.entries_of(plan)
    keyed = _finding_keys(findings)
    members = {s["label"]: s["slots"] for s in sk["strands"] + sk["gates"]}
    for key, f in keyed.items():
        if key[0] == "pair":
            names, line = key[1:], pair_line(sk, key[1], key[2], f)
        elif key[0] == "arg":
            names = members.get(key[1], [key[1]])
            line = f"[{key[1]}] {key[2]!r} is argumentative: {f.note}"
        elif key[0] == "obj":
            names = members.get(key[1], [])
            line = f"[{key[1]}] reads as successive states of one object: {f.note}"
        elif key[0] in ("link", "borrow"):
            names, line = [key[1]], link_line(sk, f)
        elif key[0] in ("def", "defo"):
            # every part is rewritten for it, so every part remembers it
            names, line = list(slots.hyp_definition(sk)[1]), def_line(sk, f)
        else:
            names = [key[1]]
            line = (f"{key[1]} points at {key[2]}, which the sketch does not "
                    f"link to it: {f.note}")
        for n in names:
            if n != sk["hyp"]:
                history.setdefault(n, []).append(
                    {"round": rnd, "key": key, "line": line,
                     "why": _why(sk, key, f, n), "entry": ent.get(n, "")})


def rejected_lessons(found, plan, inc_found, inc_plan, sk, rnd):
    """{slot: [history records]} — what a REJECTED plan (`plan`, its check's
    `found`) teaches the next replan, which starts again from the incumbent
    (`inc_plan`, `inc_found`). Only lessons whose other end still exists in
    the incumbent: a NEW pair between a slot the rejected plan rewrote and
    one it left as it is (the rewritten slot's entry linked to it), and a
    new pair between two slots it left as they are, judged in a slot whose
    cause it rewrote (that rewrite unscreened it — the lesson goes to the
    cause). A pair between two rewritten slots refers to entries that no
    longer exist anywhere and is dropped. Each record carries the entry the
    rejected plan wrote and "rejected": True."""
    new_ent, inc_ent = slots.entries_of(plan), slots.entries_of(inc_plan)
    rewritten = {n for n in new_ent if new_ent[n] != inc_ent.get(n)}

    def name(x):
        return "the hypothesis" if x == sk["hyp"] else x
    out = {}
    for (a, b), f in found["pairs"].items():
        if (a, b) in inc_found["pairs"]:
            continue
        touched = {a, b} & rewritten
        why = _clip(f.get("inference", ""), 120)
        if len(touched) == 1:
            n = next(iter(touched))
            u = b if n == a else a
            out.setdefault(n, []).append(f"read as linked to {name(u)}: {why}")
        elif not touched:
            d = f.get("node")
            x = b if d == a else a
            for p in sorted(set(sk["ancestors"].get(d, ())) & rewritten, key=natural_key):
                out.setdefault(p, []).append(
                    f"with it, {name(d)} became linked to {name(x)}: {why}")
    return {n: [{"round": rnd, "key": ("rejected", n, rnd, i), "line": w, "why": w,
                 "entry": new_ent.get(n, ""), "rejected": True}
                for i, w in enumerate(ws)]
            for n, ws in out.items()}


def shape_feedback(one_obj, plan, sk):
    """(feedback, slot ids, strand labels) for a SHAPE replan: the complete
    previous plan and the shape audit's one-object strands; each strand
    named is rethought as a whole — every one of its slots — and nothing
    else changes."""
    notes = {}
    for x in one_obj:
        notes.setdefault(x.where, []).append(
            f"reads as successive states of one object: {x.note}")
    fb = ["YOUR PREVIOUS PLAN, in full:", *plan_lines(plan, sk), "",
          "THE PLAN'S SHAPE was audited before any slot was checked, and these "
          "strands need rethinking AS A WHOLE. For each, write a NEW entry "
          "(with its if_false) for EVERY one of its slots — none may come "
          "back as it stands: the entries you would keep are what the strand "
          "converged on. A strand's slots are separate links, so each entry "
          "is a different KIND of thing reached through its own channel — a "
          "person's act, an institution's decision, a physical condition, a "
          "market or legal consequence — never another record, reading, "
          "measurement or account of the object the audit names, nor of the "
          "question's own object (at most one consequence slot reads it). A "
          "consequence slot says what its causes bring about in the world, "
          "not how the same fact shows up in another register. Every other "
          "strand, gate strand and entry is kept exactly as written, whatever "
          "you return."]
    for label in sorted(notes, key=natural_key):
        fb += ["", f"[{label}]",
               *[f"    - {ln}" for ln in notes[label]], "    its slots:",
               *[f"  {slots.slot_line(sk, n)}" for n in strand_slots(sk, label)]]
    fb += ["", "Each new entry must still play its slot's ROLE, keep every "
               "link its line names real in the direction the line gives, and "
               "pass THE TEST against the hypothesis and EVERY slot its line "
               "lists — the slots of the strands you keep as much as its own "
               "strand's."]
    return ("\n".join(fb),
            {n for label in notes for n in strand_slots(sk, label)}, set(notes))


def plan_feedback(findings, plan, sk, tried=None, history=None, rnd=0):
    """(feedback, slot ids, assignment) for a slot replan: the complete
    previous plan; this check's slot-level findings, EACH ASSIGNED TO ONE
    SLOT by `assign_changes` — the only slots the replan may rewrite;
    under each of them its ROLE (its full line is in the sketch above), the
    entries it is linked to as they stand (a linked slot rewritten in the
    same replan named, not quoted), a WATCH line for every kept hub it was
    paired with, and its earlier entries — each once, with why it was
    replaced (records about its current entry are stale and left out). A
    strand's shape is the shape phase's (`shape_feedback`)."""
    asg = assign_changes(findings, sk, plan, tried)
    by_slot = asg["by_slot"]
    ent, alt = slots.entries_of(plan), slots.if_false_of(plan)
    # every slot whose own check raised nothing passes it now
    clean = (set(ent) | {sk["hyp"]}) - set(findings.get("flagged_in") or ())
    fb = ["YOUR PREVIOUS PLAN, in full:", *plan_lines(plan, sk), "",
          "THE PLAN CHECK FOUND these problems, each assigned to ONE slot. "
          "Rewrite ONLY the slots named here; every other entry is kept "
          "exactly as written, whatever you return — so "
          "fix each problem inside the slot it is assigned to. For each "
          "slot: its ROLE (its full line is in THE CASE'S SLOTS above), its "
          "current entry, the entries it is linked to as they stand (one "
          "marked \"also being rewritten\" changes in this replan too: keep "
          "the link with what you write for it), what the check found, and "
          "the entries it had before. A link WITH THE HYPOTHESIS matters most: "
          "the slots holding one come first, and within a slot it is listed "
          "first. A slot marked EDIT IN PLACE is changed only by passage "
          "edits — the words that carry its links replaced, every other word "
          "kept; every other named slot gets a new entry."]
    # a pair with the hypothesis first: its slots open the list, its lines
    # open the slot's block
    with_hyp = {s for k, s in asg["pairs"].items() if sk["hyp"] in k[1:]}

    def first(ln):
        return not (ln.startswith("the hypothesis / ") or " / the hypothesis:" in ln)
    for n in sorted(by_slot, key=lambda x: (x not in with_hyp, natural_key(x))):
        links = _links_line(sk, plan, n, set(by_slot), clean)
        fb += ["", f"  {n} — ROLE: {slots.role(sk, n)}",
               f"    current entry: {ent.get(n, '')!r}",
               f"    if it fails: {alt.get(n, '')!r}",
               *([links] if links else [])]
        fb += [f"    - {'[WITH THE HYPOTHESIS] ' if not first(ln) else ''}{ln}"
               for ln in sorted(by_slot[n], key=first)]
        if n in asg["edit"]:
            fb.append("    EDIT IN PLACE: return `edits` for this slot — each "
                      "replaces ONE passage of its current entry, copied "
                      "verbatim, with the words that stand in its place; "
                      "replace only the words quoted as carrying its links "
                      "(and the fewest around them that must change with "
                      "them); every other word stays.")
        for h, k in sorted(asg["hubs"].get(n, {}).items()):
            fb.append(f"    WATCH {h}: it sits in {k} of this check's linked "
                      f"pairs and is KEPT as written — its subject "
                      f"({ent.get(h, '')!r}) is one several slots keep "
                      f"reaching for. Write this slot so it neither names, "
                      f"nor describes, nor depends on anything in it.")
        # the entries this slot had before — and ones a rejected replan
        # tried — each once with why it went; a record about the CURRENT
        # entry is stale (this check's findings say what holds now)
        gone = {}
        for r in (history or {}).get(n, []):
            if r["entry"] and r["entry"] != ent.get(n):
                g = gone.setdefault(r["entry"], [r["round"], [], False])
                g[1].append(r.get("why") or r["line"])
                g[2] = g[2] or bool(r.get("rejected"))
        if gone:
            fb.append("    ITS EARLIER ENTRIES, replaced — do not bring one back "
                      "or reach for the same thing in other words:")
            for e, (r0, whys, rej) in sorted(gone.items(), key=lambda kv: kv[1][0]):
                fb.append(f"      - check {r0}"
                          + (" (tried in a replan that was rejected)" if rej else "")
                          + f": {e!r} — " + "; ".join(dict.fromkeys(whys)))
    fb += ["", "Write each named slot an entry that passes THE TEST against the "
               "hypothesis and EVERY slot its line lists — not only the slot "
               "named in its finding. For a link on its FIRST attempt, change "
               "only the words the finding quotes as carrying it, keeping the "
               "entry's subject; on a later attempt, or for a "
               "finding that is not a link, write the entry anew as far as it "
               "needs — a different subject if need be. Either way do not reach "
               "for the same thing in other words, nor back to an earlier "
               "entry; the entry still plays the slot's ROLE and keeps every "
               "link its line names real, in the direction the line gives — "
               "never cut off from its own causes or effects — and still covers "
               "what the slots marked \"clean now\" rest on: a slot that holds "
               "it as a cause stays clean only so."]
    if asg.get("definition"):
        op, parts = slots.hyp_definition(sk)
        fb += ["", f"THE HYPOTHESIS'S DEFINITION did not fit, so its parts "
                   f"{', '.join(parts)} are rewritten TOGETHER here — write them "
                   f"as one set, from the hypothesis's own words, so that "
                   + ("together they settle it and it cannot hold without any "
                      "one of them" if op == "and" else
                      "any one of them makes it true and it cannot hold with "
                      "none of them")
                   + ". The hypothesis's text is fixed: only its parts move. "
                     "Each part still keeps every link its line names real and "
                     "passes THE TEST against every slot its line lists."]
    return "\n".join(fb), set(by_slot), asg
