"""QC repair of one claim: a passage edit (only the quoted words change) or
a whole rewrite, against the current case."""

from itertools import pairwise

from ..schemas import (
    NodeAnnotationWithFactors,
    PassageEdits,
)
from .context import (
    REPAIR_LEDGER_HEADER,
    Geometry,
    case_ledger_lines,
    neighbourhood_lines,
    strand_lines,
)
from .system import combined_system_prompt, prop_error, run_context


def _repair_context(graph, nid, topic, *, case_props, case_reasons,
                    hypothesis, min_words, max_words, material=True):
    """(system prompt, context lines, case) shared by every claim repair:
    the annotation call's system prompt and run-stable context, THE CASE SO
    FAR minus this node, its neighbourhood and its planned material,
    printed bare (the feedback's anchor says how to use it, P16; none at
    all when `material` is off)."""
    sysp = combined_system_prompt() + run_context(
        topic, hypothesis=hypothesis, min_words=min_words,
        max_words=max_words)
    geo = Geometry(graph)
    case = {k: v for k, v in case_props.items() if k != nid}
    case_lr = {k: v for k, v in (case_reasons or {}).items()
               if nid not in k}
    lines = ([REPAIR_LEDGER_HEADER]
             + case_ledger_lines(graph, case, case_lr)
             + [""] + neighbourhood_lines(graph, nid, case, geo,
                                           repair=True)
             + strand_lines(graph, nid, topic, repair=True, material=material))
    return sysp, lines, case


#: a passage edit may replace at most this share of the claim's characters —
#: beyond it, the "edit" is a rewrite (the cascade the edit exists to stop)
PASSAGE_MAX_SHARE = 0.6
#: how `apply_passage_edits` starts the error for edits over the share: a
#: change that large is a whole rewrite's job, never a squeezed retry
TOO_LARGE = "the edits replace "


def apply_passage_edits(current, edits, max_share=PASSAGE_MAX_SHARE):
    """(new text, None) after applying `edits` [(old, new)] to `current`,
    or (None, error). Every `old` must occur in the CURRENT text exactly
    once, the edits may not overlap, and together they may replace at most
    `max_share` of it."""
    if not edits:
        return None, "no edits were returned"
    spans = []
    for old, new in edits:
        if not old:
            return None, "an edit has an empty passage to replace"
        i = current.find(old)
        if i < 0:
            return None, (f"the passage “{old}” is not in the current text — "
                          f"copy each passage verbatim")
        if current.find(old, i + 1) >= 0:
            return None, (f"the passage “{old}” occurs more than once — quote "
                          f"enough words to make it unique")
        spans.append((i, i + len(old), new))
    spans.sort()
    if any(a[1] > b[0] for a, b in pairwise(spans)):
        return None, "two edits overlap — merge them into one"
    replaced = sum(j - i for i, j, _n in spans)
    if replaced > max_share * len(current):
        return None, (f"{TOO_LARGE}{replaced} of {len(current)} "
                      f"characters — change only the words the findings name")
    out, pos = [], 0
    for i, j, new in spans:
        out += [current[pos:i], new]
        pos = j
    out.append(current[pos:])
    new_text = " ".join("".join(out).split())
    if new_text == " ".join(current.split()):
        return None, "the edits leave the text unchanged"
    return new_text, None


def reannotate(client, graph, nid, topic, hyp_id, feedback, case_props,
               case_reasons, mode=None, fallbacks=None, *, min_words=None,
               max_words=None, material=True):
    """QC repair of ONE flagged claim against the CURRENT case
    (`case_props`: every proposition; `case_reasons`: the written
    relations) minus its own text. `feedback` is its own lines; `mode`
    "passage" repairs it by a PASSAGE EDIT (only the quoted words
    change) — a passage edit that fails both tries falls back to a
    whole rewrite in the same call, the claim appended to `fallbacks`.
    `material` off: the message shows no planned material (a review's
    `replace_fact`, whose fact at fault came from the plan, D-64). Returns
    the claim's new text."""
    case = dict(case_props)
    case.setdefault(hyp_id, topic.hypothesis)
    kw = dict(current=case[nid], feedback=feedback, case_props=case,
              case_reasons=case_reasons, hypothesis=topic.hypothesis,
              min_words=min_words, max_words=max_words, material=material)
    if mode == "passage":
        try:
            return edit_node(client, graph, nid, topic, **kw)
        except ValueError:
            if fallbacks is not None:
                fallbacks.append(nid)
    return repair_node(client, graph, nid, topic, **kw)


def edit_node(client, graph, nid, topic, *, current, feedback,
              case_props, case_reasons=None, hypothesis=None,
              min_words=None, max_words=None, material=True):
    """Repair ONE node's proposition by a PASSAGE EDIT: the same context as
    `repair_node`, but the model returns replacements for exact passages of
    the current text and the code splices them in — everything else stays
    word for word (`apply_passage_edits`). Two attempts with the error
    quoted back, except that edits over the share end it at once (the
    caller's whole rewrite takes a change that large); the result must pass
    the proposition rules and differ from every other proposition. Returns
    the new proposition; raises ValueError when the attempts fail."""
    sysp, lines, case = _repair_context(
        graph, nid, topic, case_props=case_props,
        case_reasons=case_reasons, hypothesis=hypothesis,
        min_words=min_words, max_words=max_words, material=material)
    lines = (lines
             + ["", f"PASSAGE EDIT — the proposition for {nid} currently "
                    f"reads:",
                f'  "{current}"',
                "A quality check flagged words in it:",
                feedback, "",
                "Return `edits`: each gives `old`, ONE passage of the current "
                "text copied VERBATIM and long enough to occur only once, and "
                "`new`, the words that stand in its place. Replace only the "
                "words the findings name (or the fewest around them that must "
                "change with them); every other word stays exactly as it is, so "
                "the claim keeps its facts, actors, records and its role in the "
                "case — together the edits replace at most about half the text. "
                "The edited claim must still read as one plain statement."])
    user = "\n".join(lines)
    taken_keys = {" ".join(str(p).strip().lower().split())
                  for p in case.values()}
    err = "no attempt"
    for _attempt in range(2):
        got = client.structured(kind="annotate_edit", schema=PassageEdits,
                                system=sysp, user=user)
        new, err = apply_passage_edits(
            current, [(e.old, e.new) for e in got.edits])
        if new is None and err.startswith(TOO_LARGE):
            # a squeezed retry splices fragments of the old wording into the
            # new (G4 5.5 R2, replace_fact on n4): the whole rewrite takes it
            break
        if new is not None:
            err = prop_error(new, min_words=min_words, max_words=max_words)
            if err is None and " ".join(new.lower().split()) in taken_keys:
                err = ("duplicates a proposition already in the case — "
                       "replace the passage with genuinely different words")
            if err is None:
                return new
        user = (user + f"\n\nYOUR PREVIOUS EDITS were rejected: {err}. "
                f"Return corrected edits to the current text quoted above.")
    raise ValueError(f"passage edit failed for {nid} ({err})")


def repair_node(client, graph, nid, topic, *, current, feedback,
                case_props, case_reasons=None, hypothesis=None,
                min_words=None, max_words=None, material=True):
    """Rewrite ONE node's proposition after a QC finding. The prompt is the
    annotation call's own: the same system prompt and run-stable context,
    THE CASE SO FAR (every proposition and relation except this node's,
    under the immutability header), the node's neighbourhood and planned
    material, then a TARGETED REPAIR block quoting the current text and the finding.
    Only the proposition is asked for — the relations touching the node
    are regenerated by step 3 / healing once the new text stands. Two
    attempts with the deterministic error quoted back; the new text must
    differ from every proposition in the case. Returns the new
    proposition; raises ValueError when both attempts fail."""
    sysp, lines, case = _repair_context(
        graph, nid, topic, case_props=case_props,
        case_reasons=case_reasons, hypothesis=hypothesis,
        min_words=min_words, max_words=max_words, material=material)
    lines = (lines
             + ["", f"TARGETED REPAIR — the proposition for {nid} currently "
                    f"reads:",
                f'  "{current}"',
                "A quality check flagged it:",
                feedback, "",
                f"Return a corrected proposition for {nid} ONLY (one entry, "
                f"keyed to exactly {nid}): fix exactly the problems noted "
                f"while respecting every rule, keep the claim's role and its "
                f"place in the case, and stay different in substance from "
                f"every other claim in the case. Return `reasons` as an empty "
                f"list: the relations are written again separately."])
    user = "\n".join(lines)
    taken_keys = {" ".join(str(p).strip().lower().split())
                  for p in case.values()}
    err = "no attempt"
    for _attempt in range(2):
        ann = client.structured(kind="annotate_repair",
                                schema=NodeAnnotationWithFactors,
                                system=sysp, user=user)
        p = next((q for q in ann.propositions if q.node_id == nid), None)
        if p is None:
            err = ("no proposition keyed to EXACTLY this id was returned — "
                   "use the full id string verbatim")
        else:
            err = prop_error(p.proposition, min_words=min_words,
                              max_words=max_words)
            key = " ".join(p.proposition.strip().lower().split())
            if err is None and key in taken_keys:
                err = ("duplicates a proposition already in the case — "
                       "write genuinely different substance")
            if err is None:
                return p.proposition
        user = (user + f"\n\nYOUR PREVIOUS ATTEMPT was rejected — the "
                f"proposition for {nid}: {err}. Return a corrected "
                f"proposition for {nid}, keyed to exactly that id.")
    raise ValueError(f"repair failed for {nid} ({err})")
