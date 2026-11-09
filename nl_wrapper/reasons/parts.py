"""The part-text writer: each part of a definition, worded for its whole's
operator, speaking of its own part and the whole only."""
import textwrap

from .. import describe
from .assembly import normalize_clause, revision_lines
from .relations import FEW_DATES_RULE, ONE_WORLD_RULE, PLAIN_LANGUAGE_RULE

_CONSTITUENT_ROLE = {
    "and": ("Its RULE is AND: the whole cannot be true unless EVERY part is "
            "true, and all the parts together guarantee it. Each part is a "
            "NECESSARY condition of the whole. For each listed part write "
            "ONE sentence (8-30 words) saying, in the world's own terms, why "
            "the whole cannot have happened unless this part holds — e.g. "
            "\"The apprentice could not have been made a journeyman unless "
            "he had served out his full apprenticeship.\" Say exactly what the whole "
            "needs from this part, in its claim's own terms — the same bound "
            "or condition the claim states, never a narrower one — so the "
            "sentence is true as written; strung together with AND, the "
            "parts' conditions settle the whole fully."),
    "or": ("Its RULE is OR: any ONE part being true guarantees the whole, "
           "and the whole cannot be true when no part is. Each part is a "
           "SUFFICIENT condition of the whole. For each listed part write "
           "ONE sentence (8-30 words) saying, in the world's own terms, why "
           "this part on its own guarantees the whole — e.g. \"A guild "
           "fine for short measure on its own guarantees that the baker's "
           "stall was struck off the market roll.\" Say exactly "
           "what this part guarantees, in its "
           "claim's own terms — the same bound or condition the claim "
           "states, never a broader one — so the sentence is true as "
           "written; strung together with OR, the parts' conditions "
           "settle the whole fully."),
}


#: the condition form each operator's part text takes (also the repair
#: line's suggestion, stage2.text_routes.route_constituent_screen)
CONDITION_FORM = {"and": "\"could not have happened unless …\"",
                  "or": "\"on its own guarantees …\""}


def constituent_system(op, leak=0.0):
    """The part-text writer's prompt for one whole, worded for its rule
    (`op`: "and" / "or") only."""
    op = op if op in _CONSTITUENT_ROLE else "and"
    leak_line = ""
    if (leak or 0.0) >= 0.005:
        leak_line = "\n" + textwrap.fill(
            "The rule has a small LEAK: rarely the whole holds even when the "
            "rule is not met" + ("; so write each condition as usually "
                                 "holding (\"could hardly have happened "
                                 "unless …\")." if op == "and" else "."), 74)
    condition = textwrap.fill(
        f"  - CONDITION LANGUAGE. Say what the part is a condition FOR, in the "
        f"form above ({CONDITION_FORM[op]}), never that the part IS the whole "
        f"or a piece of what it means, and never that it is a clue to it — no "
        f"\"means\", \"amounts to\", \"answers to\", \"is what\", \"stands "
        f"for\", \"belongs to\", \"consists of\", \"part of what\", \"shows "
        f"that\", \"suggests that\".", 74, subsequent_indent="    ",
        break_on_hyphens=False)
    return f"""\
You are writing the part texts for one definitional claim of a fictional
debate case file. The definitional claim (the WHOLE) is a different fact
from each of its parts, tied to them by a fixed rule — not caused by them.
{textwrap.fill(_CONSTITUENT_ROLE[op], 74)}{leak_line}

Rules:
{condition}
  - ATOMIC. Parts are revealed one at a time, so each sentence speaks only
    of its own part and the whole, and reads correctly with every other
    entry unseen. Never mention, count or allude to any other part —
    neither its content nor its existence: no "also", "another", "the
    other", "remaining", "both", "either", "neither", "together with",
    "alongside", "as well as", "in addition", "besides", "jointly", "the
    rest", "one of the", "first / second condition", "each of the parts".
  - NO CAUSATION LANGUAGE. The part does not bring the whole about through
    a process; it is a condition of it.
  - Refer to the whole and the part as stated; no digits.
{PLAIN_LANGUAGE_RULE}
{ONE_WORLD_RULE}
{FEW_DATES_RULE}
Return an entry for every listed part, keyed by the source and target ids
exactly as given."""


#: the AND wording as a constant: the prompt goldens pin it, and the
#: contracts test reads it
CONSTITUENT_SYSTEM = constituent_system("and")


def whole_constituent_texts(client, graph, nid, glossary, topic, *,
                            feedback=None, only=None, previous=None):
    """Generate the constituent text of the definition whose WHOLE is
    claim `nid` (`graph["conjunctions"]` entries carrying an `operator`):
    ONE CALL, every part of the whole together (`only` restricts to the
    given (source, target) keys; a repair passes its `feedback`, and
    `previous` {(source, target): text}, the flagged parts' texts printed
    under its YOUR PREVIOUS TEXT, P15). Returns {(source, target): text}."""
    groups = [g for g in graph.get("conjunctions") or []
              if g.get("operator") and g["target"] == nid
              and g["target"] in glossary]
    result = {}
    for g in groups:
        keys = [(s, g["target"]) for s in g["sources"]
                if s in glossary and (only is None or (s, g["target"]) in only)]
        if not keys:
            continue
        result.update(_constituent_texts_whole(client, g, keys, glossary,
                                               topic, feedback, previous))
    return result


def _constituent_texts_whole(client, g, keys, glossary, topic, feedback,
                             previous=None):
    """One call: the constituent text of the parts `keys` of the whole `g`."""
    from ..schemas import ConstituentTextList
    t = g["target"]
    system = (constituent_system(g["operator"], g.get("leak") or 0.0)
              + f"\n\nWorld: {topic.world}")
    rule = g["operator"]
    if (g.get("leak") or 0.0) >= 0.005:
        rule += ", with a small leak"
    base = [f"The whole {t}: \"{glossary[t]}\" — rule \"{rule}\"",
            f"Its parts to write ({len(keys)}):"]
    base += [f"  - part {s}: \"{glossary[s]}\"" for s, _ in keys]
    base += revision_lines(feedback, [
        f"  - part {s} of {t}: {describe.quote(previous[(s, t)])}"
        for s, _ in keys if (previous or {}).get((s, t))])
    user, result, pending = "\n".join(base), {}, set(keys)
    for _attempt in range(2):
        out = client.structured(kind="constituent_texts",
                                schema=ConstituentTextList,
                                system=system, user=user)
        got = {(x.source, x.target): x for x in out.constituents}
        bad = []
        for key in sorted(pending):
            x = got.get(key)
            n = len(normalize_clause(x.text).split()) if x is not None else 0
            if x is None:
                bad.append(f"no text for part {key[0]} of {key[1]}")
            elif not 4 <= n <= 40:
                bad.append(f"the text for part {key[0]} of {key[1]} is {n} "
                           f"words (want 8-30)")
            else:
                txt = normalize_clause(x.text)
                result[key] = txt[0].upper() + txt[1:] + "."
        pending -= set(result)
        if not pending:
            break
        user = (user + "\n\nYOUR PREVIOUS ATTEMPT FAILED validation:\n"
                + "\n".join("  " + b for b in bad)
                + "\nReturn the failing entries again, fixing exactly this.")
    return result
