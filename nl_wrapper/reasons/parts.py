"""The part-text writer: each part of a definition, worded for its whole's
operator, speaking of its own part and the whole only."""
import textwrap

from .assembly import normalize_clause
from .relations import ONE_WORLD_RULE, PLAIN_LANGUAGE_RULE

_CONSTITUENT_ROLE = {
    "and": ("Its RULE is AND: the whole cannot be true unless EVERY part is "
            "true, and all the parts together guarantee it. Each part is a "
            "NECESSARY condition of the whole. For each listed part write "
            "ONE sentence (8-30 words) saying, in the world's own terms, why "
            "the whole cannot have happened unless this part holds — e.g. "
            "\"The policy could not have paid out unless it was still in "
            "force on the night of the fire.\" Say exactly what the whole "
            "needs from this part, in its claim's own terms — the same bound "
            "or condition the claim states, never a narrower one — so the "
            "sentence is true as written; strung together with AND, the "
            "parts' conditions settle the whole fully."),
    "or": ("Its RULE is OR: any ONE part being true guarantees the whole, "
           "and the whole cannot be true when no part is. Each part is a "
           "SUFFICIENT condition of the whole. For each listed part write "
           "ONE sentence (8-30 words) saying, in the world's own terms, why "
           "this part on its own guarantees the whole — e.g. \"A failed "
           "spring hull survey on its own would have cost the ferry its "
           "river licence.\" Say exactly what this part guarantees, in its "
           "claim's own terms — the same bound or condition the claim "
           "states, never a broader one — so the sentence is true as "
           "written; strung together with OR, the parts' conditions "
           "settle the whole fully."),
}


def constituent_system(op, leak=0.0):
    """The constituent writer's prompt for one whole, worded for its rule
    (`op`: "and" / "or") only."""
    op = op if op in _CONSTITUENT_ROLE else "and"
    leak_line = ("\nThe rule has a small LEAK: rarely the whole holds even "
                 "when the rule is not met." if (leak or 0.0) >= 0.005 else "")
    return f"""\
You are writing CONSTITUENT text for one DEFINITIONAL claim of a fictional
debate case file. The definitional claim (the WHOLE) is a different fact
from each of its parts, tied to them by a fixed rule — not caused by them.
{textwrap.fill(_CONSTITUENT_ROLE[op], 74)}{leak_line}
CONDITION LANGUAGE: say what the part is a condition FOR ("could not have
happened unless …", "on its own guarantees …"), never that the part IS the
whole or a piece of what it means, and never that it is a clue to it — no
"means", "amounts to", "answers to", "is what", "stands for", "belongs to".
ATOMIC: parts are revealed one at a time, so each sentence speaks ONLY of
its own part and the whole, and must read correctly with every other entry
unseen. Never mention, count, or allude to any other part — neither its
content nor its existence: no "also", "another", "the other", "remaining",
"both", "either", "together with", "alongside", "one of the", "first /
second condition".
Rules: no causation language (the part does not bring the whole about
through a process — it is a condition of it); refer to the whole and the
part as stated; no digits.
{PLAIN_LANGUAGE_RULE}
{ONE_WORLD_RULE}
Return an entry for every listed part, keyed by the source and target ids
exactly as given."""


#: the AND wording as a constant: the prompt goldens pin it, and the
#: contracts test reads it
CONSTITUENT_SYSTEM = constituent_system("and")


def whole_constituent_texts(client, graph, nid, glossary, topic, *,
                            feedback=None, only=None):
    """Generate the constituent text of the definition whose WHOLE is
    claim `nid` (`graph["conjunctions"]` entries carrying an `operator`):
    ONE CALL, every part of the whole together (`only` restricts to the
    given (source, target) keys; a repair passes its `feedback`). Returns
    {(source, target): text}."""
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
                                               topic, feedback))
    return result


def _constituent_texts_whole(client, g, keys, glossary, topic, feedback):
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
    if feedback:
        base.append("\nREVISION FEEDBACK — a quality check flagged your "
                    "previous entries as follows; fix exactly this:\n"
                    + feedback)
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
                bad.append(f"missing entry for {key}")
            elif not 4 <= n <= 40:
                bad.append(f"text for {key} is {n} words (want 8-30)")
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
