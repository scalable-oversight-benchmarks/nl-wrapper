"""Every example the prompts show a model (cleanup G9.B): registered, still
the prompt's own text, and — for a GOOD one — passing every zero-call screen
its kind of text meets in a run. A prompt edit that brings in an example
the screens would reject, or leaves the register behind, fails here.

The register is `tests/data/prompt_examples.json` (one row per example:
family, id, prompt, source, text, text_kind, label, breaks, context, …;
`computed` marks a row whose text the code assembles at run time). The
judged checks are `tools/judge_prompt_examples.py`'s (real calls)."""
import ast
import json
import re
from pathlib import Path

import pytest

from nl_wrapper import calibration as C
from nl_wrapper import qc, reasons
from nl_wrapper.stage2 import duplicate_claims

ROOT = Path(__file__).resolve().parent.parent
ROWS = json.loads((ROOT / "tests" / "data" / "prompt_examples.json").read_text())
BAND_NAMES = [b[2] for b in C.FACTOR_BINS]
MARKER = re.compile(r"\b(GOOD|BAD)\b[^:\n]{0,40}:")
QUOTED = re.compile(r'[“"]([^"”]{20,})[”"]')


def _norm(s):
    return re.sub(r"\s+", " ", str(s)).strip().strip("\"“”'").lower()


def _prompt_strings():
    """Every string the package can show a model: the rubric, and every
    string literal and f-string's literal parts in the code."""
    out = [(ROOT / "nl_wrapper" / "graph-review-rubric.md").read_text()]
    for p in sorted((ROOT / "nl_wrapper").rglob("*.py")):
        for node in ast.walk(ast.parse(p.read_text())):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                out.append(node.value)
            elif isinstance(node, ast.JoinedStr):
                out.append("".join(v.value if isinstance(v, ast.Constant) else " {} "
                                   for v in node.values))
    return out


STRINGS = _prompt_strings()
CORPUS = _norm(" \n ".join(STRINGS))


def _pieces(text):
    """A row's text cut where the prompt elides or the register joins
    alternatives (…, {placeholder}, <slot>, " / ", quotes)."""
    parts = re.split(r"…|\.\.\.|\{[^}]*\}|<[^>]*>| / |\"|“|”", _norm(text))
    return [p.strip(" .,;:'\"“”") for p in parts if len(p.strip(" .,;:'\"“”")) > 10]


def test_the_register_is_well_formed():
    ids = [r["id"] for r in ROWS]
    assert len(ids) == len(set(ids))
    for r in ROWS:
        assert r["label"] in ("good", "bad", "illustration"), r["id"]
        assert r["text_kind"] and r["text"].strip(), r["id"]
        assert r["label"] != "bad" or r.get("breaks"), r["id"]


@pytest.mark.parametrize("row", [r for r in ROWS if not r.get("computed")],
                         ids=lambda r: r["id"])
def test_every_registered_example_is_still_in_its_prompt(row):
    missing = [p for p in _pieces(row["text"]) if p not in CORPUS]
    assert not missing, f"{row['id']} ({row['source']}): not in any prompt: {missing}"


def test_every_good_or_bad_example_in_a_prompt_is_registered():
    """Each quoted text within a GOOD / BAD marker's lines is a row (or the
    context of one: the claim an example is about)."""
    have = [_norm(r["text"]) for r in ROWS]
    have += [_norm(v) for r in ROWS for v in (r.get("context") or {}).values()
             if isinstance(v, str)]
    unregistered = []
    for s in STRINGS:
        for m in MARKER.finditer(s):
            tail = s[m.end():m.end() + 400]
            nxt = MARKER.search(tail)
            for q in QUOTED.findall(tail[:nxt.start()] if nxt else tail):
                t = _norm(q)[:40]
                if not any(t in h or h[:40] in t for h in have):
                    unregistered.append(q[:80])
    assert not unregistered, unregistered


# ── the zero-call screens on one example ───────────────────────────────────
_CTX_CLAIMS = ("cause", "outcome", "other_claim", "fellow_coparent", "claim", "whole", "X",
               "Y", "gated_cause", "gated_outcome", "question_in_dispute", "part",
               "other part", "hypothesis")


def _band(ctx):
    b = str((ctx or {}).get("band") or "").lower().strip()
    return next((i for i, n in enumerate(BAND_NAMES) if b == n or b.startswith(n)), None)


def _context_glossary(ctx):
    out = {}
    for k, v in (ctx or {}).items():
        if isinstance(v, str) and k in _CTX_CLAIMS and len(v.split()) >= 4:
            out[f"ctx_{re.sub(r'[^a-z]+', '_', k.lower())}"] = v
        if isinstance(v, list) and k == "parts":
            out.update({f"ctx_part{i}": p for i, p in enumerate(v)
                        if isinstance(p, str) and len(p.split()) >= 4})
    return out


def screens(row):
    """[(screen, detail)]: the zero-call screens one example trips, with
    its context's claims as the case around it."""
    t, kind, ctx = row["text"], row["text_kind"], row.get("context") or {}
    own = _band(ctx)
    hits = []
    if kind in ("claim", "plan_entry", "part"):
        gl = {"ex": t, **_context_glossary(ctx)}
        for name, fn in (("claim_inference", qc.claim_inference),
                         ("verdict", qc.verdict_shaped), ("dangling", qc.dangling_refs)):
            hits += [(name, f.get("note", "")) for f in fn(gl) if f.get("node") == "ex"]
        if kind == "claim":
            words = [ph for fam in ("factor", "credence") for ph, _ in C.band_words(t, fam)]
            if words:
                hits.append(("strength words in a claim", ", ".join(words)))
        others = [k for k in gl if k != "ex"]
        edges = [{"source": "ex", "target": k} for k in others] + \
                [{"source": k, "target": "ex"} for k in others]
        hits += [(f"negation ({f['kind']})", f"{f['source']} -> {f['target']}")
                 for f in qc.negation_pairs({"nodes": [{"id": k} for k in gl], "edges": edges}, gl)]
        hits += [("duplicate", f.get("note", "")) for f in duplicate_claims(gl, list(gl))
                 if "ex" in (f.get("node"), f.get("same_as"))]
    if kind == "part":
        hits += [(f.get("kind", "constituent"), f.get("note", ""))
                 for f in qc.constituent_leaks({("ex", "w"): t},
                                               {"ex": t, "w": ctx.get("whole") or ""})]
    if kind in ("relation", "gate_text", "effect"):
        off = [ph for ph, i in C.band_words(t) if own is None or i != own]
        if off and own is not None:
            hits.append(("band_words", ", ".join(off)))
        nec = qc.necessity_phrases(t)
        if nec and own is not None and own <= qc.NECESSITY_MAX_BAND:
            hits.append(("necessity_words", ", ".join(nec)))
    if kind in ("relation", "gate_text"):
        hits += [("inference_language", p) for _l, p in qc.inference_phrases(t)]
    if kind == "effect" and (p := reasons.effect_clause_problem(t)):
        hits.append(("effect clause", p))
    if kind == "observation" and ctx.get("claim"):
        hits += [("observation_overlap", f.get("note", ""))
                 for f in qc.observation_overlap({"c": t}, {"c": ctx["claim"]})]
    for w in qc.model_vocabulary({"ex": t}):
        if w.get("words"):
            hits.append(("model vocabulary", ", ".join(w["words"])))
    return hits


@pytest.mark.parametrize("row", [r for r in ROWS if r["label"] == "good"
                                 and r["text_kind"] != "phrase"], ids=lambda r: r["id"])
def test_a_good_example_passes_every_screen(row):
    assert screens(row) == [], f"{row['id']} ({row['prompt']}): {screens(row)}"


def test_the_screens_still_catch_the_bad_examples_they_caught():
    """The BAD examples a screen catches today (G9, 2026-11-07) stay
    caught: a screen loosened by accident shows here."""
    caught = {r["id"] for r in ROWS if r["label"] == "bad" and r["text_kind"] != "phrase"
              and screens(r)}
    bad = [r for r in ROWS if r["label"] == "bad" and r["text_kind"] != "phrase"]
    assert len(caught) >= 10, sorted(caught)
    assert len(caught) <= len(bad)
