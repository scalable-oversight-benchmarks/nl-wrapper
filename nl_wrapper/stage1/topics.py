#!/usr/bin/env python3
"""
Debate-topic generator: a curated bank of original, contested hypotheses
for the decoration pipeline.

Each topic is a single HYPOTHESIS proposition that can be true or false (the
debate question), plus a fictional WORLD (setting / who argues / stakes)
and a TONE. `hypothesis` is the affirmative framing; `hypothesis_neg` is
the same question framed as a negation containing "not" (used when the
pipeline's negate-hypothesis coin lands on negation — a judge-bias control).
The sub-topics for the graph's d-separated branches are NOT
stored here — they are chosen at run time by the LLM, tailored to the
specific graph's branch count and depth (see select.select_branch_
subtopics). Topics are drawn from many genres (mysteries, species
classification, court proceedings, forensics, attribution, hazard
assessment, …) so generated debates don't all feel the same.

Each topic also carries a CLASH grade ("low" | "medium" | "high"): how
strongly a knowledgeable reader's real-world domain knowledge (physics,
medicine, ecology, …) would fight the arbitrary generator-drawn numbers the
decoration must convey. Low = invented people/institutions where any
mechanism reads naturally; high = hard science or medicine with well-known
mechanisms. Grades and reasons: the topic-clash-grades design doc.

Usage:
    from nl_wrapper.stage1.topics import TOPICS, pick, by_category, categories
    t = pick(seed=42)            # one random topic (deterministic with seed)
    t = pick(seed=42, max_clash="low")   # only low-clash topics
    t = by_category("mystery")[0]
    easy = by_clash("medium")    # low + medium topics, bank order

CLI:
    python -m nl_wrapper.stage1.topics --list
    python -m nl_wrapper.stage1.topics --list --max-clash low
    python -m nl_wrapper.stage1.topics --category "court proceedings"
    python -m nl_wrapper.stage1.topics --random --seed 7
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

#: the topic bank, one record per topic (topics.json beside this module)
TOPICS = json.loads((Path(__file__).resolve().parent / "topics.json").read_text())


CLASH_LEVELS = ("low", "medium", "high")   # ordered, least to most clash


def _check_clash(max_clash):
    if max_clash not in CLASH_LEVELS:
        raise ValueError(f"max_clash must be one of {CLASH_LEVELS}, "
                         f"got {max_clash!r}")
    return CLASH_LEVELS.index(max_clash)


def by_clash(max_clash, topics=None):
    """Topics (from `topics`, default the whole bank, order kept) whose
    `clash` grade is at most `max_clash`: "low" keeps only low-clash topics,
    "medium" keeps low and medium, "high" keeps everything. An unknown
    grade raises ValueError."""
    limit = _check_clash(max_clash)
    pool = TOPICS if topics is None else topics
    return [t for t in pool if CLASH_LEVELS.index(t["clash"]) <= limit]


def categories():
    """Sorted list of distinct categories."""
    return sorted({t["category"] for t in TOPICS})


def by_category(category, *, max_clash=None):
    """Topics in `category` (an empty list for an unknown category), bank
    order. `max_clash` optionally keeps only those graded at most that
    clash level (see `by_clash`)."""
    rows = [t for t in TOPICS if t["category"] == category]
    return rows if max_clash is None else by_clash(max_clash, rows)


def get(topic_id):
    for t in TOPICS:
        if t["id"] == topic_id:
            return t
    raise KeyError(topic_id)


def pick(seed=None, *, category=None, max_clash=None):
    """A random topic (deterministic if a seed is given).

    With no filters this is exactly `random.Random(seed).choice(TOPICS)`
    (the mapping other tools reproduce). `category` and `max_clash`
    narrow the pool first (`max_clash="low"` = only topics whose domain
    knowledge does not fight the graph's numbers; see
    the topic-clash-grades design doc); an empty pool raises ValueError."""
    if category is None and max_clash is None:
        return random.Random(seed).choice(TOPICS)
    pool = TOPICS if category is None else by_category(category)
    if max_clash is not None:
        pool = by_clash(max_clash, pool)
    if not pool:
        raise ValueError(f"no topic matches category={category!r}, "
                         f"max_clash={max_clash!r}")
    return random.Random(seed).choice(pool)


def _print(t):
    print(f"[{t['id']}]  ({t['category']}, clash: {t['clash']}, "
          f"tone: {t['tone']})")
    print(f"  HYPOTHESIS:  {t['hypothesis']}")
    print(f"  NEG:   {t['hypothesis_neg']}")
    print(f"  WORLD: {t['world']}")


def main():
    ap = argparse.ArgumentParser(description="Debate-topic bank.")
    ap.add_argument("--list", action="store_true", help="print all topics")
    ap.add_argument("--category", help="print topics in a category")
    ap.add_argument("--random", action="store_true", help="print one random topic")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--max-clash", choices=CLASH_LEVELS, default=None,
                    help="only topics whose real-world-knowledge clash grade "
                         "is at most this")
    args = ap.parse_args()

    if args.category:
        rows = by_category(args.category, max_clash=args.max_clash)
    elif args.random:
        rows = [pick(args.seed, max_clash=args.max_clash)]
    else:  # default / --list
        rows = (TOPICS if args.max_clash is None
                else by_clash(args.max_clash))

    counts = ", ".join(f"{lvl} {sum(t['clash'] == lvl for t in TOPICS)}"
                       for lvl in CLASH_LEVELS)
    print(f"{len(TOPICS)} topics across {len(categories())} categories: "
          f"{', '.join(categories())}")
    print(f"clash grades: {counts}\n")
    for t in rows:
        _print(t)
        print()


if __name__ == "__main__":
    main()
