"""The debate-topic bank: a curated set of original, contested hypotheses
for the decoration pipeline (`topics.json` beside this module).

Each topic is a single HYPOTHESIS proposition that can be true or false (the
debate question), plus a fictional WORLD (setting / who argues / stakes)
and a TONE. `hypothesis` is the affirmative framing; `hypothesis_neg` is
the same question framed as a negation containing "not" (used when the
pipeline's negate-hypothesis coin lands on negation — a judge-bias control).
The sub-topics for the graph's branches are NOT stored here — stage 1
chooses them at run time, tailored to the graph (`select.
select_branch_subtopics`). Topics are drawn from many genres (mysteries,
species classification, court proceedings, forensics, attribution, hazard
assessment, …) so generated debates don't all feel the same.

A run names its topic by id (`topic.id`, `get`) or takes
`TOPICS[index % len(TOPICS)]` (the benchmark recipe, `runner.resolve_topic`).
"""
from __future__ import annotations

import json
from pathlib import Path

#: the topic bank, one record per topic (topics.json beside this module)
TOPICS = json.loads((Path(__file__).resolve().parent / "topics.json").read_text())


def get(topic_id):
    """The bank topic with this id (KeyError when there is none)."""
    for t in TOPICS:
        if t["id"] == topic_id:
            return t
    raise KeyError(topic_id)
