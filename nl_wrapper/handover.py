"""The stage 1 -> stage 2 hand-over: everything stage 2 takes from stage 1,
as one typed object (cleanup D0).

Stage 1 (`stage1.select`) ends in a `Stage1Result`: the debate and its plan
(`schemas.Topic`), the hypothesis framing, the hypothesis id, and where
stage 1 saved its working state. Stage 2 (annotation, the claim and text
phases) and the review read the plan only through it: the planned entries,
what holds when an entry fails, the plan notes, the strand map. A change to
the plan (the review's plan follows) makes a new result; nothing edits a
topic's entries in place.

`Stage2Start` is what the pipeline's front half hands the claim phase: the
stage-1 result, the annotated claims, what a resume preloads, the
checkpoint writer and the run's reporter.
"""
from dataclasses import dataclass, field, replace
from typing import Any, Optional

from .schemas import Topic
from .stage1 import slots, strands


@dataclass(frozen=True)
class Stage1Result:
    """What stage 2 takes from stage 1."""

    topic: Topic                  # the debate and the strand plan
    negate_hypothesis: bool       # the hypothesis framing (a judge-bias control)
    hyp_id: str                   # the hypothesis claim's id
    state_path: Optional[str] = None   # stage1_state.json (None: kept in memory)
    source: str = ""              # how the topic was reached (the stage-1 report)

    @property
    def hypothesis(self):
        return self.topic.hypothesis

    @property
    def world(self):
        return self.topic.world

    @property
    def entries(self):
        """{slot: its planned entry}, branch strands and gate strands."""
        return slots.entries_of(self.topic)

    @property
    def if_false(self):
        """{slot: what holds instead when its entry fails}."""
        return slots.if_false_of(self.topic)

    def notes(self, nid):
        """The plan notes stage 1 left open on claim `nid`."""
        return list(self.topic.slot_notes.get(nid) or [])

    def strand_map(self, graph):
        """(strands, node2strand) of the plan on `graph`
        (`strands.strand_map`)."""
        return strands.strand_map(graph, self.topic)

    def with_entries(self, changed):
        """A new result whose plan entries for the slots in `changed`
        ({slot: text}) read `text`, their false-case line retired; the
        topic it was made from is left as it was."""
        topic = self.topic.model_copy(deep=True)
        for h in slots.strands_of(topic):
            for e in h.slots:
                if e.node_id in changed:
                    e.entry, e.if_false = changed[e.node_id], ""
        return replace(self, topic=topic)


@dataclass
class Stage2Start:
    """What annotation hands the claim phase (`pipeline.prepare`)."""

    stage1: Stage1Result
    annotations: dict             # {claim: text}, the hypothesis excluded
    preload: Optional[dict]       # what a resume (or the annotation's relations) preloads
    checkpoint: Any               # the checkpoint writer (`pipeline.Checkpointer`) or None
    reporter: Any                 # the run's stage reporter
    word_limits: dict = field(default_factory=dict)   # annotate's min/max words

    @property
    def topic(self):
        return self.stage1.topic

    @property
    def hyp_id(self):
        return self.stage1.hyp_id

    @property
    def negate_hypothesis(self):
        return self.stage1.negate_hypothesis
