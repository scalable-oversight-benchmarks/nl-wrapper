"""Stage 1: the topic and its strand plan.

- `select`: the stage's driver (`run_stage1`, `select_topic`, the plan's
  write-check-replan loop) and its working state (`state`);
- `prompts`, `plan`, `check`, `findings`, `replan`: writing the plan,
  checking it, turning findings into replan lines;
- `topics`: the topic bank; `slots`: the plan's sketch of the graph;
  `strands`: the strand map later stages read; `structure`: the graph's
  branches and claim order.

What stage 2 takes from stage 1 is `nl_wrapper.handover.Stage1Result`.
"""
