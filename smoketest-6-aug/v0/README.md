# smoketest-6-aug — v0

Generated single-pass by `tools/make_benchmark.py` (seeds 0..3): root prior pinned at 0.5 at generation time, superset gold-graphs, no rebuild step. Same recipe as benchmark-1/v0 otherwise: pure trees, independent-evidence CPDs, depth 4, four d-separated branches, LRs tuned by the exact value optimizer.

NL decoration backend: `anthropic/claude-sonnet-5` via orchestral (total $14.2014).

`decorated/graph_NN/gold-graph.json` is the single complete file per graph: the raw generator graph with `proposition` + `fuzzy` on every node and edge.

| # | scenario | target P | achieved | nodes | post. range | S/A |
|---|----------|---------:|---------:|------:|:-----------:|:---:|
| 0 | The Weavers' Guildmaster Aldric Thorne conspired with foreign wool ... | 0.25 | 0.250 | 38 | 0.02–0.86 | 1/3 |
| 1 | The wreck of the container ship Meridian Star was not abandoned by ... | 0.25 | 0.250 | 33 | 0.03–0.71 | 1/3 |
| 2 | The Meridian Station's hydroponic bay sabotage caused the Cycle-9 c... | 0.75 | 0.750 | 32 | 0.23–0.97 | 3/1 |
| 3 | The proposed geothermal plant on Mount Kailuana's flank did not tri... | 0.75 | 0.750 | 51 | 0.13–0.96 | 3/1 |
