# QC gate inventory — what each gate checks and which nodes it selects

> **Historical (2026-10-08).** The gate set has changed since (the `_Det` /
> `_Gate` tables in `nl_wrapper/decoration.py` and the README's Quality
> control section are current); kept for its non-radial-graph audit.

Written 2026-10-08 against `nl_wrapper/qc.py` and the orchestration in
`nl_wrapper/decoration.py` (stage 3, `decorate:*` contexts; the gate table `GATES`). Purpose: the
gates were designed for RADIAL graphs (every cause→effect chain passes
through the hypothesis, H). pf's generator produces non-radial
graphs (side effects off cause-side claims, effect→effect chains with
shortcuts from H, co-causes of effects that are also causes of H). This
lists, per gate, its function, its selection rule, and where a radial
assumption is baked in.

Vocabulary used below:

- **links** — the directed structure `qc._evidence_geometry` builds:
  every edge whose source is NOT H, plus conjunction/constitutive links
  (part → whole), plus one (gate → target) link per undercut edge.
  **H's outgoing edges are deliberately dropped** ("the hypothesis is a
  cut vertex"). `reach[x]` = nodes downstream of x over links; `anc[x]`
  = nodes with a directed path into x over links.
- **strand** — a top-level branch from `chunking.top_level_branches`:
  one per d-separated group of H's parents (cause strands: the group's
  upstream cones, with any side-effect cones folded in), one per
  d-separated group of H's children (effect strands: descendants plus
  their co-causes outside H's ancestry), plus one minted strand per
  gate node cluster. Stage 1 plans a domain per strand; `strands.strand_map`
  gives `node → strand label`.
- **strand component (prop_variety only)** — undirected connectivity
  over links with H removed. Two nodes are "cross-branch" when they are
  in different components.
- **co-parents** — `multi_parent_targets`: for every node with ≥ 2
  causal parents and/or conjunction members, its source list.

## Stage 3 order

| # | context | gate | kind |
|---|---------|------|------|
| 1 | 1-deterministic | negation, dangling, verdict, prop_variety | deterministic |
| 2 | 2-coparent-gate | coparent_gate | judged, best-of-3 |
| 2b | 2b-undercut-gate | undercut_gate | judged, best-of-3 |
| 2c | 2c-coupling-gate | coupling_gate (+ dated screen) | judged, best-of-3 |
| 2c'' | 2c-cluster-gate | cluster_gate (screen → check_coupling) | judged |
| 2d | restatement_gate | restatement_gate | judged, 1 vote |
| 3b | 3b-blurb-variety | blurb_variety (blurbs + observations) | deterministic |
| 3d | 3d-observation-overlap | observation_overlap (observation vs own claim) | deterministic |
| 4 | 4-edge-gate | edge_gate (factors) | judged, escalate to 2 |
| 5 | prior_gate | prior_gate | judged, median of votes |
| 6 | blurb_gate | blurb_gate | judged, 1 vote |
| 7 | evidence_gate | evidence_gate (single factor) | judged, escalate to 3 |
| 8 | gate_text_gate | gate_text_gate | judged, escalate to 2 |
| — | final verification | all of the above re-run on changed items | |

## Per-gate inventory

### Local gates (one item, no graph geometry beyond the item itself)

These select by a local rule and read nothing about where the item sits
in the graph. They need no change for non-radial graphs.

| gate | function | items selected | inputs the judge sees |
|------|----------|----------------|-----------------------|
| **negation** | near-paraphrase / near-negation between an edge's endpoints (token Jaccard ≥ 0.85) | every causal edge | the two propositions |
| **dangling** | demonstrative references that cannot be resolved from the claim alone | every node but H | one proposition |
| **verdict** | causal-denial constructions ("was not caused by…", "…rather than…") | every node but H | one proposition |
| **restatement_gate** | is the source a restatement of the target (causal) / same-level paraphrase (strict + constitutive part↔whole) | every edge + every (part, whole) pair of an operator-bearing conjunction | the two propositions |
| **edge_gate** (factors) | judge recovers UP and DOWN from the two-clause relation; ±1 band (`FACTOR_BIN_TOL`, all factor gates), direction, restatement, addresses_cause | every causal edge that has reason text | source prop, target prop, relation text |
| **gate_text_gate** | judge, told the gate holds, recovers the GATED factor pair | every (gate, source, target) in `graph["gates"]` with text | gate prop as context, source/target props, gated text |
| **prior_gate** | judge grades the starting-credence blurb; median within ±0.2 of gold | every node with a blurb (H included) | claim + blurb |
| **evidence_gate** | judge recovers the single odds factor (observed-true) from fact + "Given this" clause | every node with evidence and `p_if` | claim, observation, effect clause |
| **blurb_gate** | does the blurb's stance rest on one of the node's listed causes | every blurbed node that has ≥ 1 parent (edges + conjunction sources); roots skipped | blurb + the parents' propositions |

Note on blurb_gate: the parent list comes from raw `graph["edges"]`, so
H appears as a cause for H's children. Direction is correct either way.

### Set / pair gates (geometry decides what is compared)

#### coparent_gate — `run_coparent_gate` / `coparent_sets`

- **Function.** For one target, are its parent claims marginally
  independent (no shared warrant, no shared event/condition) with the
  target left unsettled? Best-of-3; a dependent vote must name ≥ 2
  parent ids.
- **Selection.** Every node with ≥ 2 causal parents or conjunction
  members, minus that target's conjunction members (parts of one rule
  are deliberately co-dependent), minus any set whose every pair is
  *licensed*. A pair is licensed (told to the judge as "already linked",
  and dependent votes naming only licensed pairs are discounted) when
  one parent reaches the other over links, or they share an ancestor
  over links (`licensed_coparent_pairs`).
- **Radial assumption.** Links drop H's outgoing edges, so H is never
  an ancestor and never reaches anything. Consequences on a non-radial
  graph:
  - `H → E1`, `H → T`, `E1 → T`: H and E1 are co-parents of T. The pair is
    unlicensed (reach[H] = ∅, anc[E1] lacks H) and the judge is asked to
    certify that H and its own direct effect are independent. False
    failure guaranteed whenever E1's text engages H.
  - `H → E1`, `H → E2`, `E1 → T`, `E2 → T`: E1 and E2 are co-parents of
    T, both effects of H, marginally dependent through H; unlicensed →
    false failures.
  - Side effect `A → S ← B` with A, B both causes of H: A and B are
    genuine marginally independent co-parents of S. Correct as is.
  - The rubric itself ("their only intended connection is that they act
    on the same outcome") is written for parallel causes; for an
    effect-side target the parents may be H and a co-cause (fine) or two
    descendants of H (not fine, see above).

#### undercut_gate — `run_undercut_gate` / `undercut_families`

- **Function.** The gated edge's source and its gate(s) must be
  marginally independent (co-parents of the latent splice); effect-aware
  rubric via `gating.effect_of`. Best-of-3.
- **Selection.** Every edge with a `gate_id`; members = source +
  gates; the target is shown as context.
- **Radial assumption.** None. Local to the family. Matches the pf 1.x
  ruling (gate ⟂ source marginally; gate sub-graphs disjoint).

#### prop_variety (deterministic) — `qc.prop_variety`

- **Function.** Unlinked propositions must not share an invented
  entity or a ≥ 4-token content run. Failure needs cross-branch AND a
  strong signal; otherwise a warning (not repaired).
- **Selection.** All unordered pairs over the glossary minus H, except:
  one reaches the other over links; shared ancestor over links;
  conjunction members; undercut-family head pairs; entities/windows in
  ≥ 4 propositions (topical furniture); phrases in the topic texts.
- **Cross-branch** = different strand components (undirected, H removed).
- **Radial assumptions.**
  - H as a cut vertex is a *deliberate* ruling for anchors: cause × effect
    and effect × effect pairs are checked and are cross-branch, so a
    shared entity fails. (Intended: effects must not inherit a cause's
    furniture.)
  - On a non-radial graph the components with H removed can merge: a
    side effect fed by causes from two strands (`A → S ← B`), a co-cause
    of an effect that is also an ancestor of H, or an effect fed from
    the cause side (`A → E`) all join components. Every pair in a merged
    component is "same strand" → warning only → the net goes blind
    exactly where strands got wired together. Degenerate case: one
    giant component, zero failures.

#### coupling_gate — `run_coupling_gate` / `coupling_candidates`

- **Function.** Two propositions in different strands must be mutually
  uninformative except through the claim where the strands meet.
  Best-of-3 on anchor-signalled pairs; dated-only pairs go through a
  per-node screen first.
- **Selection.** All pairs over the glossary minus H that are NOT: linked
  by reach; sharing an ancestor; conjunction members; `sib_pairs` (any
  two sources of one target over raw edges + conjunctions, the
  coparent gate's jurisdiction); undercut head pairs — AND that carry a
  signal (shared entity / 4-gram / ≥ 3 informative tokens / both dated).
- **Meet.** `_meet(a, b)`: the least common node in `reach[a] ∩ reach[b]`;
  falls back to H when the reaches do not intersect.
- **Radial assumptions.**
  - The prompt describes the meet as "the outcome both strands
    eventually act on". For any pair containing an effect-side node that
    is false: for cause A and effect E (`A → H → E`) H *acts on* E; for two
    effects E1, E2 of H, H is their common cause. The exemption clause
    ("tension running entirely through the meeting claim") still names
    the right node, but the causal framing is wrong and the judge is
    reasoning about the wrong direction.
  - The fallback meet = H is also used when the two nodes never meet at
    all (a side-effect chain vs an unrelated cause; two nodes in disjoint
    effect cones), so the judge is told they share an outcome they do
    not share.
  - A cause-side node that feeds an effect directly (`A → E` with
    `A → H`) is reach-linked → exempt. Fine.

#### cluster_gate — `run_cluster_gate` / `strands.cluster_pairs`

- **Function.** Anchor-free screen: dump two whole strands, ask for
  suspected cross-cluster pairs with a named carrier; each flagged pair
  is confirmed by `check_coupling`.
- **Selection.** Every pair of strands from `strands.strand_map` whose members
  are annotated (cause strands, effect strands, minted gate node
  strands). Meet = H for every pair except (host branch, its own
  gate node strand), whose meet is the gated edge's target and which
  carries the sanctioned-engagement hint. Stage-1 overlap notes ride as
  hints. Nodes outside every strand are silently absent.
- **Radial assumptions.**
  - Meet = H for cause × effect and effect × effect strand pairs: same
    framing problem as the coupling gate, at cluster scale.
  - Cross-strand edges exist on non-radial graphs: a side effect S is
    folded into the strand of its first-found cause-side anchor only
    (`top_level_branches`, `break` on first match), so a second cause
    `B → S` in another strand is a real edge between two "independent"
    clusters. The screen is told the clusters are independent, flags
    (B, S), and the confirmer `check_coupling` runs WITHOUT the
    geometry exemptions `coupling_candidates` applies — so a genuinely
    linked pair is confirmed as coupled and repaired. Same for an effect
    E fed from the cause side (`A → E`): A's strand × E's strand.
  - Effect strands are "d-separated given H" (`d_separated_child_groups`),
    but marginally dependent through H; the screen prompt's "mutually
    uninformative" is only true conditional on H.

#### blurb_variety (deterministic) — `qc.blurb_variety`

- **Function.** The same named source must not vouch for two claims
  (failure); two blurb cores sharing a ≥ 4-gram fail for co-parent pairs
  and warn otherwise. Since the VE redesign the observation texts are
  included (`nid:evidence` keys; a node's own blurb × observation pair is
  excluded).
- **Selection.** All blurb/observation pairs; strictness from
  `multi_parent_targets` (raw edges + conjunctions).
- **Radial assumption.** None in selection. The "co-parent" strict
  scope inherits the coparent-gate caveat only in the sense that two
  effects of H feeding one target count as co-parents (that is correct
  here: their *attestations* must still differ).

#### stale_blurb_frames (deterministic, final pass only)

Blurbs whose quoted frame no longer matches the proposition after a
repair. Local.

## Summary of exposure

| gate | exposure to non-radial graphs |
|------|-------------------------------|
| negation, dangling, verdict, restatement, edge, gate_text, prior, evidence, blurb_gate, undercut, blurb_variety, stale frames | none (local selection) |
| coparent_gate | **licensing misses pairs connected through H** (H + its effect as co-parents; two effects of H as co-parents) → false failures |
| prop_variety | H-removed components merge on non-radial graphs → failures demoted to warnings → net blind |
| coupling_gate | meet framing wrong for effect-side participants; fallback meet = H for pairs that never meet |
| cluster_gate | meet framing wrong; **cross-strand edges inside "independent" clusters, confirmer skips geometry exemptions** → false failures; effect strands only conditionally independent |

The one geometric choice behind most of the exposure is the H cut-vertex
rule in `_evidence_geometry` (drop H's outgoing links). It was a
deliberate anchor-sharing ruling for the radial case: effects must not
inherit a cause's furniture through H. It is being reused as the
dependence-licensing rule for judged gates, where marginal dependence
through H is real and the generator now produces the shapes that
exercise it.

## Decisions taken on this inventory (2026-10-08)

1. **Full DAG everywhere.** The H cut-vertex rule is gone: `_evidence_geometry`
   links every edge and walks H. Cause × effect pairs are reach-linked, two
   effects share H as an ancestor — licensed for the co-parent gate, never
   coupling candidates, exempt from `prop_variety`. The exposure rows for
   `coparent_gate` and the cross-strand-edge case of `cluster_gate` above are
   closed by this.
2. **Strands from `metadata.cluster`.** `chunking.cluster_strands` replaces the
   d-separation grouping whenever the document carries pf's tags (one strand
   per integer tag; gate sub-clusters stay minted strands; a strand can be
   `mixed`). `prop_variety` takes the strand map as its cross-strand criterion.
   The component-merge exposure is closed by this.
3. **Side-aware framings.** `PairGeometry.meet` returns the nearest node both
   reach or None; `check_coupling` frames "shared outcome" or "unrelated"
   (`coupling_system`). The strand screen tags claims UPSTREAM / DOWNSTREAM /
   ASIDE and is told which connections are designed. The confirmer skips
   geometry-exempt pairs and uses the pair's own meet. The meet-framing rows
   above are closed by this.
4. **Blurb gates retire under the factors semantics.** `prior_gate` and
   `blurb_gate` were removed with the 0.x mode. New `observation_gate` (step 5c):
   a claim's fact on file must not rest on any linked claim (edge partners,
   constitutive fellows, gates on its edges). Since 2026-10-13 it also asks
   whether the observation merely re-asserts its OWN claim
   (`restates_claim`, failure kind `restates_claim`, routed to evidence
   regeneration), so it covers EVERY evidence node, linked claims or not;
   the zero-call `observation_overlap` screen (step 3d) flags an
   observation repeating its claim's distinctive wording.
