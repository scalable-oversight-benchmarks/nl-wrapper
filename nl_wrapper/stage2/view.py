"""What a repair route reads of a stage-2 run (`RepairView`): the state and
the operations of a `Decoration` that the routes (`routes`, `text_routes`)
and the fix builders (`fixes`) use. A route takes one and reads it
directly; anything that offers these names (a test's fake run too) can be
routed."""
from typing import Protocol


class RepairView(Protocol):
    # the case
    graph: dict               # the skeleton
    glossary: dict            # {claim: proposition}, the hypothesis's included
    claims: set               # every claim id
    hyp_id: str
    planned: dict             # {slot: its stage-1 entry}
    relations: dict           # {(source, target): account}
    evidence_texts: dict      # {claim: report fields}
    workers: int
    # the graph's tables (`Decoration.index_graph`)
    emap: dict                # {(source, target): edge}
    narr: dict                # {(source, target): the claim that narrates it}
    gate_keys: dict           # {(gate, source, target): gate}
    parts_of: dict            # {whole: its parts}
    conj_pairs: set           # (part, whole) links
    mpt: list                 # co-parent sets
    ufam: dict                # gate families
    iso_ctx: dict             # isolation contexts
    iso_anc: dict
    linked_of: dict           # {claim: its linked claims}
    cl_reads: dict            # what the cluster check's judgment reads
    def_reads: dict           # what the definition check's judgment reads
    cause_ids: dict           # the cause-order check's causes per outcome
    conflict_hints: dict      # the entity register's "cannot both hold" hints
    topic: object             # the debate (its `world` is the setting)
    premise_rewrites: dict    # claims rewritten to state a missing fact (D-200)
    premise_undone: set       # {frozenset((claim, claim))}: such rewrites undone

    def must_read(self, e): ...
    def nrole(self, s, t): ...
    def vbase(self, k): ...
    def repair_cost(self, nid): ...
    def repair_key(self, nid): ...
    def repair_pick(self, nodes): ...
    def restore_text(self, key, text): ...
    def glossary_now(self): ...
    def group_items(self, items, groups): ...
    def regen_texts(self, fb, only, **kw): ...
    def repair_keep(self, nodes): ...
    def repair_rest(self, nodes): ...
    def claim_rank(self, n): ...
