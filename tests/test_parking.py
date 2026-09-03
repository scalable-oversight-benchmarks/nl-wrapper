"""Repair parking (T-J7): an item still failing the SAME violation kind
after PARK_AFTER (=2) routed healing repairs is parked — no further
repairs, shipped as a named `parked_residuals` entry, and the healing loop
halts once everything left is parked. Independent text changes unpark with
a clean ledger. Offline."""
from nl_wrapper import pipeline
from nl_wrapper.client import LLMClient
from nl_wrapper.schemas import PriorEstimate

GRAPH = {"nodes": [
            {"id": "hypothesis", "ntype": "hypothesis", "prior": 0.5, "label": "hypothesis",
             "desc": "", "x": 0, "y": 0},
            {"id": "node-1", "ntype": "ordinary", "prior": 0.4,
             "label": "node-1", "desc": "", "x": 0, "y": 0},
            {"id": "node-2", "ntype": "ordinary", "prior": 0.3,
             "label": "node-2", "desc": "", "x": 0, "y": 0}],
         "edges": [{"id": "e1", "source": "node-1", "target": "hypothesis",
                    "etype": "defeas", "lr": 3.0, "label": ""},
                   {"id": "e2", "source": "node-2", "target": "node-1",
                    "etype": "defeas", "lr": 2.0, "label": ""}]}


# ── unit: the ratchet's parking ledger ─────────────────────────────────────

def test_ratchet_parks_after_two_same_kind_attempts():
    r = pipeline._Ratchet()
    key = ("blurb", "node-1")
    assert r.route_or_park(key, {"prior_gate"}, "t0")      # attempt 1
    assert r.route_or_park(key, {"prior_gate"}, "t0")      # attempt 2
    assert not r.route_or_park(key, {"prior_gate"}, "t0")  # parks
    assert r.is_parked(key)
    assert not r.route_or_park(key, {"prior_gate"}, "t0")  # stays parked
    s = r.parked_summary()
    assert s == [{"item": key, "text": "t0",
                  "attempts": {"prior_gate": 2}}]


def test_ratchet_new_kind_keeps_routing():
    r = pipeline._Ratchet()
    key = ("blurb", "node-1")
    r.route_or_park(key, {"prior_gate"}, "t0")
    r.route_or_park(key, {"prior_gate"}, "t0")
    # a NEW kind alongside the exhausted one still routes (the stale_frame
    # repair is required — e.g. the item's proposition was rewritten)
    assert r.route_or_park(key, {"prior_gate", "stale_frame"}, "t0")
    assert not r.is_parked(key)


def test_ratchet_unparks_on_independent_text_change():
    r = pipeline._Ratchet()
    key = ("blurb", "node-1")
    for _ in range(2):
        r.route_or_park(key, {"prior_gate"}, "t0")
    r.route_or_park(key, {"prior_gate"}, "t0")             # parks
    assert not r.maybe_unpark(key, "t0")                   # same text: no
    assert r.maybe_unpark(key, "COLLATERALLY REWRITTEN")
    assert not r.is_parked(key)
    # fresh ledger: two new attempts before parking again
    assert r.route_or_park(key, {"prior_gate"}, "NEW")


def test_ratchet_unparks_when_no_longer_flagged():
    r = pipeline._Ratchet()
    key = ("blurb", "node-1")
    for _ in range(3):
        r.route_or_park(key, {"prior_gate"}, "t0")
    assert r.is_parked(key)
    r.begin_round(set())            # healed (or the flag was judge noise)
    assert not r.is_parked(key) and r.parked_summary() == []


# ── pipeline: park -> halt -> named residual ───────────────────────────────

def test_persistent_same_kind_failure_parks_and_halts():
    """node-1's blurb fails the prior band on EVERY judgment and every
    regen reproduces the failure: two healing repairs burn, the third
    round parks it and halts the loop early."""
    base = pipeline.oracle_mock(GRAPH)
    regen_calls = []

    def stub(kind, schema, system, user):
        out = base(kind=kind, schema=schema, system=system, user=user)
        if kind == "prior_blurbs":
            if "REVISION FEEDBACK" in user:
                regen_calls.append(user)
            for b in out.blurbs:
                if b.node_id == "node-1":
                    b.blurb += " XMARK"        # the marker survives regens
        if kind == "qc_prior" and "XMARK" in user:
            return PriorEstimate(probability=0.99)   # always off-band
        return out

    res = pipeline.run(LLMClient(mock=stub), GRAPH, qc_rounds=6,
                       log=lambda *a, **k: None)
    qr = res["qc"]
    # step-5 repair + heal:2 + heal:3 routed; heal:4 parked instead
    assert len(regen_calls) == 3
    hr = [qr[f"pass-{i}"]["healing"] for i in (2, 3, 4)]
    assert all(h is not None for h in hr) and "pass-5" not in qr
    assert hr[0]["parked"] == [] and hr[1]["parked"] == []
    assert hr[2]["halted"] == "all remaining findings parked"
    assert hr[2]["parked"] == ["blurb:node-1"]
    assert qr["qc_rounds"] == {"requested": 6, "run": 3}
    pr = qr["final"]["parked_residuals"]
    assert len(pr) == 1 and pr[0]["item"] == "blurb:node-1"
    assert pr[0]["attempts"] == {"prior_gate": 2}
    assert "XMARK" in pr[0]["text"]
    # verification stays honest: the parked failure is still on record
    assert qr["final"]["prior_gate"]["remaining"]
