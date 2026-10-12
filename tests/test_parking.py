"""Repair parking (T-J7): an item still failing the SAME violation kind
after PARK_AFTER (=2) routed healing repairs is parked — no further
repairs, shipped as a named `parked_residuals` entry, and the healing loop
halts once everything left is parked. Independent text changes unpark with
a clean ledger. Offline."""
from nl_wrapper import decoration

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
    r = decoration.Ratchet()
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
    r = decoration.Ratchet()
    key = ("blurb", "node-1")
    r.route_or_park(key, {"prior_gate"}, "t0")
    r.route_or_park(key, {"prior_gate"}, "t0")
    # a NEW kind alongside the exhausted one still routes (the stale_frame
    # repair is required — e.g. the item's proposition was rewritten)
    assert r.route_or_park(key, {"prior_gate", "stale_frame"}, "t0")
    assert not r.is_parked(key)


def test_ratchet_unparks_on_independent_text_change():
    r = decoration.Ratchet()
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
    r = decoration.Ratchet()
    key = ("blurb", "node-1")
    for _ in range(3):
        r.route_or_park(key, {"prior_gate"}, "t0")
    assert r.is_parked(key)
    r.begin_round(set())            # healed (or the flag was judge noise)
    assert not r.is_parked(key) and r.parked_summary() == []


# ── pipeline: park -> halt -> named residual ───────────────────────────────

