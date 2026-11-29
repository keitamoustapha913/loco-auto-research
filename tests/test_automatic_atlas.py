import json
from pathlib import Path

import numpy as np

from benchmark.failure_atlas import measure_case, paired_summary
from orchestrator import automatic_atlas as atlas
from orchestrator.model_registry import event, RESEARCH_PREFIX
from orchestrator.state_store import StateStore


def test_counts_individual_regions_even_when_neither_model_finds_every_region():
    first = np.zeros((3, 4), bool)
    second = np.zeros((3, 4), bool)
    first[0, 0] = second[2, 2] = True
    a = measure_case(first.astype(float), [first, second], (3, 4), "logical", .5, 1.)
    b = measure_case(second.astype(float), [first, second], (3, 4), "logical", .5, 1.)
    pair = paired_summary({i: a for i in range(5)}, {i: b for i in range(5)}, {}, {})["logical"]
    assert pair["success_counts"]["neither"] == 5
    assert pair["region_outcomes"] == {"regressed": 5, "recovered": 5, "both_detected": 0, "both_missed": 0}


def test_pin_keeps_old_revision_and_unavailable_is_reused(tmp_path, monkeypatch):
    (tmp_path / "controller").mkdir()
    store = StateStore(tmp_path / "controller/experiments.sqlite")
    with store.connect() as db:
        event(db, "MODEL_RETAINED", {"retention_id": "a" * 64, "run_id": "old"})
        db.execute("INSERT INTO settings(name,value) VALUES(?,?)",
                   (RESEARCH_PREFIX + "d" * 64, json.dumps({"retention_id": "a" * 64, "revision": 4, "category": "juice_bottle"})))
    pin = atlas.pin_incumbents(store, "challenger", "campaign")
    with store.connect() as db:
        db.execute("UPDATE settings SET value=? WHERE name LIKE 'research_incumbent:%'",
                   (json.dumps({"retention_id": "b" * 64, "revision": 5, "category": "juice_bottle"}),))
    assert atlas.pin_incumbents(store, "challenger", "campaign") == pin
    assert pin["heads"]["d" * 64]["revision"] == 4
    calls = []

    def missing(*args, **kwargs):
        calls.append(1)
        raise FileNotFoundError("/private/case/map.npy")

    monkeypatch.setattr(atlas, "_comparison", missing)
    summary = {"status": "COMPLETE_COMPATIBLE_DEVELOPMENT", "evaluation_id": "e" * 24}
    a = atlas.compare_feedback(tmp_path, store, "challenger", summary, pin, deadline_seconds=10)
    b = atlas.compare_feedback(tmp_path, store, "challenger", summary, pin, deadline_seconds=10)
    assert a == b and len(calls) == 1
    assert a["status"] == "UNAVAILABLE" and a["reason"] == "ARTIFACT_MISSING"
    assert "/private/" not in json.dumps(atlas.recent_comparisons(store))


def test_completed_report_has_private_details_and_crash_recovery(tmp_path, monkeypatch):
    from orchestrator.failure_atlas_registry import agent_evidence, load_reports
    from test_failure_atlas_registry import RUN_IDS, recorded_report

    (tmp_path / "controller").mkdir()
    store = StateStore(tmp_path / "controller/experiments.sqlite")
    for run_id in RUN_IDS:
        store.create_run("h", "m", "juice_bottle", run_id=run_id)
    calls = []

    def measured(*args):
        calls.append(1)
        return recorded_report(), [{"case_index": 0, "classification": "private annotation"}]

    monkeypatch.setattr(atlas, "_comparison", measured)
    run_id = RUN_IDS[1]
    pin = {"campaign_id": "test", "heads": {}}
    summary = {"status": "COMPLETE_COMPATIBLE_DEVELOPMENT", "evaluation_id": "1" * 24}
    first = atlas.compare_feedback(tmp_path, store, run_id, summary, pin, deadline_seconds=10)
    record, = load_reports(store)
    assert first["status"] == "COMPLETE"
    assert atlas.load_private_details(tmp_path, record) == [{"case_index": 0, "classification": "private annotation"}]
    assert "private annotation" not in json.dumps(agent_evidence(store))
    assert "private_details_sha256" not in json.dumps(agent_evidence(store))
    with store.connect() as db:
        db.execute("DELETE FROM events WHERE kind=?", (atlas.OUTCOME_EVENT,))
    # Crash between report commit and the lightweight outcome must reuse the exact report.
    again = atlas.compare_feedback(tmp_path, store, run_id, summary, pin, deadline_seconds=10)
    assert first == again and len(calls) == 1
    assert len(load_reports(store)) == 1


def test_inflight_pin_protects_both_checkpoints_only_until_outcome(tmp_path):
    from orchestrator.campaign_state import CampaignState
    from test_time_campaigns import simple

    store = StateStore(tmp_path / "lab.db")
    campaigns = CampaignState(store)
    cid = campaigns.create(simple("new"))
    campaigns.update(cid, active_run_id="candidate")
    with store.connect() as db:
        event(db, atlas.PIN_EVENT, {"campaign_id": cid, "heads": {"cohort": {"run_id": "old"}}}, "candidate")
        assert atlas.pending_artifact_runs(db) == {"old", "candidate"}
        event(db, atlas.OUTCOME_EVENT, {"status": "UNAVAILABLE"}, "candidate")
        assert not atlas.pending_artifact_runs(db)


def test_historical_recovery_respects_withdrawn_incumbents(tmp_path):
    store = StateStore(tmp_path / "lab.db")
    cohort = "d" * 64
    with store.connect() as db:
        event(db, "RESEARCH_INCUMBENT_SELECTED",
              {"cohort_id": cohort, "category": "juice_bottle", "retention_id": "a" * 64, "revision": 2}, "old")
        event(db, "RESEARCH_INCUMBENT_UNAVAILABLE", {"cohort_id": cohort})
        event(db, "REAL_DEVELOPMENT_FEEDBACK", {"evaluation_id": "e" * 24}, "challenger")
        event(db, "RESEARCH_INCUMBENT_SELECTED",
              {"cohort_id": cohort, "category": "juice_bottle", "retention_id": "b" * 64, "revision": 3}, "later")
    assert atlas.existing_pin(store, "challenger", "campaign", evaluation_id="e" * 24)["heads"] == {}


def test_operator_backfill_can_retry_temporary_busy_receipt(tmp_path, monkeypatch):
    from test_failure_atlas_registry import RUN_IDS, recorded_report

    (tmp_path / "controller").mkdir()
    store = StateStore(tmp_path / "controller/experiments.sqlite")
    for run_id in RUN_IDS:
        store.create_run("h", "m", "juice_bottle", run_id=run_id)
    pin = {"campaign_id": "test", "heads": {}}
    summary = {"status": "COMPLETE_COMPATIBLE_DEVELOPMENT", "evaluation_id": "b" * 24}
    first = atlas.compare_feedback(tmp_path, store, RUN_IDS[1], summary, pin, deadline_seconds=0)
    assert first["reason"] == "REPLAY_BUDGET_OR_CANCELLED"
    monkeypatch.setattr(atlas, "_comparison", lambda *args: (recorded_report(), []))
    assert atlas.compare_feedback(tmp_path, store, RUN_IDS[1], summary, pin, deadline_seconds=10) == first
    retry = atlas.compare_feedback(tmp_path, store, RUN_IDS[1], summary, pin, deadline_seconds=10, retry_temporary=True)
    assert retry["status"] == "COMPLETE"
