from copy import deepcopy
import json

from orchestrator.failure_atlas_registry import agent_evidence, load_reports, publish_report
from orchestrator.state_store import StateStore


RUN_IDS = ("00000000-0000-0000-0000-000000000001", "00000000-0000-0000-0000-000000000002")


def recorded_report():
    def metric(mean):
        return {"n_valid_images": 18, "mean": mean, "image_bootstrap_95": [mean, mean]}

    models = []
    for i in range(2):
        models.append({
            "diagnostic_id": str(i + 1) * 64, "run_id": RUN_IDS[i], "evaluation_id": str(i) * 24,
            "checkpoint_sha256": str(i + 3) * 64, "retention_id": str(i + 5) * 64,
            "model_source_sha256": "b" * 64, "inference_config_sha256": "c" * 64,
            "learning_seed": 100 + i, "status": "COMPLETE", "endpoints": {},
            "slices": {"logical/fragmented": {"n_images": 18, "n_regions": 18,
                "metrics": {"coverage": metric(.1 + i * .1), "pixel_ap": metric(.7), "success": metric(0),
                            "spill": metric(.001), "positive_pixel_fraction": metric(.2)}}},
            "case_index": "PRIVATE",
        })
    return {
        "status": "COMPLETE", "protocol": "fdami-v1", "implementation_sha256": "d" * 64,
        "incumbent_revision": 8, "identity": {"cohort_id": "e" * 64, "sample_set_sha256": "f" * 64},
        "models": models, "pairs": [
            {"a": models[0]["diagnostic_id"], "b": models[1]["diagnostic_id"], "comparability": "VERIFIED",
             "slices": {"logical/fragmented": {"n_common_images": 18, "n_valid_success_images": 18,
              "success_counts": {"a_only": 0, "b_only": 0, "both": 0, "neither": 18},
              "b_minus_a": {"coverage": metric(.1), "pixel_ap": metric(0)}}}},
        ],
        "case_scores": ["PRIVATE"],
    }


def test_report_persists_after_retirement_and_agent_export_is_bounded(tmp_path):
    store = StateStore(tmp_path / "lab.db")
    report = recorded_report()
    report_id = publish_report(store, report, track=False)
    assert publish_report(store, deepcopy(report), track=False) == report_id
    with store.connect() as db:
        db.execute("INSERT INTO settings(name,value) VALUES(?,?)",
                   ("artifact_retention:" + RUN_IDS[0], json.dumps({"status": "ARCHIVED_METRICS_ONLY"})))
    reader = StateStore(store.path, read_only=True)
    registered, = load_reports(reader)
    assert registered["report_id"] == report_id
    assert registered["models"][0]["artifact_status"] == "ARCHIVED_METRICS_ONLY"
    assert registered["models"][0]["slices"]["logical/fragmented"]["metrics"]["coverage"]["mean"] == .1
    assert len(registered["hypotheses"]) == 2
    assert all(h["status"] == "HYPOTHESIZED" and h["evidence_for"][0]["report_id"] == report_id
               for h in registered["hypotheses"])
    evidence = agent_evidence(reader)
    assert evidence["reports"][0]["report_id"] == report_id
    assert evidence["reports"][0]["slices"]["logical/fragmented"]["models"][0]["n_images"] == 18
    assert "PRIVATE" not in json.dumps(evidence)
    assert len(json.dumps(evidence).encode()) < 24_000


def test_export_rejects_incomplete_report_and_limits_history(tmp_path):
    import pytest

    store = StateStore(tmp_path / "lab.db")
    report = recorded_report()
    with pytest.raises(ValueError, match="complete"):
        publish_report(store, dict(report, status="FAILED"), track=False)
    for revision in range(5):
        publish_report(store, dict(report, incumbent_revision=revision), track=False)
    evidence = agent_evidence(store)
    assert len(evidence["reports"]) == 2
    assert [entry["incumbent_revision"] for entry in evidence["reports"]] == [4, 3]


def test_publication_tracks_aggregate_on_each_originating_run(tmp_path, monkeypatch):
    import sys
    import types

    from orchestrator.mlflow_tracker import sync_outbox

    store = StateStore(tmp_path / "lab.db")
    for run_id in RUN_IDS:
        store.create_run("hypothesis", "candidate", "juice_bottle", run_id=run_id)
        store.set_mlflow_id(run_id, "mlflow-" + run_id)
    report_id = publish_report(store, recorded_report())
    assert len(store.pending_tracking()) == 2

    artifacts = []

    class Client:
        def __init__(self, **kwargs):
            pass

        def log_dict(self, run_id, data, path):
            artifacts.append((run_id, data, path))

    mlflow = types.ModuleType("mlflow")
    mlflow.set_tracking_uri = lambda _: None
    tracking = types.ModuleType("mlflow.tracking")
    tracking.MlflowClient = Client
    monkeypatch.setitem(sys.modules, "mlflow", mlflow)
    monkeypatch.setitem(sys.modules, "mlflow.tracking", tracking)
    assert sync_outbox(store)["delivered"] == 2
    assert {run_id for run_id, _, _ in artifacts} == {"mlflow-" + run_id for run_id in RUN_IDS}
    assert {path for _, _, path in artifacts} == {f"failure_atlas/{report_id}.json"}
    assert "PRIVATE" not in json.dumps(artifacts)
    publish_report(store, recorded_report())
    assert store.pending_tracking() == []


def test_scientific_memory_contains_bounded_failure_atlas(tmp_path):
    from orchestrator.model_registry import scientific_memory

    store = StateStore(tmp_path / "lab.db")
    report_id = publish_report(store, recorded_report(), track=False)
    context = scientific_memory(store)["research_decisions"]
    assert context["failure_atlas"]["reports"][0]["report_id"] == report_id
    assert "PRIVATE" not in json.dumps(context["failure_atlas"])


def test_atlas_dashboard_shows_aggregate_and_hypotheses(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    store = StateStore(tmp_path / "lab.db")
    publish_report(store, recorded_report(), track=False)
    monkeypatch.setenv("LOCO_LEDGER", str(store.path))
    rendered = AppTest.from_string(
        "from dashboard.failure_atlas import failure_atlas_view\nfailure_atlas_view(None)"
    ).run()
    assert not rendered.exception
    assert any(item.label == "Failure Atlas" for item in rendered.expander)
    assert any(item.label == "Diagnostic model" for item in rendered.selectbox)
    assert any("HYPOTHESIZED" in item.value for item in rendered.markdown)
    assert "PRIVATE" not in str(rendered)


def test_human_alarm_selector_uses_authenticated_case_receipt(tmp_path, monkeypatch):
    import hashlib
    import pytest
    from dashboard.data_access import real_normal_alarm_indices

    monkeypatch.setenv("LOCO_RUNTIME", str(tmp_path))
    run_id = RUN_IDS[0]
    output = tmp_path / "jobs" / run_id / "feedback" / ("1" * 24)
    output.mkdir(parents=True)
    cases = [
        {"case_index": 0, "category": "good", "image_score": .5},
        {"case_index": 1, "category": "good", "image_score": .6},
        {"case_index": 2, "category": "logical_anomalies", "image_score": 1},
    ]
    path = output / "case_scores.json"
    path.write_text(json.dumps(cases))
    receipt = {"run_id": run_id, "evaluation_id": output.name, "metrics": {
        "dev_real/normal_only_threshold": .5, "dev_real/normal_false_positives": 1,
    }, "cache_artifact_hashes": {"case_scores.json": hashlib.sha256(path.read_bytes()).hexdigest()}}
    assert real_normal_alarm_indices(receipt) == [1]
    path.write_text("[]")
    with pytest.raises(ValueError, match="hash"):
        real_normal_alarm_indices(receipt)


def test_case_preview_is_bound_to_exact_retained_receipt(tmp_path, monkeypatch):
    import pytest

    from dashboard.data_access import atlas_preview_receipt
    from orchestrator.model_registry import canonical, event

    store = StateStore(tmp_path / "lab.db")
    monkeypatch.setenv("LOCO_LEDGER", str(store.path))
    model = recorded_report()["models"][0]
    report = recorded_report()
    feedback = {
        "evaluation_id": model["evaluation_id"], "checkpoint_sha256": model["checkpoint_sha256"],
        "source_sha256": model["model_source_sha256"], "cache_identity": "c" * 64,
        "cache_artifact_hashes": {"case_scores.json": "d" * 64},
    }
    model["diagnostic_id"] = canonical({
        "replay_version": report["protocol"], "run_id": model["run_id"], "cache_identity": feedback["cache_identity"],
        "cohort_id": report["identity"]["cohort_id"], "replay_sha256": report["implementation_sha256"],
    })
    retained = {
        "retention_id": model["retention_id"], "cohort_id": report["identity"]["cohort_id"],
        "hashes": {"evaluation.json": canonical(feedback), "case_scores.json": "d" * 64},
    }
    with store.connect() as db:
        event(db, "REAL_DEVELOPMENT_FEEDBACK", feedback, model["run_id"])
        event(db, "MODEL_RETAINED", retained, model["run_id"])
    assert atlas_preview_receipt(model, report)["run_id"] == model["run_id"]
    with store.connect() as db:
        event(db, "REAL_DEVELOPMENT_FEEDBACK", dict(feedback, cache_artifact_hashes={"case_scores.json": "0" * 64}),
              model["run_id"])
    with pytest.raises(ValueError, match="receipt differs"):
        atlas_preview_receipt(model, report)
