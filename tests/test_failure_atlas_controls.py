import numpy as np
import pytest

from benchmark.failure_atlas_controls import (
    compare_normal_only_operating_points,
    fragment_ranks,
    ranking_summary,
)


def fixture(aligned):
    scores = np.zeros((12, 16), dtype=np.float32)
    region = np.zeros(scores.shape, dtype=bool)
    region[2:5, 2:5] = True
    region[7:10, 9:12] = True
    scores[region] = .75
    if not aligned:
        scores[2:5, 2:5] = 1
        scores[7:10, 9:12] = -1
    return scores, [region]


def test_rank_diagnostic_distinguishes_calibration_and_spatial_fixtures():
    uniform = ranking_summary([fragment_ranks(*fixture(True), threshold=.9)] * 7)
    uneven = ranking_summary([fragment_ranks(*fixture(False), threshold=.9)] * 7)
    assert uniform["fragmented"]["worst_fragment_auroc"]["mean"] == 1
    assert uniform["fragmented"]["within_annotation_rank_gap"]["mean"] == 0
    assert uniform["fragmented"]["mean_fragment_coverage"]["mean"] == 0
    assert uneven["fragmented"]["worst_fragment_auroc"]["mean"] == 0
    assert uneven["fragmented"]["within_annotation_rank_gap"]["mean"] == 1
    assert uneven["fragmented"]["area_matched_rank_gap"]["mean"] == 1
    assert uneven["fragmented"]["mean_fragment_coverage"]["mean"] == .5


def test_ties_are_half_and_other_annotations_are_excluded_from_background():
    scores, regions = fixture(True)
    other = np.zeros_like(regions[0])
    other[0, 0] = True
    scores[0, 0] = 5
    scores[regions[0]] = 0
    observed = fragment_ranks(scores, regions + [other], threshold=.9)
    assert observed["worst_fragment_auroc"] == .5
    assert observed["connected_auroc"] == 1


def test_normal_only_controls_hold_alarms_constant():
    calibration = {f"cal:{i}": .5 for i in range(20)}
    assessment = {f"test:{i}": .2 for i in range(20)}
    result = compare_normal_only_operating_points(calibration, assessment, baseline=.9)
    assert result["thresholds"] == {"baseline": .9, "alternative": .5}
    assert result["normal_alarms"] == {"baseline": 0, "alternative": 0}
    assert result["comparable"]
    with pytest.raises(ValueError, match="disjoint"):
        compare_normal_only_operating_points(calibration, calibration, baseline=.9)


def test_threshold_invariant_rank_for_fixed_heatmap():
    scores, regions = fixture(True)
    baseline = fragment_ranks(scores, regions, threshold=.9)
    alternative = fragment_ranks(scores, regions, threshold=.5)
    assert baseline["worst_fragment_auroc"] == alternative["worst_fragment_auroc"] == 1
    assert baseline["mean_fragment_coverage"] == 0
    assert alternative["mean_fragment_coverage"] == 1


def test_partial_controls_are_linked_and_export_no_case_rows(tmp_path):
    from copy import deepcopy
    import json

    from orchestrator.failure_atlas_registry import agent_evidence, publish_control, publish_report
    from orchestrator.state_store import StateStore
    from test_failure_atlas_registry import recorded_report

    store = StateStore(tmp_path / "lab.db")
    report = recorded_report()
    for model in report["models"]:
        model["slices"]["logical"] = {"n_images": 18, "n_regions": 18, "metrics": {}}
    published = publish_report(store, report, track=False)
    outcome = {
        "report_id": published, "diagnostic_id": "1" * 64, "implementation_sha256": "a" * 64,
        "status": "PARTIAL", "protocol": "fdami-frozen-controls-v1",
        "ranking": ranking_summary([fragment_ranks(*fixture(False), threshold=.9)] * 18),
        "calibration": {"status": "UNAVAILABLE", "n_original_calibration": 18, "n_original_assessment": 36},
        "case_indices": ["private-row"],
    }
    identity = publish_control(store, outcome)
    assert publish_control(store, deepcopy(outcome)) == identity
    source = agent_evidence(store)["reports"][0]["frozen_control"]
    assert source["control_id"] == identity
    assert source["calibration"]["status"] == "UNAVAILABLE"
    assert source["spatial_readout"] == "SUBSTANTIAL_AREA_MATCHED_RANK_GAP"
    assert "private-row" not in json.dumps(source)

    with pytest.raises(ValueError, match="linked"):
        publish_control(store, dict(outcome, diagnostic_id="2" * 64))

    forged = deepcopy(outcome)
    forged["ranking"]["spatial_readout"] = "AREA_MATCHED_RANK_GAP_INCONCLUSIVE"
    with pytest.raises(ValueError, match="differs"):
        publish_control(store, forged)

    forged = deepcopy(outcome)
    forged["ranking"]["n_logical_images"] += 1
    with pytest.raises(ValueError, match="counts differ"):
        publish_control(store, forged)


def test_normal_replay_split_preserves_disjoint_original_calibration():
    from hashlib import sha256
    from pathlib import Path
    from scripts.failure_atlas_normal import normal_split

    entries = [(Path(f"/approved/{i}"), {"path": f"juice_bottle/validation/good/{i:03}.png", "sha256": f"{i:064x}"})
               for i in range(54)]
    def digest(rows):
        return sha256("\n".join("/data/" + entry["path"] for _, entry in rows).encode()).hexdigest()

    receipt = {"development_calibration_count": 18, "normal_assessment_count": 36,
               "calibration_path_sha256": digest(entries[:18]), "assessment_path_sha256": digest(entries[18:])}
    calibration, assessment = normal_split(entries[::-1], receipt, set())
    assert calibration == entries[:20] and assessment == entries[20:]
    with pytest.raises(ValueError, match="overlap"):
        normal_split(entries, receipt, {entries[0][1]["sha256"]})
    with pytest.raises(ValueError, match="receipt"):
        normal_split(entries, dict(receipt, calibration_path_sha256="0" * 64), set())


def test_calibration_conclusion_requires_matched_safety_and_minimum_effect():
    from benchmark.failure_atlas_controls import calibration_readout

    controls = {"comparable": True, "thresholds": {"baseline": .9, "alternative": .7}}
    result = {"fragmented_coverage_delta": {"mean": .2, "image_bootstrap_95": [.01, .3]},
              "fragmented_spill_delta": {"mean": .001},
              "development_normal_alarms": {"baseline": 0, "alternative": 0}}
    assert calibration_readout(controls, result) == "COVERAGE_GAIN_WITH_MATCHED_CONTROLS"
    assert calibration_readout(dict(controls, comparable=False), result) == "NORMAL_CONTROLS_DIFFER"
    assert calibration_readout(dict(controls, saved_receipt_reproduction="MISMATCH"), result) == "ORIGINAL_RECEIPT_MISMATCH"
    assert calibration_readout(controls, dict(result, development_normal_alarms={"baseline": 0, "alternative": 1})) == "SAFETY_TRADE_OFF"
    assert calibration_readout(controls, dict(result, fragmented_coverage_delta={"mean": None, "image_bootstrap_95": None})) == "INSUFFICIENT_FRAGMENTED_IMAGES"
    result["fragmented_coverage_delta"] = {"mean": .01, "image_bootstrap_95": [0, .08]}
    assert calibration_readout(controls, result) == "TARGET_EFFECT_NOT_OBSERVED"


def test_published_normal_receipt_keeps_mismatch_and_is_not_hidden_by_partial(tmp_path):
    from copy import deepcopy
    from test_failure_atlas_registry import recorded_report, RUN_IDS
    from orchestrator.failure_atlas_registry import load_reports, publish_control, publish_report
    from orchestrator.state_store import StateStore

    store = StateStore(tmp_path / "lab.db")
    atlas = recorded_report()
    for model in atlas["models"]:
        model["normal_calibration"] = {
            "threshold": .9, "training_manifest_sha256": "e" * 64, "origin_run_id": RUN_IDS[0],
        }
        model["slices"]["logical"] = {"n_images": 18, "n_regions": 18, "metrics": {}}
        model["slices"]["normal"] = {"n_images": 47, "n_regions": 0, "metrics": {}}
    outcome = {
        "report_id": publish_report(store, atlas, track=False), "diagnostic_id": "1" * 64,
        "implementation_sha256": "a" * 64, "status": "COMPLETE", "protocol": "fdami-frozen-controls-v1",
        "ranking": ranking_summary([fragment_ranks(*fixture(False), threshold=.9)] * 18),
        "calibration": {
            "status": "COMPLETE", "readout": "ORIGINAL_RECEIPT_MISMATCH",
            "thresholds": {"baseline": .9, "alternative": .7},
            "normal_alarms": {"baseline": 1, "alternative": 1},
            "development_normal_alarms": {"baseline": 0, "alternative": 1},
            "n_calibration": 20, "n_assessment": 34, "n_development_normals": 47,
            "fragmented_coverage_delta": {"n_valid_images": 18, "mean": .01, "image_bootstrap_95": [0., .02]},
            "fragmented_spill_delta": {"n_valid_images": 18, "mean": 0., "image_bootstrap_95": [0., 0.]},
            "original_split_threshold_on_cpu": .8, "saved_threshold_replay_abs_error": abs(.8 - .9),
            "n_original_calibration": 18, "n_original_assessment": 36,
            "original_assessment_alarms_on_cpu": 1, "original_assessment_alarms_archived": 1,
            "normal_manifest_sha256": "e" * 64, "calibration_split_sha256": "f" * 64,
            "assessment_split_sha256": "a" * 64, "normal_score_receipt_sha256": "c" * 64,
            "normal_worker_sha256": "d" * 64,
        },
    }
    complete = publish_control(store, outcome)
    partial = deepcopy(outcome)
    partial["status"] = "PARTIAL"
    partial["calibration"]["status"] = "UNAVAILABLE"
    publish_control(store, partial)
    current = load_reports(store)[0]["frozen_control"]
    assert current["control_id"] == complete
    assert current["calibration"]["readout"] == "ORIGINAL_RECEIPT_MISMATCH"
    assert all(card["status"] == "INCONCLUSIVE" for card in current["hypotheses"])
    outcome["calibration"]["readout"] = "COVERAGE_GAIN_WITH_MATCHED_CONTROLS"
    with pytest.raises(ValueError, match="interpretation"):
        publish_control(store, outcome)


def test_normal_manifest_authentication_precedes_reading_images(tmp_path, monkeypatch):
    import json
    from benchmark.data_guard import manifest_fingerprint
    from scripts import failure_atlas_normal

    good_root = tmp_path / "good_data"
    good_root.mkdir()
    manifest = {"schema_version": "1.0", "type": "good_only", "root": str(good_root), "images": []}
    path = tmp_path / "good_manifest.json"
    path.write_text(json.dumps(manifest))
    monkeypatch.delenv("LOCO_GOOD_ROOT", raising=False)

    def forbidden(_):
        raise AssertionError("image validation was reached")

    monkeypatch.setattr(failure_atlas_normal, "validate_manifest", forbidden)
    with pytest.raises(ValueError, match="manifest differs"):
        failure_atlas_normal.authenticated_good_manifest(tmp_path, "0" * 64)
    manifest["root"] = str(tmp_path)
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="approved normal-only root"):
        failure_atlas_normal.authenticated_good_manifest(tmp_path, manifest_fingerprint(manifest))
