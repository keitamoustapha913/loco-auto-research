import numpy as np
import pytest

from benchmark.failure_atlas import measure_case, paired_summary, summarize


def test_exact_localization_uses_scoring_regions_and_flags_spill():
    region = np.zeros((3, 5), dtype=bool)
    region[0, 0] = region[2, 2] = True  # one disconnected annotation
    second = np.zeros_like(region)
    second[0, 1] = True
    scores = (region | second).astype(np.float32)
    result = measure_case(scores, [region, second], scores.shape, "logical", .5, 1)
    assert result["pixel_ap"] == result["coverage"] == 1
    assert result["success"] and result["missed_regions"] == result["spill"] == 0
    assert result["n_regions"] == 2
    assert {"logical/edge", "logical/multiple_regions", "logical/fragmented"} <= result["slices"]
    scores[0, 1] = scores[1, 1] = 0.9
    scores[0, 0] = scores[2, 2] = 0
    result = measure_case(scores, [region, second], scores.shape, "logical", .5, 1)
    assert result["missed_regions"] == 1 and not result["success"]
    assert result["spill"] == pytest.approx(1 / 12)


def test_normal_ap_unavailable_and_alarm_uses_native_image_score():
    scores = np.zeros((3, 5), np.float32)
    result = measure_case(scores, [], scores.shape, "normal", .5, .75)
    assert result["pixel_ap"] is result["success"] is None
    assert result["normal_alarm"] and result["spill"] == 0
    tied = measure_case(scores, [], scores.shape, "normal", .5, .5)
    assert not tied["normal_alarm"]


@pytest.mark.parametrize("bad_map", [np.zeros((5, 3)), np.full((3, 5), np.nan), np.zeros((3, 5), dtype=int)])
def test_invalid_map_rejected(bad_map):
    with pytest.raises(ValueError, match="map"):
        measure_case(bad_map, [], (3, 5), "normal", 0, 0)


def test_empty_annotation_rejected():
    with pytest.raises(ValueError, match="annotation"):
        measure_case(np.zeros((2, 3)), [np.zeros((2, 3), bool)], (2, 3), "logical", .5, 1)


def test_exact_pairing_and_image_level_uncertainty():
    mask = np.eye(3, dtype=bool)
    hit = measure_case(mask.astype(float), [mask], mask.shape, "logical", .5, 1)
    miss = measure_case(np.zeros_like(mask, dtype=float), [mask], mask.shape, "logical", .5, 0)
    a = {"a": hit, "b": miss, "c": hit, "d": miss, "e": hit}
    b = {"e": hit, "d": miss, "c": hit, "b": hit, "a": miss}
    result = paired_summary(a, b, {"cohort": "x"}, {"cohort": "x"})
    assert result["logical"]["success_counts"] == {"a_only": 1, "b_only": 1, "both": 2, "neither": 1}
    assert result["logical"]["b_minus_a"]["coverage"]["mean"] == 0
    assert result["logical"]["b_minus_a"]["coverage"]["image_bootstrap_95"] is not None
    with pytest.raises(ValueError, match="cohort"):
        paired_summary(a, b, {"cohort": "x"}, {"cohort": "y"})
    with pytest.raises(ValueError, match="case"):
        paired_summary(a, {"z": hit}, {}, {})
    with pytest.raises(ValueError, match="slice"):
        paired_summary(a, dict(b, a=dict(hit, slices={"logical", "different"})), {}, {})
    assert summarize(a)["logical"]["n_images"] == 5
    assert summarize(a)["logical"]["n_regions"] == 5


def test_replay_authenticates_maps_and_case_order(tmp_path):
    from hashlib import sha256

    from scripts.failure_atlas import authenticated_map, verify_case_join

    scores = np.arange(15, dtype=np.float32).reshape(3, 5)
    map_path = tmp_path / "map.npy"
    np.save(map_path, scores)
    digest = sha256(map_path.read_bytes()).hexdigest()
    assert np.array_equal(authenticated_map(map_path, tmp_path, digest), scores)
    with pytest.raises(ValueError, match="hash"):
        authenticated_map(map_path, tmp_path, "0" * 64)
    np.save(map_path, scores.astype(np.float64))
    with pytest.raises(ValueError, match="float32"):
        authenticated_map(map_path, tmp_path, sha256(map_path.read_bytes()).hexdigest())

    entries = [{"sha256": "a", "category": "good", "masks": []},
               {"sha256": "b", "category": "good", "masks": []}]
    rows = [{"source_sha256": entry["sha256"], "category": "good", "mask_count": 0,
             "case_index": i, "map_sha256": digest, "image_score": 1.}
            for i, entry in enumerate(entries)]
    verify_case_join(entries, rows)
    with pytest.raises(ValueError, match="case"):
        verify_case_join(entries, rows[::-1])
    with pytest.raises(ValueError, match="case"):
        verify_case_join(entries, rows[:1])


def test_restoration_contract_accepts_only_reviewed_worker_revisions():
    from scripts.failure_atlas import restoration_contract

    assert restoration_contract("c749393afc64fa0699dd265d5142936ed4a693fd9f128c443df2c96f6500b92f") == \
        restoration_contract("9f3e32be6495f74f7c1eb660f850cba17a8dec75c027e9b536c8b318d467490f")
    with pytest.raises(ValueError, match="restoration"):
        restoration_contract("0" * 64)


def test_region_records_keep_strict_threshold_at_saved_precision():
    scores = np.ones((2, 3), np.float32)
    region = np.array([[0, 1, 0], [0, 0, 0]], dtype=bool)
    below = np.nextafter(1., 0.)
    result = measure_case(scores, [region], region.shape, "logical", below, 1.)
    assert result["regions"] == ({"area_pixels": 1, "coverage": 1., "touches_edge": True,
                                  "connected_components": 1, "detected": True},)
    assert measure_case(scores, [region], region.shape, "logical", 1., 1.)["coverage"] == 0
