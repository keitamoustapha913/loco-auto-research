"""Fixed-map diagnostics for spatial score concentration and calibration."""
from itertools import combinations
import math

import numpy as np
from scipy.ndimage import label

from benchmark.failure_atlas import SMALL_AREA_FRACTION, _metric
from benchmark.metrics_v2 import calibrate_image_threshold


PROTOCOL = "fdami-frozen-controls-v1"
ALARM_TARGET = .05
RANK_GAP_OF_INTEREST = .10
MIN_MATCHED_IMAGES = 5
DEFINITIONS = {
    "baseline": "Exact registered checkpoint, restored maps and originating normal-only operating point.",
    "fragment": "One four-connected component within a scorer annotation. Other annotation pixels are excluded from exterior background.",
    "rank": "Fragment versus exterior AUROC from the unchanged heatmap. Ties get half credit. Each source image contributes one mean.",
    "within_annotation_gap": "Mean best-minus-worst fragment AUROC within disconnected annotations.",
    "area_matched_gap": "Mean absolute AUROC gap for fragments from the same annotation, each above 0.1% of image area and within a factor of two in size.",
    "connected_control": "Single-component scorer annotations on logical images. Descriptive control because annotation content and size may differ.",
    "calibration": "One 5% nominal empirical alarm target. Use disjoint normal-only calibration and assessment score receipts. "
                   "Require identical observed normal alarm counts before comparing coverage at the alternative cut.",
    "interpretation": "Image bootstrap intervals describe this development split. A large ranking gap can indicate a spatial symptom. "
                      "Causal attribution requires testing an intervention and checking spill and normal alarms.",
    "primary_contrast": "At least five independent source images with eligible area-matched fragment pairs. "
                        "An image-bootstrap lower limit of at least 0.10 flags a substantial rank disparity for further testing.",
}
RANK_METRICS = (
    "worst_fragment_auroc", "within_annotation_rank_gap", "area_matched_rank_gap",
    "mean_fragment_coverage", "connected_auroc",
)


def compare_normal_only_operating_points(calibration, assessment, *, baseline):
    """Fit the alternative solely to verified, disjoint normal-only score sets.

    Callers own provenance checks. The frozen development replay has no input
    path for alternate calibration and never calls this on development scores.
    """
    if calibration.keys() & assessment.keys():
        raise ValueError("normal-only calibration and assessment must be disjoint")
    minimum = math.ceil(1 / ALARM_TARGET)
    if min(len(calibration), len(assessment)) < minimum:
        raise ValueError("insufficient independent normal-only scores")
    if not np.isfinite([baseline, *calibration.values(), *assessment.values()]).all():
        raise ValueError("normal-only scores and baseline must be finite")
    alternative = calibrate_image_threshold(list(calibration.values()), ALARM_TARGET)["threshold"]
    thresholds = {"baseline": baseline, "alternative": alternative}
    alarms = {key: sum(value > threshold for value in assessment.values()) for key, threshold in thresholds.items()}
    return {"thresholds": thresholds, "normal_alarms": alarms, "n_assessment": len(assessment),
            "comparable": alarms["baseline"] == alarms["alternative"]}


def _mean(values):
    return float(np.mean(values)) if values else None


def _fragments(scores, region, bg, threshold):
    labels, count = label(region)
    group = labels[region]
    perm = np.argsort(group, kind="stable")
    values = scores[region][perm]
    cuts = np.cumsum(np.bincount(group, minlength=count + 1)[1:])[:-1]
    for positives in np.split(values, cuts):
        below = np.searchsorted(bg, positives, side="left")
        at_or_below = np.searchsorted(bg, positives, side="right")
        auroc = float(np.mean(below + at_or_below) / (2 * bg.size))
        coverage = float(np.mean(np.greater(positives, threshold, signature="dd->?")))
        yield positives.size, auroc, coverage


def fragment_ranks(scores, regions, *, threshold):
    """Observe fragment ranks inside one trusted case without selecting a threshold."""
    if scores.ndim != 2 or scores.dtype.kind != "f" or not np.isfinite(scores).all() or not np.isfinite(threshold):
        raise ValueError("invalid fixed heatmap or operating point")
    if not regions or any(reg.shape != scores.shape or reg.dtype != bool or not reg.any() for reg in regions):
        raise ValueError("invalid fragment annotation")
    union = np.logical_or.reduce(regions)
    bg = np.sort(scores[~union])
    if bg.size == 0:
        raise ValueError("fragment ranking requires exterior background")
    worst, within_gap, matched_gap, coverage, connected = [], [], [], [], []
    disconnected_fragments = 0
    for region in regions:
        components = list(_fragments(scores, region, bg, threshold))
        size, ranks, covers = zip(*components)
        if len(components) == 1:
            connected.append(ranks[0])
            continue
        disconnected_fragments += len(components)
        worst.append(min(ranks))
        within_gap.append(max(ranks) - min(ranks))
        coverage.extend(covers)
        large = [(area, rank) for area, rank in zip(size, ranks) if area / scores.size > SMALL_AREA_FRACTION]
        matched_gap.extend(abs(a_rank - b_rank) for (a_area, a_rank), (b_area, b_rank) in combinations(large, 2)
                           if max(a_area, b_area) <= 2 * min(a_area, b_area))
    return {
        "n_disconnected_fragments": disconnected_fragments,
        "worst_fragment_auroc": _mean(worst), "within_annotation_rank_gap": _mean(within_gap),
        "area_matched_rank_gap": _mean(matched_gap), "mean_fragment_coverage": _mean(coverage),
        "connected_auroc": _mean(connected),
    }


def ranking_summary(rows):
    fragmented = [row for row in rows if row["n_disconnected_fragments"]]
    connected = [row for row in rows if not row["n_disconnected_fragments"]]
    result = {"n_logical_images": len(rows), "n_fragmented_images": len(fragmented),
              "n_disconnected_fragments": sum(row["n_disconnected_fragments"] for row in fragmented)}
    for group, observations in (("fragmented", fragmented), ("connected_control", connected)):
        result[group] = {key: _metric([row[key] for row in observations if row[key] is not None]) for key in RANK_METRICS}
    result["spatial_readout"] = spatial_readout(result["fragmented"]["area_matched_rank_gap"])
    return result


def spatial_readout(matched_gap):
    if matched_gap["n_valid_images"] < MIN_MATCHED_IMAGES:
        return "INSUFFICIENT_AREA_MATCHED_IMAGES"
    if matched_gap["image_bootstrap_95"][0] >= RANK_GAP_OF_INTEREST:
        return "SUBSTANTIAL_AREA_MATCHED_RANK_GAP"
    return "AREA_MATCHED_RANK_GAP_INCONCLUSIVE"


def calibration_readout(normal_control, target):
    """Predeclared classification of the fixed-map operating-point comparison."""
    thresholds = normal_control["thresholds"]
    if normal_control.get("saved_receipt_reproduction") == "MISMATCH":
        return "ORIGINAL_RECEIPT_MISMATCH"
    if thresholds["baseline"] == thresholds["alternative"]:
        return "IDENTICAL_OPERATING_POINTS"
    if not normal_control["comparable"]:
        return "NORMAL_CONTROLS_DIFFER"
    alarms = target["development_normal_alarms"]
    gain = target["fragmented_coverage_delta"]
    spill = target["fragmented_spill_delta"]["mean"]
    if alarms["alternative"] > alarms["baseline"] or (spill is not None and spill > .01):
        return "SAFETY_TRADE_OFF"
    if spill is None or gain["mean"] is None or gain["image_bootstrap_95"] is None:
        return "INSUFFICIENT_FRAGMENTED_IMAGES"
    if gain["mean"] >= .10 and gain["image_bootstrap_95"][0] > 0:
        return "COVERAGE_GAIN_WITH_MATCHED_CONTROLS"
    if gain["image_bootstrap_95"][1] < .10:
        return "TARGET_EFFECT_NOT_OBSERVED"
    return "OPERATING_POINT_EFFECT_INCONCLUSIVE"
