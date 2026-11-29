"""Versioned, descriptive heatmap diagnostics for trusted replay.

Regions are the scorer's (mask file, pixel value) units, including disconnected
annotations. Pixel metrics use their union. Geometry slices select images and
overlap. Intervals resample source images and do not quantify seed variability.
"""
from collections import defaultdict

import numpy as np
from scipy.ndimage import label
from sklearn.metrics import average_precision_score


PROTOCOL = "fdami-v1"
REGION_COVERAGE = 0.50
SMALL_AREA_FRACTION = 0.001
SPILL_FRACTION = 0.05
MIN_SLICE_IMAGES = 5
BOOTSTRAPS = 2000
CLASSES = {"good": "normal", "logical_anomalies": "logical", "structural_anomalies": "structural"}
METRICS = (
    "pixel_ap", "positive_pixel_fraction", "coverage", "region_recall",
    "missed_regions", "zero_coverage_regions", "spill", "exterior_spill",
    "success", "normal_alarm",
)
CORE_SLICES = (
    "normal", "logical", "structural",
    *(f"{kind}/{stratum}" for kind in ("logical", "structural") for stratum in
      ("any_small", "all_larger", "multiple_regions", "single_region",
       "edge", "interior", "fragmented", "all_connected")),
)
DEFINITIONS = {
    "region": "One scorer annotation per mask file and positive pixel value. Four-connectivity describes fragmentation.",
    "coverage": "Per-image mean fraction of each annotated region with restored map score strictly above the saved normal-only threshold.",
    "region_recall": "Per-image fraction of regions with at least 50% coverage at each model’s saved operating point. "
                     "Anomaly success requires every region to meet that rule. Interpret success alongside spill.",
    "missed_regions": "Regions below 50% coverage. Zero coverage is also reported separately.",
    "spill": "Fraction of pixels outside the annotation union with restored score strictly above threshold. Exterior spill flags values above 5%.",
    "normal_alarm": "Saved model-space map maximum strictly above the originating normal-only threshold.",
    "pixel_ap": "Pixel AP on images with positive annotation pixels, using tied ranks and the annotation union.",
    "geometry": "Overlapping class-specific image slices. Small means any region covering at most 0.1% of the image. "
                "Edge means any region touching the outermost row or column. Fragmented means any disconnected region.",
    "uncertainty": "Deterministic 95% percentile bootstrap with 2,000 source-image draws, paired for deltas. "
                   "Intervals are descriptive and unadjusted for multiple slices. Independent-seed uncertainty is unavailable.",
    "small_samples": "Slices below five images retain image and region counts. Their metric values and paired cells are suppressed.",
    "repeated_development_use": "The same development images have supported model selection. Slice results are exploratory.",
    "unavailable": ["semantic defect slices", "spatial displacement", "native-grid heatmaps", "independent seed uncertainty"],
}


def measure_case(scores, regions, shape, category, threshold, image_score, *, pixel_ap=True):
    """Return trusted numeric observations for one authenticated source image."""
    if scores.shape != shape or scores.dtype.kind != "f" or not np.isfinite(scores).all():
        raise ValueError("unaligned, nonfinite or nonfloating full-resolution map")
    if category not in CLASSES.values() or not np.isfinite([threshold, image_score]).all():
        raise ValueError("invalid category or operating point")
    if bool(regions) != (category != "normal"):
        raise ValueError("annotation and category disagree")

    union = np.zeros(shape, dtype=bool)
    active = np.greater(scores, threshold, signature="dd->?")
    slices = {category}
    region_metrics = []
    for region in regions:
        if region.shape != shape or region.dtype != bool or not region.any():
            raise ValueError("empty or unaligned annotation")
        y, x = np.nonzero(region)
        support = region[y.min():y.max() + 1, x.min():x.max() + 1]
        coverage = np.count_nonzero(active[y, x]) / len(y)
        region_metrics.append({
            "area_pixels": len(y), "coverage": coverage, "detected": coverage >= REGION_COVERAGE,
            "touches_edge": bool(y.min() == 0 or x.min() == 0 or y.max() == shape[0] - 1 or x.max() == shape[1] - 1),
            "connected_components": label(support)[1],
        })
        union |= region

    if regions:
        small = min(row["area_pixels"] for row in region_metrics) / scores.size <= SMALL_AREA_FRACTION
        edge = any(row["touches_edge"] for row in region_metrics)
        fragmented = any(row["connected_components"] > 1 for row in region_metrics)
        strata = (
            "any_small" if small else "all_larger",
            "multiple_regions" if len(regions) > 1 else "single_region",
            "edge" if edge else "interior",
            "fragmented" if fragmented else "all_connected",
        )
        slices.update(f"{category}/{name}" for name in strata)

    outside = ~union
    n_outside = int(np.count_nonzero(outside))
    spill = float(np.count_nonzero(active & outside) / n_outside) if n_outside else None
    missed = sum(not row["detected"] for row in region_metrics)
    return {
        "slices": slices,
        "n_regions": len(regions),
        "regions": tuple(region_metrics),
        "pixel_ap": float(average_precision_score(union.ravel(), scores.ravel())) if regions and pixel_ap else None,
        "positive_pixel_fraction": float(union.mean()) if regions else None,
        "coverage": float(np.mean([row["coverage"] for row in region_metrics])) if regions else None,
        "region_recall": 1 - missed / len(regions) if regions else None,
        "missed_regions": missed if regions else None,
        "zero_coverage_regions": sum(row["coverage"] == 0 for row in region_metrics) if regions else None,
        "spill": spill,
        "exterior_spill": spill > SPILL_FRACTION if spill is not None else None,
        "success": missed == 0 if regions else None,
        "normal_alarm": bool(image_score > threshold) if category == "normal" else None,
    }


def _slices(cases):
    grouped = defaultdict(list, {name: [] for name in CORE_SLICES})
    for case_id, row in sorted(cases.items()):
        for name in row["slices"]:
            if name in grouped:
                grouped[name].append(case_id)
    return grouped


def _metric(values):
    n = len(values)
    result = {"n_valid_images": n, "mean": None, "image_bootstrap_95": None}
    if n >= MIN_SLICE_IMAGES:
        array = np.asarray(values, dtype=float)
        rng = np.random.default_rng(0)
        draws = rng.integers(n, size=(BOOTSTRAPS, n))
        result.update(mean=float(array.mean()), image_bootstrap_95=np.quantile(array[draws].mean(axis=1), [.025, .975]).tolist())
    return result


def summarize(cases):
    grouped = _slices(cases)
    case_sets = {name: set(ids) for name, ids in grouped.items()}
    result = {}
    for name, ids in grouped.items():
        rows = [cases[case_id] for case_id in ids]
        result[name] = {
            "n_images": len(rows),
            "n_regions": sum(row["n_regions"] for row in rows),
            "overlap_counts": {other: len(case_sets[name] & other_ids) for other, other_ids in case_sets.items() if other != name},
            "caveats": ["small sample"] if len(rows) < MIN_SLICE_IMAGES else [],
            "metrics": {key: _metric([row[key] for row in rows if row[key] is not None]) for key in METRICS},
        }
    return result


REGION_OUTCOMES = {
    (True, False): "regressed", (False, True): "recovered",
    (True, True): "both_detected", (False, False): "both_missed",
}


def region_outcomes(a, b):
    if len(a) != len(b) or any(x["area_pixels"] != y["area_pixels"] for x, y in zip(a, b)):
        raise ValueError("paired annotation regions differ")
    return [REGION_OUTCOMES[x["detected"], y["detected"]] for x, y in zip(a, b)]


def paired_summary(a, b, identity_a, identity_b):
    """Require exact comparison provenance and cases before computing deltas."""
    if identity_a != identity_b:
        raise ValueError("evaluation cohort, scorer, split or threshold policy differs")
    if not a or a.keys() != b.keys():
        raise ValueError("evaluation case sets differ")
    if any((a[k]["slices"], a[k]["n_regions"]) != (b[k]["slices"], b[k]["n_regions"]) for k in a):
        raise ValueError("case slice memberships or annotation counts differ")
    result = {}
    for name, ids in _slices(a).items():
        rows = [(a[case_id], b[case_id]) for case_id in ids]
        outcomes = [(x["success"], y["success"]) for x, y in rows if x["success"] is not None and y["success"] is not None]
        counts = None
        if len(outcomes) >= MIN_SLICE_IMAGES:
            counts = {key: outcomes.count(pair) for key, pair in {
                "a_only": (True, False), "b_only": (False, True), "both": (True, True), "neither": (False, False),
            }.items()}
        regions = {key: 0 for key in REGION_OUTCOMES.values()}
        for left, right in rows:
            for outcome in region_outcomes(left["regions"], right["regions"]):
                regions[outcome] += 1
        result[name] = {
            "n_common_regions": sum(regions.values()),
            "region_outcomes": regions if len(rows) >= MIN_SLICE_IMAGES and any(regions.values()) else None,
            "n_common_images": len(rows),
            "n_valid_success_images": len(outcomes),
            "success_counts": counts,
            "b_minus_a": {key: _metric([float(y[key]) - float(x[key]) for x, y in rows
                                        if x[key] is not None and y[key] is not None]) for key in METRICS},
        }
    return result
