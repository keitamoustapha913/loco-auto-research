"""Operator-only controlled diagnostics on the incumbent of a published Atlas report.

Usage: python -m scripts.failure_atlas_controls --runtime RUNTIME --report-id REPORT_ID
Add --normal-readout to run the approved normal-only calibration arm.
Add --publish to append bounded observations to the trusted ledger.
"""
import argparse
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import sys
import time

import numpy as np

from benchmark import failure_atlas_controls as controls
from benchmark.failure_atlas import _metric
from benchmark.feedback_artifacts import safe_path
from benchmark.feedback_data import approval, imported_root, verify_import
from orchestrator.failure_atlas_registry import REPORT_EVENT, diagnostic_digest, publish_control
from orchestrator.model_registry import canonical
from orchestrator.state_store import StateStore
from scripts.failure_atlas import (
    LABEL, ReplayError, _archived_model, _ledger_json, _regions, authenticated_map, require,
)


def _recorded_inputs(store, report_id):
    with closing(store.connect()) as db:
        db.execute("BEGIN")
        atlas = _ledger_json(db, "SELECT payload_json FROM events WHERE kind=? AND "
                             "json_extract(payload_json,'$.report_id')=? ORDER BY id DESC LIMIT 1", (REPORT_EVENT, report_id))
        baseline = atlas["models"][0]
        run_id = baseline["run_id"]
        marker = db.execute("SELECT value FROM settings WHERE name=?", ("artifact_retention:" + run_id,)).fetchone()
        require(not marker or json.loads(marker[0])["status"] == "FULL",
                "recorded incumbent's checkpoint is unavailable under retention")
        retained = _ledger_json(db, "SELECT payload_json FROM events WHERE kind='MODEL_RETAINED' AND run_id=? AND "
                                "json_extract(payload_json,'$.retention_id')=? ORDER BY id DESC LIMIT 1",
                                (run_id, baseline["retention_id"]))
        feedback = _ledger_json(db, "SELECT payload_json FROM events WHERE kind='REAL_DEVELOPMENT_FEEDBACK' AND run_id=? AND "
                                "json_extract(payload_json,'$.evaluation_id')=? ORDER BY id DESC LIMIT 1",
                                (run_id, baseline["evaluation_id"]))
    require({card["mechanism"] for card in atlas["hypotheses"]} == {"calibration", "spatial_ranking"},
            "atlas report does not contain the competing hypotheses")
    return atlas, baseline, retained, feedback


def _calibration_availability(store, retained):
    root = store.path.parent / "retained_models"
    payload = safe_path(Path(retained["archive"]) / "run_manifest.json", root).read_bytes()
    require(sha256(payload).hexdigest() == retained["hashes"]["run_manifest.json"],
            "archived normal-only calibration receipt changed")
    archive = json.loads(payload)
    return {
        "status": "UNAVAILABLE", "reason": "NORMAL_ONLY_SCORE_RECEIPTS_UNAVAILABLE",
        "n_original_calibration": archive["development_calibration_count"],
        "n_original_assessment": archive["normal_assessment_count"],
        "saved_threshold": archive["evaluation"]["threshold_calibration"]["threshold"],
    }


def replay_controls(runtime, ledger, report_id, *, timeout=300, read_normals=False):
    started = time.monotonic()
    store = StateStore(ledger, read_only=True)
    atlas, baseline, retained, feedback = _recorded_inputs(store, report_id)
    data_root = imported_root(runtime)
    safe_path(data_root, runtime)
    manifest = verify_import(data_root)
    info, identity, map_root, rows = _archived_model(retained, feedback, store, runtime, manifest, approval())
    original_diagnostic_id = canonical({
        "replay_version": atlas["protocol"], "run_id": info["run_id"], "cache_identity": feedback["cache_identity"],
        "cohort_id": identity["cohort_id"], "replay_sha256": atlas["implementation_sha256"],
    })
    require(original_diagnostic_id == baseline["diagnostic_id"] and identity == atlas["identity"] and
            all(info[key] == baseline[key] for key in ("checkpoint_sha256", "model_source_sha256", "inference_config_sha256")),
            "the frozen artifacts differ from the published diagnostic")
    calibration = _calibration_availability(store, retained)
    threshold = info["normal_calibration"]["threshold"]
    require(calibration["saved_threshold"] == threshold, "normal-only baseline differs from archived calibration receipt")
    if read_normals:
        from scripts.failure_atlas_normal import normal_readout
        calibration = normal_readout(runtime, store, retained, feedback, manifest, threshold, started + timeout)
    observations, coverage_deltas, spill_deltas = [], [], []
    for index, (entry, row) in enumerate(zip(manifest["images"], rows)):
        if entry["category"] != "logical_anomalies":
            continue
        require(time.monotonic() - started < timeout, "trusted control reached its elapsed time limit")
        scores = authenticated_map(map_root / f"case_{index:04d}" / "map.npy", runtime / "jobs", row["map_sha256"])
        require(scores.shape == (entry["height"], entry["width"]), "frozen map shape differs from pinned image")
        regions = _regions(data_root, entry)
        baseline_observations = controls.fragment_ranks(scores, regions, threshold=threshold)
        observations.append(baseline_observations)
        if read_normals and baseline_observations["n_disconnected_fragments"]:
            alt = calibration["thresholds"]["alternative"]
            alternative = controls.fragment_ranks(scores, regions, threshold=alt)
            coverage_deltas.append(alternative["mean_fragment_coverage"] - baseline_observations["mean_fragment_coverage"])
            outside = scores[~np.logical_or.reduce(regions)]
            spill_deltas.append(float(np.mean(np.greater(outside, alt, signature="dd->?")) -
                                      np.mean(np.greater(outside, threshold, signature="dd->?"))))
    ranking = controls.ranking_summary(observations)
    require(time.monotonic() - started < timeout, "trusted control reached its elapsed time limit")
    require(ranking["n_logical_images"] == baseline["slices"]["logical"]["n_images"] and
            ranking["n_fragmented_images"] == baseline["slices"]["logical/fragmented"]["n_images"],
            "control population differs from published diagnostic")
    if read_normals:
        cases = [row["image_score"] for row in rows if row["category"] == "good"]
        target = {
            "fragmented_coverage_delta": _metric(coverage_deltas), "fragmented_spill_delta": _metric(spill_deltas),
            "n_development_normals": len(cases),
            "development_normal_alarms": {name: sum(value > cut for value in cases)
                                          for name, cut in calibration["thresholds"].items()},
        }
        calibration.update(target, readout=controls.calibration_readout(calibration, target))
    implementation = [Path(__file__), Path(controls.__file__)]
    if read_normals:
        implementation.append(Path(__file__).with_name("failure_atlas_normal.py"))
    return {
        "report_id": report_id, "diagnostic_id": original_diagnostic_id,
        "implementation_sha256": sha256(b"".join(path.read_bytes() for path in implementation)).hexdigest(),
        "label": LABEL, "protocol": controls.PROTOCOL, "status": "COMPLETE" if read_normals else "PARTIAL", "evaluation": "saved incumbent maps",
        "definitions": controls.DEFINITIONS, "ranking": ranking, "calibration": calibration,
        "metrics_at_saved_operating_point": info["endpoints"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--ledger", type=Path)
    parser.add_argument("--report-id", required=True)
    parser.add_argument("--publish", action="store_true")
    parser.add_argument("--normal-readout", action="store_true")
    args = parser.parse_args()
    try:
        diagnostic_digest(args.report_id)
        runtime = args.runtime.resolve()
        ledger = args.ledger or runtime / "controller" / "experiments.sqlite"
        result = replay_controls(runtime, ledger, args.report_id, read_normals=args.normal_readout)
        if args.publish:
            result["control_id"] = publish_control(StateStore(ledger), result)
    except ReplayError as exc:
        print(f"Frozen Failure Atlas control failed: {exc}", file=sys.stderr)
        return 1
    except (OSError, EOFError, ValueError, KeyError, TypeError, RuntimeError, sqlite3.Error) as exc:
        print(f"Frozen Failure Atlas control failed during verification or measurement ({type(exc).__name__})",
              file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
