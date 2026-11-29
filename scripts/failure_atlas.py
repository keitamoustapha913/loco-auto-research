"""Operator-only replay of the pinned development split using saved heatmaps.

Run with python -m scripts.failure_atlas --runtime RUNTIME --cohort COHORT
--alternative RUN_ID:EVALUATION_ID --alternative RUN_ID:EVALUATION_ID.
Standard output contains aggregate evidence only. Do not mount this command's
inputs into candidate workers or agent sandboxes. Add --publish to append the
verified aggregate report and linked cause cards to the lab ledger and queue
aggregate artifacts for MLflow.
"""
import argparse
from collections import Counter
from contextlib import closing
from hashlib import sha256
import io
from itertools import combinations
import json
from pathlib import Path
import re
import sqlite3
import sys
import time

import numpy as np
from PIL import Image

from benchmark import failure_atlas
from benchmark.feedback_artifacts import map_bytes, safe_path
from benchmark.feedback_data import approval, imported_root, verify_import
from benchmark.feedback_metrics import VERSION
from orchestrator import model_registry as registry
from orchestrator.state_store import StateStore


REPO = Path(__file__).resolve().parents[1]
LABEL = "LOCO custom-split development feedback — not official full-test results"
ENDPOINTS = (
    registry.SPRO, registry.AP, "dev_real/structural_au_spro_0_05_compatible",
    registry.FPR, "dev_real/normal_false_positives", "dev_real/normal_images",
    registry.LATENCY, registry.PARAMETERS, registry.MEMORY,
)
DIGEST = re.compile(r"[0-9a-f]{64}")
# f15a6e3 → 28e5398 changed candidate loading/error handling. Both decode
# RGB with Pillow bilinear, use the model-grid maximum, and restore float32
# maps with Pillow bilinear to the original coordinates.
REVIEWED_WORKER_HASHES = {
    "9f3e32be6495f74f7c1eb660f850cba17a8dec75c027e9b536c8b318d467490f",
    "c749393afc64fa0699dd265d5142936ed4a693fd9f128c443df2c96f6500b92f",
}


class ReplayError(ValueError):
    """A failure whose message contains no sample-specific information."""


def require(condition, message):
    if not condition:
        raise ReplayError(message)


def restoration_contract(worker_sha256):
    require(worker_sha256 in REVIEWED_WORKER_HASHES, "saved map restoration worker revision is unreviewed")
    return "pillow-bilinear-native-max-float32-v1"


def authenticated_map(path, root, expected_digest):
    payload = map_bytes(path, root)
    require(sha256(payload).hexdigest() == expected_digest, "restored map hash mismatch")
    require(payload.startswith(b"\x93NUMPY"), "saved map does not use the NPY format")
    scores = np.load(io.BytesIO(payload), allow_pickle=False)
    require(scores.dtype == np.float32, "saved map does not use float32 restoration")
    return scores


def verify_case_join(entries, rows):
    require(len(entries) == len(rows), "evaluation case count differs from pinned development split")
    sources = {entry["sha256"] for entry in entries}
    require(len(sources) == len(entries), "duplicate source-image identities in evaluation case set")
    for index, (entry, row) in enumerate(zip(entries, rows)):
        require((row["case_index"], row["source_sha256"], row["category"], row["mask_count"]) ==
                (index, entry["sha256"], entry["category"], len(entry["masks"])),
                "evaluation case identity differs from pinned development order")
        require(DIGEST.fullmatch(row["map_sha256"]) and np.isfinite(row["image_score"]),
                "evaluation case lacks a valid map digest or image score")


def _ledger_json(db, query, args):
    result = db.execute(query, args).fetchone()
    require(result is not None, "exact incumbent, retained model or evaluation record unavailable")
    return json.loads(result[0])


def _resolve_runs(db, cohort_id, alternatives):
    incumbent = _ledger_json(db, "SELECT value FROM settings WHERE name=?", (registry.RESEARCH_PREFIX + cohort_id,))
    require(incumbent.get("category") == "juice_bottle", "selected cohort is outside this replay's category")
    retained_sql = "SELECT payload_json FROM events WHERE kind='MODEL_RETAINED' AND "
    head = _ledger_json(db, retained_sql + "json_extract(payload_json,'$.retention_id')=? ORDER BY id DESC LIMIT 1",
                        (incumbent["retention_id"],))
    models = [head]
    for run_id, evaluation_id in alternatives:
        models.append(_ledger_json(
            db, retained_sql + "run_id=? AND json_extract(payload_json,'$.evaluation_id')=? ORDER BY id DESC LIMIT 1",
            (run_id, evaluation_id),
        ))
    require(len({m["reference"]["checkpoint_sha256"] for m in models}) == len(models),
            "comparison requires distinct checkpoint bytes")
    results = []
    for model in models:
        run_id = model["run_id"]
        require(model["cohort_id"] == cohort_id and model["category"] == "juice_bottle", "evaluation cohort differs")
        availability = db.execute("SELECT value FROM settings WHERE name=?", ("artifact_retention:" + run_id,)).fetchone()
        require(not availability or json.loads(availability[0])["status"] == "FULL",
                "retained model is unavailable for replay under artifact retention")
        event = _ledger_json(
            db, "SELECT payload_json FROM events WHERE kind='REAL_DEVELOPMENT_FEEDBACK' AND run_id=? "
                "AND json_extract(payload_json,'$.evaluation_id')=? ORDER BY id DESC LIMIT 1",
            (run_id, model["evaluation_id"]),
        )
        results.append((model, event))
    return incumbent["revision"], results


def _archived_model(model, event, store, runtime, manifest, approved):
    require(event["status"] == "COMPLETE_COMPATIBLE_DEVELOPMENT" and event["checkpoint_unchanged"] is True,
            "evaluation lacks a completed frozen checkpoint receipt")
    pipeline = event["execution_profile"]["pipeline_identity"]
    require(event["evaluator_version"] == VERSION and
            pipeline["scorer_sha256"] == sha256((REPO / "benchmark/feedback_metrics.py").read_bytes()).hexdigest(),
            "saved scorer differs from the trusted scorer")
    restoration = restoration_contract(pipeline["worker_sha256"])
    require(pipeline["artifact_reader_sha256"] ==
            sha256((REPO / "benchmark/feedback_artifacts.py").read_bytes()).hexdigest(),
            "saved artifact reader differs from the trusted reader")
    require(event["split_id"] == manifest["split_id"] and event["counts"] == manifest["summary"],
            "saved split or evaluation counts differ from the pinned development split")
    require(event["source_sha256"] == model["reference"]["source_sha256"] and
            event["checkpoint_sha256"] == model["reference"]["checkpoint_sha256"] and
            event["metrics"] == model["metrics"], "saved evaluation differs from retained evidence")
    for name, expected in (("model.py", event["source_sha256"]), ("model.pt", event["checkpoint_sha256"]),
                           ("checkpoint_manifest.json", model["reference"]["checkpoint_manifest_sha256"])):
        require(model["hashes"].get(name) == expected, "model archive hash does not match retained reference")

    archive_root = store.path.parent / "retained_models"
    archive = safe_path(model["archive"], archive_root)
    require(archive == archive_root / model["retention_id"], "archive is outside its retained model identity")
    archive_names = {"model.py", "model.pt", "checkpoint_manifest.json", "configuration.json",
                     "evaluation.json", "run_manifest.json", "case_scores.json", "training_audit.json"}
    require(model["hashes"].keys() <= archive_names and
            archive_names - {"training_audit.json"} <= model["hashes"].keys(), "invalid retained archive inventory")
    registry.verify_archive(model)
    require(json.loads(safe_path(archive / "evaluation.json", archive_root).read_bytes()) == event,
            "archived evaluation receipt differs from the ledger")
    require(json.loads(safe_path(archive / "configuration.json", archive_root).read_bytes()) == model["configuration"],
            "archived configuration differs from the ledger")
    provenance = json.loads(safe_path(archive / "run_manifest.json", archive_root).read_bytes())
    require(provenance["size"] == event["preprocessing_size"] and
            provenance["good_manifest_sha256"] == event["training_manifest_sha256"],
            "saved preprocessing or normal-learning provenance differs from the archive")

    job_root = runtime / "jobs"
    output = safe_path(event["artifact_dir"], job_root)
    require(output == job_root / model["run_id"] / "feedback" / model["evaluation_id"],
            "feedback receipt is outside its exact evaluation directory")
    map_root = safe_path(event.get("prediction_artifact_dir", str(output)), job_root)
    cache_hashes = event["cache_artifact_hashes"]
    case_payload = safe_path(output / "case_scores.json", job_root).read_bytes()
    require(sha256(case_payload).hexdigest() == cache_hashes["case_scores.json"] == model["hashes"]["case_scores.json"],
            "case score receipt hash mismatch")
    scorer_payload = safe_path(output / "localization.json", job_root).read_bytes()
    require(sha256(scorer_payload).hexdigest() == cache_hashes["localization.json"] and
            all(event["metrics"].get(key) == value for key, value in json.loads(scorer_payload).items()),
            "aggregate scorer receipt hash or values differ")

    rows = json.loads(case_payload)
    verify_case_join(manifest["images"], rows)
    sample_hash = registry.canonical(sorted((r["category"], r["source_sha256"]) for r in rows))
    cohort_id, conditions = registry.cohort(event, sample_hash)
    require(cohort_id == model["cohort_id"] and conditions == model["conditions"],
            "authenticated cohort differs from the registry")
    threshold_key = "dev_real/normal_only_threshold"
    threshold = event["metrics"][threshold_key]
    require(np.isfinite(threshold) and threshold == model["training_metrics"]["normal/threshold"],
            "saved operating point differs from the evaluated run's normal-only threshold")
    alarms = sum(r["image_score"] > threshold for r in rows if r["category"] == "good")
    require(alarms == event["metrics"]["dev_real/normal_false_positives"],
            "normal alarms disagree with the trusted detection receipt")

    comparison_identity = {
        "cohort_id": cohort_id, "sample_set_sha256": sample_hash, "split_id": event["split_id"],
        "split_manifest_sha256": approved["manifest_canonical_sha256"],
        "evaluator_version": event["evaluator_version"], "scorer_sha256": pipeline["scorer_sha256"],
        "restoration_contract": restoration, "map_reader_sha256": pipeline["artifact_reader_sha256"],
        "threshold_policy": conditions["threshold_source"],
    }
    inference_config = {
        "size": event["preprocessing_size"], "settings": event.get("inference_configuration", model["configuration"].get("inference", {})),
        "device": conditions["inference_device"], "measurement_protocol": conditions["measurement_protocol"],
    }
    info = {
        "run_id": model["run_id"], "evaluation_id": model["evaluation_id"], "retention_id": model["retention_id"],
        "checkpoint_sha256": event["checkpoint_sha256"], "model_source_sha256": event["source_sha256"],
        "worker_sha256": pipeline["worker_sha256"],
        "inference_config_sha256": registry.canonical(inference_config), "preprocessing_size": inference_config["size"],
        "normal_calibration": {"origin_run_id": model["run_id"],
                               "training_manifest_sha256": event["training_manifest_sha256"],
                               "threshold": threshold},
        "diagnostic_id": registry.canonical({
            "replay_version": failure_atlas.PROTOCOL, "run_id": model["run_id"],
            "cache_identity": event["cache_identity"], "cohort_id": cohort_id,
            "replay_sha256": _replay_digest(),
        }),
        "learning_seed": model["learning_configuration"].get("seed"),
        "status": "COMPLETE",
        "endpoints": {key: event["metrics"][key] for key in ENDPOINTS},
    }
    return info, comparison_identity, map_root, rows


def _replay_digest():
    return sha256(Path(__file__).read_bytes() + Path(failure_atlas.__file__).read_bytes()).hexdigest()


def _regions(data_root, entry):
    regions = []
    for record in entry["masks"]:
        path = safe_path(data_root / record["path"], data_root)
        content = path.read_bytes()
        require(sha256(content).hexdigest() == record["sha256"], "pinned annotation changed during replay")
        with Image.open(io.BytesIO(content)) as image:
            mask = np.asarray(image)
        for value in record["pixel_values"]:
            regions.append(mask == value)
    return regions


def replay(runtime, ledger, cohort_id, alternatives, *, deadline_seconds=300):
    """Return bounded aggregates after full verification and scoring."""
    started = time.monotonic()
    store = StateStore(ledger, read_only=True)
    with closing(store.connect()) as db:
        db.execute("BEGIN")
        revision, runs = _resolve_runs(db, cohort_id, alternatives)

    return replay_pair(runtime, store, revision, runs, deadline_seconds=deadline_seconds, started=started)


def replay_pair(runtime, store, revision, runs, *, deadline_seconds, started=None, fast=False, cancel=None, details=None):
    """Replay exact retained and evaluated identities supplied by trusted callers."""
    started = time.monotonic() if started is None else started

    def check():
        if cancel and cancel():
            raise TimeoutError("automatic atlas cancelled")
        if time.monotonic() - started > deadline_seconds:
            raise TimeoutError("trusted replay reached its elapsed time limit")

    check()
    data_root = imported_root(runtime)
    safe_path(data_root, runtime)
    approved = approval()
    manifest = verify_import(data_root)
    models = [_archived_model(model, event, store, runtime, manifest, approved) for model, event in runs]
    identity = models[0][1]
    require(all(model[1] == identity for model in models), "comparison model evidence is not in one exact cohort")
    observations = [{} for _ in models]
    for i, entry in enumerate(manifest["images"]):
        check()
        regions = _regions(data_root, entry)
        for case_results, (info, _, map_root, rows) in zip(observations, models):
            case = rows[i]
            scores = authenticated_map(map_root / f"case_{i:04d}" / "map.npy", runtime / "jobs", case["map_sha256"])
            case_results[entry["sha256"]] = failure_atlas.measure_case(
                scores, regions, (entry["height"], entry["width"]), failure_atlas.CLASSES[entry["category"]],
                info["normal_calibration"]["threshold"], case["image_score"], pixel_ap=not fast,
            )
        if details is not None:
            left, right = [rows[entry["sha256"]] for rows in observations]
            details.append({
                "case_index": i, "category": failure_atlas.CLASSES[entry["category"]],
                "regions": [{"region_number": j, "outcome": outcome, "baseline_coverage": a["coverage"],
                             "challenger_coverage": b["coverage"]}
                            for j, (outcome, a, b) in enumerate(zip(
                                failure_atlas.region_outcomes(left["regions"], right["regions"]),
                                left["regions"], right["regions"]), 1)],
                "baseline_spill": left["spill"], "challenger_spill": right["spill"],
                "baseline_normal_alarm": left["normal_alarm"], "challenger_normal_alarm": right["normal_alarm"],
            })

    for case_results, (info, _, _, _), (_, event) in zip(observations, models, runs):
        counts = Counter()
        for result in case_results.values():
            counts[next(name for name in failure_atlas.CLASSES.values() if name in result["slices"])] += result["n_regions"]
        for kind in ("logical", "structural"):
            key = f"dev_real/{kind}_annotation_regions"
            require(counts[kind] == event["metrics"][key], "replayed region count disagrees with the trusted scorer")
        info["slices"] = failure_atlas.summarize(case_results)

    pairs = []
    for a, b in combinations(range(len(models)), 2):
        pairs.append({
            "a": models[a][0]["diagnostic_id"], "b": models[b][0]["diagnostic_id"], "comparability": "VERIFIED",
            "slices": failure_atlas.paired_summary(observations[a], observations[b], models[a][1], models[b][1]),
        })
    check()
    return {
        "status": "COMPLETE", "label": LABEL, "protocol": failure_atlas.PROTOCOL,
        "implementation_sha256": _replay_digest(), "incumbent_revision": revision,
        "identity": identity, "definitions": failure_atlas.DEFINITIONS,
        "models": [item[0] for item in models], "pairs": pairs,
    }


def _alternative(value):
    run, sep, evaluation = value.partition(":")
    if not sep or not re.fullmatch(r"[0-9a-f-]{36}", run) or not re.fullmatch(r"[0-9a-f]{24}", evaluation):
        raise argparse.ArgumentTypeError("expected RUN_ID:EVALUATION_ID")
    return run, evaluation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--ledger", type=Path, help="Defaults to RUNTIME/controller/experiments.sqlite")
    parser.add_argument("--cohort", required=True)
    parser.add_argument("--publish", action="store_true", help="Publish verified aggregates to SQLite and the MLflow outbox")
    parser.add_argument("--alternative", action="append", type=_alternative, default=[])
    args = parser.parse_args()
    if not DIGEST.fullmatch(args.cohort) or len(args.alternative) > 2:
        parser.error("supply a cohort SHA-256 and at most two alternatives")
    runtime = args.runtime.resolve()
    try:
        ledger = args.ledger or runtime / "controller" / "experiments.sqlite"
        result = replay(runtime, ledger, args.cohort, args.alternative)
        if args.publish:
            from orchestrator.failure_atlas_registry import publish_report
            result["published_report_id"] = publish_report(StateStore(ledger), result)
    except ReplayError as exc:
        print(f"Failure Atlas replay failed: {exc}", file=sys.stderr)
        return 1
    except (OSError, EOFError, ValueError, KeyError, TypeError, RuntimeError, sqlite3.Error) as exc:
        # Underlying filesystem and parsing exceptions can include case paths or contents.
        print(f"Failure Atlas replay failed during integrity verification or measurement ({type(exc).__name__})",
              file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
