"""Normal-only frozen readouts for the trusted Failure Atlas calibration arm."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import time

import numpy as np
from PIL import Image

from benchmark.data_guard import manifest_fingerprint, validate_manifest
from benchmark.feedback_artifacts import safe_path
from benchmark.failure_atlas_controls import ALARM_TARGET, compare_normal_only_operating_points
from benchmark.metrics_v2 import calibrate_image_threshold
from orchestrator.budgets import enforce_disk
from orchestrator.development_feedback import cpu_worker_count, run_bounded, validate_worker_outputs
from orchestrator.model_registry import canonical
from orchestrator.sandbox import command
from scripts.failure_atlas import REPO, require


def normal_split(entries, provenance, forbidden_hashes):
    """Use pinned path order and keep former calibration images out of assessment."""
    ordered = sorted(entries, key=lambda item: item[1]["path"])
    hashes = {entry["sha256"] for _, entry in ordered}
    require(len(hashes) == len(ordered) and not hashes & forbidden_hashes, "normal validation identities overlap")
    old_cal = provenance["development_calibration_count"]
    old_assessment = provenance["normal_assessment_count"]
    require(old_cal + old_assessment == len(ordered), "normal validation count differs from archived receipt")

    for group, subset in (("calibration", ordered[:old_cal]), ("assessment", ordered[old_cal:])):
        matched = sha256("\n".join("/data/" + entry["path"] for _, entry in subset).encode()).hexdigest()
        require(matched == provenance[f"{group}_path_sha256"], "normal split differs from archived receipt")
    minimum = math.ceil(1 / ALARM_TARGET)
    cut = max(old_cal, minimum)
    require(len(ordered) - cut >= minimum, "insufficient independent normal-only assessment scores")
    return ordered[:cut], ordered[cut:]


def authenticated_good_manifest(runtime, expected_fingerprint):
    manifest = json.loads(safe_path(runtime / "good_manifest.json", runtime).read_bytes())
    require(manifest_fingerprint(manifest) == expected_fingerprint,
            "approved good-only manifest differs from the checkpoint receipt")
    approved_root = Path(os.environ.get("LOCO_GOOD_ROOT", str(runtime / "good_data"))).resolve(strict=True)
    require(Path(manifest["root"]).resolve(strict=True) == approved_root, "manifest is outside the approved normal-only root")
    return manifest, validate_manifest(manifest)


def normal_readout(runtime, store, retained, feedback, development_manifest, threshold, deadline):
    """Use one opaque good image per no-network worker, with no mask mounts."""
    require(not store.is_paused(), "normal-only control is paused by the operator")
    enforce_disk(runtime, required_bytes=64 * 2**20, cleanup=False)

    manifest, paths = authenticated_good_manifest(runtime, feedback["training_manifest_sha256"])
    archive_root = store.path.parent / "retained_models"
    archive = safe_path(retained["archive"], archive_root)
    manifest_bytes = safe_path(archive / "run_manifest.json", archive_root).read_bytes()
    require(sha256(manifest_bytes).hexdigest() == retained["hashes"]["run_manifest.json"], "normal provenance changed")
    provenance = json.loads(manifest_bytes)
    pairs = list(zip(paths, manifest["images"]))
    selected = [item for item in pairs if item[1]["category"] == "juice_bottle" and item[1]["split"] == "validation/good"]
    forbidden = {item["sha256"] for item in manifest["images"] if item["split"] == "train/good"}
    forbidden.update(item["sha256"] for item in development_manifest["images"])
    calibration, assessment = normal_split(selected, provenance, forbidden)
    endpoints = feedback.get("inference_configuration", retained["configuration"].get("inference", {}))
    width = feedback["preprocessing_size"]
    calibration_count = provenance["development_calibration_count"]
    abort = threading.Event()
    errors = []
    poll = threading.Lock()
    last_poll = 0.
    operator_stopped = False

    def cancelled():
        nonlocal last_poll, operator_stopped
        with poll:
            now = time.monotonic()
            if not operator_stopped and now - last_poll >= .5:
                with closing(store.connect()) as db:
                    paused = db.execute("SELECT value FROM settings WHERE name='paused'").fetchone()
                operator_stopped = bool(paused and paused["value"] == "1")
                last_poll = now
        return operator_stopped or abort.is_set()

    scratch = safe_path(runtime / "controller", runtime)
    with TemporaryDirectory(prefix=".fdami-source-", dir=REPO / "candidates") as temporary, \
            TemporaryDirectory(prefix=".fdami-normal-", dir=scratch) as outputs:
        root = Path(temporary)
        source = root / "source"
        empty = root / "empty"
        source.mkdir()
        empty.mkdir()
        module = source / "model.py"
        source_bytes = safe_path(archive / "model.py", archive_root).read_bytes()
        require(sha256(source_bytes).hexdigest() == feedback["source_sha256"], "archived inference source changed")
        module.write_bytes(source_bytes)
        checkpoint = safe_path(archive / "model.pt", archive_root)
        checkpoint_manifest = safe_path(archive / "checkpoint_manifest.json", archive_root)

        def read_case(pair):
            path, record = pair
            try:
                if cancelled():
                    return None
                require(time.monotonic() < deadline, "normal-only control reached its elapsed time limit")
                require(sha256(path.read_bytes()).hexdigest() == record["sha256"], "approved normal input changed")
                with Image.open(path) as original:
                    out_width, out_height = original.size
                with TemporaryDirectory(prefix="normal-", dir=outputs) as output:
                    folder = Path(output)
                    args = command(REPO, module, empty, folder, [
                        "-m", "scripts.feedback_infer", "--size", str(width),
                        "--inference-config-json", json.dumps(endpoints, sort_keys=True),
                    ], input_files={"model.pt": checkpoint, "checkpoint_manifest.json": checkpoint_manifest,
                                    "image.png": path})
                    run_bounded(args, folder / "worker.log", min(30, deadline - time.monotonic()), cancelled)
                    validate_worker_outputs(folder, out_width, out_height)
                    scores = np.load(folder / "map.npy", allow_pickle=False)
                    score = json.loads((folder / "inference.json").read_bytes())["image_score"]
                    require(scores.shape == (out_height, out_width) and scores.dtype == np.float32 and
                            np.isfinite(scores).all() and np.isfinite(score), "invalid normal-only inference output")
                return record["sha256"], score
            except Exception as exc:
                errors.append(exc)
                abort.set()
                return None

        with ThreadPoolExecutor(max_workers=cpu_worker_count()) as pool:
            evaluated = list(pool.map(read_case, calibration + assessment))
        require(not operator_stopped, "normal-only control stopped by the operator")
        if errors:
            raise errors[0]

    origin = calibrate_image_threshold([score for _, score in evaluated[:calibration_count]], ALARM_TARGET)["threshold"]
    old_alarms = sum(score > threshold for _, score in evaluated[calibration_count:])
    receipt_alarms = provenance["evaluation"]["normal_assessment"]["false_positives"]
    error = abs(origin - threshold)
    parity = "MATCHED" if error <= 1e-5 and old_alarms == receipt_alarms else "MISMATCH"
    cal_scores, test_scores = dict(evaluated[:len(calibration)]), dict(evaluated[len(calibration):])
    return {
        **compare_normal_only_operating_points(cal_scores, test_scores, baseline=threshold),
        "status": "COMPLETE",
        "recipe": "path-sorted-first-20-calibration-remainder-assessment-v1",
        "n_calibration": len(cal_scores),
        "n_original_calibration": calibration_count,
        "n_original_assessment": provenance["normal_assessment_count"],
        "normal_manifest_sha256": feedback["training_manifest_sha256"],
        "calibration_split_sha256": canonical(sorted(cal_scores)),
        "assessment_split_sha256": canonical(sorted(test_scores)),
        "normal_score_receipt_sha256": canonical(evaluated),
        "saved_threshold_replay_abs_error": error,
        "saved_receipt_reproduction": parity,
        "original_split_threshold_on_cpu": origin,
        "original_assessment_alarms_on_cpu": old_alarms,
        "original_assessment_alarms_archived": receipt_alarms,
        "original_device": provenance["device"],
        "normal_worker_sha256": sha256((REPO / "scripts/feedback_infer.py").read_bytes()).hexdigest(),
    }
