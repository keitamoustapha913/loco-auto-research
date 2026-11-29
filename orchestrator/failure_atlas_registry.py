"""Append-only Failure Atlas evidence and a bounded, aggregate planning dossier."""
from contextlib import closing
import json
import math
import re
import time

from benchmark.failure_atlas import CORE_SLICES, DEFINITIONS, METRICS, MIN_SLICE_IMAGES, PROTOCOL, REGION_OUTCOMES
from orchestrator.model_registry import AP, FPR, LATENCY, MEMORY, PARAMETERS, SPRO, canonical, event


REPORT_EVENT = "FAILURE_ATLAS_REPORT"
VERSION = "failure-atlas-registry-v1"
AGENT_REPORTS = 2
AGENT_LIMIT_BYTES = 24_000
AGENT_SLICES = ("logical", "logical/fragmented", "logical/multiple_regions", "logical/any_small", "normal")
ENDPOINTS = (SPRO, AP, FPR, LATENCY, MEMORY, PARAMETERS, "dev_real/structural_au_spro_0_05_compatible",
             "dev_real/normal_false_positives", "dev_real/normal_images")
CELLS = ("a_only", "b_only", "both", "neither")
LABEL = "LOCO custom-split development feedback — not official full-test results"
FRAGMENTED = "logical/fragmented"


def diagnostic_digest(value, size=64):
    if not isinstance(value, str) or not re.fullmatch(rf"[a-f0-9]{{{size}}}", value):
        raise ValueError("invalid diagnostic fingerprint")
    return value


def _run_id(value):
    if not isinstance(value, str) or not re.fullmatch(r"[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}", value):
        raise ValueError("invalid originating run identity")
    return value


def _calibration(row):
    if not row:
        return {}
    return {
        "origin_run_id": _run_id(row["origin_run_id"]),
        "training_manifest_sha256": diagnostic_digest(row["training_manifest_sha256"]),
        "threshold": _number(row["threshold"]),
    }


def _number(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("invalid aggregate metric")
    return value


def _count(value):
    if type(value) is not int or not 0 <= value <= 100_000:
        raise ValueError("invalid aggregate denominator")
    return value


def _metric(record, max_count):
    n = _count(record["n_valid_images"])
    if n > max_count:
        raise ValueError("metric denominator exceeds its slice")
    if n < MIN_SLICE_IMAGES:
        return {"n_valid_images": n, "mean": None, "image_bootstrap_95": None}
    lower, upper = map(_number, record["image_bootstrap_95"])
    if lower > upper:
        raise ValueError("invalid aggregate interval")
    return {"n_valid_images": n, "mean": _number(record["mean"]), "image_bootstrap_95": [lower, upper]}


def _model_slices(slices):
    result = {}
    for name in CORE_SLICES:
        if name not in slices:
            continue
        row = slices[name]
        n = _count(row["n_images"])
        result[name] = {
            "n_images": n, "n_regions": _count(row["n_regions"]),
            "overlap_counts": {key: _count(row["overlap_counts"][key]) for key in CORE_SLICES
                               if key in row.get("overlap_counts", {})},
            "metrics": {key: _metric(row["metrics"][key], n) for key in METRICS if key in row["metrics"]},
        }
    return result


def _pair_slices(slices):
    result = {}
    for name in CORE_SLICES:
        if name not in slices:
            continue
        row = slices[name]
        n = _count(row["n_common_images"])
        n_success = _count(row["n_valid_success_images"])
        if n_success > n:
            raise ValueError("pair success denominator exceeds its slice")
        counts = None
        if n_success >= MIN_SLICE_IMAGES:
            counts = {key: _count(row["success_counts"][key]) for key in CELLS}
            if sum(counts.values()) != n_success:
                raise ValueError("paired success cells disagree with their denominator")
        result[name] = {
            "n_common_images": n, "n_valid_success_images": n_success, "success_counts": counts,
            "b_minus_a": {key: _metric(row["b_minus_a"][key], n) for key in METRICS if key in row["b_minus_a"]},
        }
        if "n_common_regions" in row:
            total = _count(row["n_common_regions"])
            regions = None
            if n >= MIN_SLICE_IMAGES and total:
                regions = {name: _count(row["region_outcomes"][name]) for name in REGION_OUTCOMES.values()}
                if sum(regions.values()) != total:
                    raise ValueError("paired region counts disagree with their denominator")
            result[name].update(n_common_regions=total, region_outcomes=regions)
    return result


def _snapshot(report):
    if report["status"] != "COMPLETE" or report["protocol"] != PROTOCOL:
        raise ValueError("only complete reports from the supported diagnostic protocol can be published")
    if not 1 <= len(report["models"]) <= 3 or len(report["pairs"]) > 3:
        raise ValueError("unsupported atlas comparison size")
    models = []
    for row in report["models"]:
        if row["status"] != "COMPLETE":
            raise ValueError("invalid diagnostic model receipt")
        identity = {key: diagnostic_digest(row[key]) for key in ("diagnostic_id", "retention_id", "checkpoint_sha256",
                                                   "model_source_sha256", "inference_config_sha256")}
        if "worker_sha256" in row:
            identity["worker_sha256"] = diagnostic_digest(row["worker_sha256"])
        models.append({
            **identity, "run_id": _run_id(row["run_id"]), "evaluation_id": diagnostic_digest(row["evaluation_id"], 24),
            "learning_seed": _number(row["learning_seed"]) if row["learning_seed"] is not None else None,
            "normal_calibration": _calibration(row.get("normal_calibration")),
            "endpoints": {key: _number(row["endpoints"][key]) for key in ENDPOINTS if key in row["endpoints"]},
            "slices": _model_slices(row["slices"]),
        })
    model_ids = [row["diagnostic_id"] for row in models]
    expected_pairs = {(a, b) for i, a in enumerate(model_ids) for b in model_ids[i + 1:]}
    seen = set()
    pairs = []
    for row in report["pairs"]:
        pair = row["a"], row["b"]
        if row["comparability"] != "VERIFIED" or pair in seen or pair not in expected_pairs:
            raise ValueError("unverified, duplicate or unattached paired comparison")
        seen.add(pair)
        pairs.append({"a": pair[0], "b": pair[1], "comparability": "VERIFIED", "slices": _pair_slices(row["slices"])})
    if len(set(model_ids)) != len(models) or seen != expected_pairs:
        raise ValueError("diagnostic model or paired evidence is incomplete")
    identity = {key: diagnostic_digest(report["identity"][key]) for key in
                ("cohort_id", "sample_set_sha256", "split_manifest_sha256", "scorer_sha256", "map_reader_sha256")
                if key in report["identity"]}
    for key in ("split_id", "evaluator_version", "restoration_contract", "threshold_policy"):
        if key in report["identity"]:
            value = report["identity"][key]
            if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9 .;_/-]{1,160}", value):
                raise ValueError("invalid diagnostic protocol identity")
            identity[key] = value
    if not {"cohort_id", "sample_set_sha256"} <= identity.keys():
        raise ValueError("diagnostic evidence lacks cohort identity")
    return {
        "version": VERSION, "protocol": PROTOCOL, "label": LABEL, "category": "juice_bottle",
        "status": "COMPLETE", "implementation_sha256": diagnostic_digest(report["implementation_sha256"]),
        "incumbent_revision": _count(report["incumbent_revision"]), "identity": identity,
        "models": models, "pairs": pairs,
        **{key: diagnostic_digest(report[key]) for key in ("automatic_id", "private_details_sha256") if key in report},
    }


def _cards(report):
    incumbent = report["models"][0]
    observed = incumbent["slices"].get(FRAGMENTED, {}).get("metrics", {})
    coverage = observed.get("coverage", {}).get("mean")
    ap = observed.get("pixel_ap", {}).get("mean")
    prevalence = observed.get("positive_pixel_fraction", {}).get("mean")
    if coverage is None or ap is None or prevalence is None or coverage >= .50 or ap <= prevalence:
        return []
    causes = (
        ("calibration", "The normal-only image-maximum operating point suppresses scores across otherwise well-ranked fragments.",
         "Use the saved threshold as baseline. Freeze maps and compare one alternative threshold specified using authorized "
         "normal-only calibration. Assess the operating point on separate normal images. Use a matching false-alarm target.",
         "Fragment coverage rises at comparable normal alarms and spill, with strong ranking on individual fragments.",
         "Coverage remains low at comparable normal alarms, or the apparent gain requires excess alarms or spill."),
        ("spatial_ranking", "High-ranking pixels are concentrated in the most salient fragments, leaving other fragments poorly ranked.",
         "Keep the checkpoint and maps frozen. Measure ranking separately for each connected fragment against exterior "
         "background, using connected logical regions as a descriptive control and checking support size.",
         "Pooled image AP remains high while ranking consistently drops on less salient fragments.",
         "Fragment-level ranking is consistently strong, and comparable normal-only recalibration restores coverage."),
    )
    cards = []
    for name, cause, test, prediction, falsification in causes:
        cards.append({
            "id": canonical((VERSION, report["report_id"], name)), "mechanism": name,
            "scope": "checkpoint", "diagnostic_id": incumbent["diagnostic_id"],
            "observed_failure": {"slice_id": FRAGMENTED, "symptom": "LOW_COVERAGE"},
            "candidate_cause": cause, "evidence_for": [{"report_id": report["report_id"], "slice_id": FRAGMENTED}],
            "evidence_against": [], "alternatives": [other[0] for other in causes if other[0] != name],
            "proposed_test": test, "predicted_signature": prediction, "falsification": falsification,
            "effect_of_interest": ["fragment coverage", "fragment ranking", "outside-mask spill", "normal alarms",
                                   "logical compatible AU-sPRO@5%", "logical pooled pixel AP"],
            "baseline": "Exact incumbent checkpoint and saved normal-only operating point.",
            "cost": "One bounded CPU replay of saved maps plus any authorized normal-only readouts. No training.",
            "shortcut_risks": "Large fragments can dominate pooled pixel AP. Repeated split inspection can overstate gains.",
            "status": "HYPOTHESIZED", "confidence": "LOW",
        })
    return cards


def publish_report(store, report, *, track=True):
    """Publish an authenticated replay result, never an agent-provided report file."""
    if store.read_only:
        raise PermissionError("publishing a diagnostic needs the trusted ledger writer")
    snapshot = _snapshot(report)
    report_id = canonical(snapshot)
    snapshot["report_id"] = report_id
    snapshot["hypotheses"] = _cards(snapshot)
    with closing(store.connect()) as db, db:
        db.execute("BEGIN IMMEDIATE")
        existing = db.execute("SELECT payload_json FROM events WHERE kind=? AND json_extract(payload_json,'$.report_id')=?",
                              (REPORT_EVENT, report_id)).fetchone()
        if existing:
            snapshot = json.loads(existing["payload_json"])
        else:
            event(db, REPORT_EVENT, snapshot, snapshot["models"][0]["run_id"])
        if track:
            for model in snapshot["models"]:
                _enqueue_tracking(db, snapshot, model)
    return report_id


def _enqueue_tracking(db, report, model):
    run_id = model["run_id"]
    run = db.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
    if run is None or run["category"] != report["category"]:
        raise ValueError("tracked diagnostic requires the originating run")
    data = {key: run[key] for key in ("run_id", "status", "category", "stage", "candidate_id", "hypothesis_id",
                                     "git_sha", "manifest_sha256", "created_at", "started_at", "finished_at")}
    data.update(metrics={}, params={}, failure_atlas={
        "report_id": report["report_id"], "protocol": PROTOCOL, "label": LABEL, "identity": report["identity"],
        "model": model, "related_pairs": [pair for pair in report["pairs"] if model["diagnostic_id"] in (pair["a"], pair["b"])],
        "hypotheses": [card for card in report["hypotheses"] if card["diagnostic_id"] == model["diagnostic_id"]],
    })
    db.execute("INSERT OR IGNORE INTO tracking_outbox(event_key,run_id,payload_json,created_at) VALUES(?,?,?,?)",
               (f"{run_id}:failure-atlas:{report['report_id']}", run_id, json.dumps(data, allow_nan=False), time.time()))


def load_reports(store, *, limit=20, category=None):
    """Read historical evidence and join current replay availability separately."""
    with closing(store.connect()) as db:
        db.execute("BEGIN")
        records = db.execute("SELECT payload_json FROM events WHERE kind=? "
                             "AND (? IS NULL OR json_extract(payload_json, '$.category')=?) ORDER BY id DESC LIMIT ?",
                             (REPORT_EVENT, category, category, max(1, min(limit, 40))))
        reports = [json.loads(row["payload_json"]) for row in records]
        for report in reports:
            control = _linked_control(db, report["report_id"])
            if control:
                report["frozen_control"] = control
            for model in report["models"]:
                row = db.execute("SELECT value FROM settings WHERE name=?", ("artifact_retention:" + model["run_id"],)).fetchone()
                model["artifact_status"] = json.loads(row[0])["status"] if row else "FULL"
    return reports


def agent_evidence(store, *, category=None):
    """Explicit projection for agent mounts. The full ledger record stays outside."""
    from orchestrator.automatic_atlas import recent_comparisons

    evidence = {"version": VERSION, "label": LABEL, "interpretation": DEFINITIONS["uncertainty"], "reports": [],
                "automatic_comparisons": recent_comparisons(store, category=category)}
    recent = load_reports(store, limit=AGENT_REPORTS, category=category)
    if not any("frozen_control" in report for report in recent):
        with closing(store.connect()) as db:
            row = db.execute("SELECT payload_json FROM events WHERE kind=? ORDER BY id DESC LIMIT 1", (CONTROL_EVENT,)).fetchone()
        if row:
            control = json.loads(row[0])
            evidence["latest_frozen_control"] = {"report_id": control["report_id"], **_control_dossier(control)}
    for source in recent:
        report = {key: source[key] for key in ("report_id", "protocol", "category", "incumbent_revision", "hypotheses")}
        report["identity"] = {key: source["identity"][key] for key in ("cohort_id", "sample_set_sha256", "split_manifest_sha256", "scorer_sha256")
                              if key in source["identity"]}
        report["models"] = [{key: model[key] for key in ("diagnostic_id", "run_id", "evaluation_id", "checkpoint_sha256",
                            "learning_seed", "artifact_status", "endpoints")} for model in source["models"]]
        if "frozen_control" in source:
            report["frozen_control"] = _control_dossier(source["frozen_control"])
        report["slices"] = {}
        for name in AGENT_SLICES:
            rows = []
            for model in source["models"]:
                row = model["slices"].get(name)
                if row:
                    rows.append({"diagnostic_id": model["diagnostic_id"], "n_images": row["n_images"],
                                 "n_regions": row["n_regions"], "metrics": {key: row["metrics"][key] for key in
                                  ("coverage", "success", "spill", "pixel_ap", "normal_alarm") if key in row["metrics"]}})
            if not rows:
                continue
            pairs = []
            for pair in source["pairs"]:
                row = pair["slices"].get(name)
                if row:
                    pairs.append({"a": pair["a"], "b": pair["b"], "n_common_images": row["n_common_images"],
                                  "success_counts": row["success_counts"],
                                  "coverage_delta": row["b_minus_a"].get("coverage"),
                                  "region_outcomes": row.get("region_outcomes"),
                                  "spill_delta": row["b_minus_a"].get("spill"),
                                  "normal_alarm_delta": row["b_minus_a"].get("normal_alarm")})
            report["slices"][name] = {"models": rows, "pairs": pairs}
        evidence["reports"].append(report)
        if len(json.dumps(evidence, sort_keys=True, allow_nan=False).encode()) > AGENT_LIMIT_BYTES:
            evidence["reports"].pop()
            break
    return evidence


CONTROL_EVENT = "FAILURE_ATLAS_FROZEN_CONTROL"


def _control_calibration(calibration, n_fragmented):
    if calibration["status"] != "COMPLETE":
        if calibration["status"] != "UNAVAILABLE":
            raise ValueError("unsupported experimental calibration receipt")
        return {
            "status": "UNAVAILABLE", "reason": "NORMAL_ONLY_SCORE_RECEIPTS_UNAVAILABLE",
            "n_original_calibration": _count(calibration["n_original_calibration"]),
            "n_original_assessment": _count(calibration["n_original_assessment"]),
        }

    from benchmark.failure_atlas_controls import ALARM_TARGET, calibration_readout

    pairs = ("baseline", "alternative")
    n_development = _count(calibration["n_development_normals"])
    n_calibration = _count(calibration["n_calibration"])
    n_assessment = _count(calibration["n_assessment"])
    if min(n_calibration, n_assessment) < math.ceil(1 / ALARM_TARGET):
        raise ValueError("insufficient verified normal-only scores")
    record = {
        "status": "COMPLETE",
        "thresholds": {key: _number(calibration["thresholds"][key]) for key in pairs},
        "normal_alarms": {key: _count(calibration["normal_alarms"][key]) for key in pairs},
        "development_normal_alarms": {key: _count(calibration["development_normal_alarms"][key]) for key in pairs},
        "n_calibration": n_calibration, "n_assessment": n_assessment, "n_development_normals": n_development,
        "fragmented_coverage_delta": _metric(calibration["fragmented_coverage_delta"], n_fragmented),
        "fragmented_spill_delta": _metric(calibration["fragmented_spill_delta"], n_fragmented),
        "saved_threshold_replay_abs_error": _number(calibration["saved_threshold_replay_abs_error"]),
        "original_split_threshold_on_cpu": _number(calibration["original_split_threshold_on_cpu"]),
        "original_assessment_alarms_on_cpu": _count(calibration["original_assessment_alarms_on_cpu"]),
        "original_assessment_alarms_archived": _count(calibration["original_assessment_alarms_archived"]),
        "n_original_calibration": _count(calibration["n_original_calibration"]),
        "n_original_assessment": _count(calibration["n_original_assessment"]),
        **{key: diagnostic_digest(calibration[key]) for key in ("normal_manifest_sha256", "calibration_split_sha256",
            "assessment_split_sha256", "normal_score_receipt_sha256", "normal_worker_sha256")},
    }
    if (max(record["normal_alarms"].values()) > n_assessment or
            max(record["development_normal_alarms"].values()) > n_development or
            record["calibration_split_sha256"] == record["assessment_split_sha256"] or
            record["saved_threshold_replay_abs_error"] < 0 or
            max(record["original_assessment_alarms_on_cpu"], record["original_assessment_alarms_archived"]) >
            record["n_original_assessment"]):
        raise ValueError("normal control receipts do not match the declared population or operating-point parity")
    if abs(record["original_split_threshold_on_cpu"] - record["thresholds"]["baseline"]) != record["saved_threshold_replay_abs_error"]:
        raise ValueError("original replay threshold does not reconcile with the saved threshold")
    matched = (record["saved_threshold_replay_abs_error"] <= 1e-5 and
               record["original_assessment_alarms_on_cpu"] == record["original_assessment_alarms_archived"])
    record["saved_receipt_reproduction"] = "MATCHED" if matched else "MISMATCH"
    record["comparable"] = record["normal_alarms"]["baseline"] == record["normal_alarms"]["alternative"]
    record["readout"] = calibration_readout(record, record)
    if record["readout"] != calibration["readout"]:
        raise ValueError("normal control interpretation differs from paired results")
    return record


def publish_control(store, outcome):
    """Append a trusted fixed-map observation linked to both parent cause cards."""
    from benchmark.failure_atlas_controls import PROTOCOL as CONTROL_PROTOCOL, RANK_METRICS, spatial_readout

    if store.read_only:
        raise PermissionError("publishing a frozen control needs the trusted ledger writer")
    if outcome["protocol"] != CONTROL_PROTOCOL or outcome["status"] not in {"PARTIAL", "COMPLETE"}:
        raise ValueError("unsupported frozen-control receipt")
    ranking = outcome["ranking"]
    n = _count(ranking["n_logical_images"])
    n_frag = _count(ranking["n_fragmented_images"])
    if n_frag > n:
        raise ValueError("fragmented counts exceed the logical cohort")
    calibration = _control_calibration(outcome["calibration"], n_frag)
    if (calibration["status"] == "COMPLETE") != (outcome["status"] == "COMPLETE"):
        raise ValueError("frozen control completion status differs from calibration evidence")
    readout = ranking["spatial_readout"]
    record = {
        **{key: diagnostic_digest(outcome[key]) for key in ("report_id", "diagnostic_id", "implementation_sha256")},
        "status": outcome["status"], "protocol": CONTROL_PROTOCOL, "label": LABEL,
        "ranking": {"n_logical_images": n, "n_fragmented_images": n_frag,
                    "n_disconnected_fragments": _count(ranking["n_disconnected_fragments"]),
                    "spatial_readout": readout},
        "calibration": calibration,
    }
    for group, count in (("fragmented", n_frag), ("connected_control", n - n_frag)):
        record["ranking"][group] = {key: _metric(ranking[group][key], count) for key in RANK_METRICS}
    if spatial_readout(record["ranking"]["fragmented"]["area_matched_rank_gap"]) != readout:
        raise ValueError("spatial readout differs from the matched ranking result")
    with closing(store.connect()) as db, db:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute("SELECT payload_json FROM events WHERE kind=? AND json_extract(payload_json,'$.report_id')=?",
                         (REPORT_EVENT, record["report_id"])).fetchone()
        if not row:
            raise ValueError("frozen control lacks a linked atlas report")
        report = json.loads(row["payload_json"])
        baseline = report["models"][0]
        if baseline["diagnostic_id"] != record["diagnostic_id"] or not report["hypotheses"]:
            raise ValueError("frozen control lacks linked hypotheses for the recorded incumbent")
        if (baseline["slices"]["logical"]["n_images"], baseline["slices"][FRAGMENTED]["n_images"]) != (n, n_frag):
            raise ValueError("frozen control counts differ from the linked cohort")
        if calibration["status"] == "COMPLETE":
            saved = baseline["normal_calibration"]
            if (saved["threshold"] != calibration["thresholds"]["baseline"] or
                    saved["training_manifest_sha256"] != calibration["normal_manifest_sha256"] or
                    baseline["slices"]["normal"]["n_images"] != calibration["n_development_normals"]):
                raise ValueError("normal control differs from the linked calibration and development baseline")
        worst_rank = record["ranking"]["fragmented"]["worst_fragment_auroc"]["image_bootstrap_95"]
        supports_calibration = (calibration.get("readout") == "COVERAGE_GAIN_WITH_MATCHED_CONTROLS"
                                and worst_rank is not None and worst_rank[0] >= .80)
        record["hypotheses"] = [
            {"id": card["id"], "mechanism": card["mechanism"],
             "status": "SUPPORTED" if card["mechanism"] == "calibration" and supports_calibration else "INCONCLUSIVE"}
            for card in report["hypotheses"]
        ]
        control_id = canonical(record)
        record["control_id"] = control_id
        previous = db.execute("SELECT 1 FROM events WHERE kind=? AND json_extract(payload_json,'$.control_id')=?",
                              (CONTROL_EVENT, control_id)).fetchone()
        if not previous:
            event(db, CONTROL_EVENT, record, baseline["run_id"])
    return control_id


def _linked_control(db, report_id):
    row = db.execute("SELECT payload_json FROM events WHERE kind=? AND json_extract(payload_json,'$.report_id')=? "
                     "ORDER BY (json_extract(payload_json,'$.status')='COMPLETE') DESC, id DESC LIMIT 1",
                     (CONTROL_EVENT, report_id)).fetchone()
    return json.loads(row["payload_json"]) if row else None


def _control_dossier(record):
    ranking = record["ranking"]
    fragment = ranking["fragmented"]
    return {
        **{key: record[key] for key in ("control_id", "protocol", "status", "calibration", "hypotheses")},
        "spatial_readout": ranking["spatial_readout"], "n_fragmented_images": ranking["n_fragmented_images"],
        "worst_fragment_auroc": fragment["worst_fragment_auroc"],
        "within_annotation_rank_gap": fragment["within_annotation_rank_gap"],
        "area_matched_rank_gap": fragment["area_matched_rank_gap"],
    }
