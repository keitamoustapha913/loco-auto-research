"""Bounded automatic and historical replay of trusted development heatmaps."""
import argparse
from contextlib import closing
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import subprocess
import time
from tempfile import NamedTemporaryFile

from orchestrator import model_registry as registry
from orchestrator.failure_atlas_registry import REPORT_EVENT, publish_report
from orchestrator.rolling_retention import availability
from orchestrator.state_store import StateStore

PIN_EVENT = "FAILURE_ATLAS_BASELINE_PINNED"
OUTCOME_EVENT = "FAILURE_ATLAS_COMPARISON"
MAX_REPLAY_SECONDS = 45


class AtlasUnavailable(ValueError):
    """Expected absence of a compatible retained readout."""


def pin_incumbents(store, run_id, campaign_id):
    """Save the first pre-scoring incumbent snapshot for a scheduled run."""
    with closing(store.connect()) as db, db:
        db.execute("BEGIN IMMEDIATE")
        prior = db.execute("SELECT payload_json FROM events WHERE kind=? AND run_id=? ORDER BY id LIMIT 1",
                           (PIN_EVENT, run_id)).fetchone()
        if prior:
            return json.loads(prior[0])
        heads = {}
        for name, value in db.execute("SELECT name,value FROM settings WHERE name LIKE 'research_incumbent:%'"):
            head = json.loads(value)
            if head.get("category") != "juice_bottle":
                continue
            row = db.execute("SELECT run_id FROM events WHERE kind='MODEL_RETAINED' AND "
                             "json_extract(payload_json,'$.retention_id')=? ORDER BY id DESC LIMIT 1",
                             (head["retention_id"],)).fetchone()
            if row:
                heads[name[len(registry.RESEARCH_PREFIX):]] = {
                    "retention_id": head["retention_id"], "run_id": row[0], "revision": head["revision"],
                }
        pin = {"campaign_id": campaign_id, "heads": heads}
        registry.event(db, PIN_EVENT, pin, run_id)
    return pin


def existing_pin(store, run_id, campaign_id, *, evaluation_id=None, historical_heads=None):
    with closing(store.connect()) as db:
        row = db.execute("SELECT payload_json FROM events WHERE kind=? AND run_id=? ORDER BY id LIMIT 1",
                         (PIN_EVENT, run_id)).fetchone()
        if row:
            return json.loads(row[0])
        if historical_heads is None and evaluation_id:
            historical_heads = {}
            markers = db.execute(
                "SELECT kind,run_id,payload_json FROM events WHERE "
                "kind IN ('RESEARCH_INCUMBENT_SELECTED','RESEARCH_INCUMBENT_UNAVAILABLE') AND id < "
                "(SELECT MIN(id) FROM events WHERE kind='REAL_DEVELOPMENT_FEEDBACK' AND run_id=? "
                "AND json_extract(payload_json,'$.evaluation_id')=?) ORDER BY id",
                (run_id, evaluation_id),
            )
            for kind, marker_run, payload in markers:
                _add_head(historical_heads, kind, marker_run, json.loads(payload))
    return {"campaign_id": campaign_id, "heads": historical_heads or {}}


def _add_head(heads, kind, run_id, marker):
    cohort_id = marker["cohort_id"]
    if kind == "RESEARCH_INCUMBENT_UNAVAILABLE":
        heads.pop(cohort_id, None)
    elif marker.get("category") == "juice_bottle":
        heads[cohort_id] = {"retention_id": marker["retention_id"], "run_id": run_id,
                            "revision": marker["revision"]}


def _record(db, kind, key, value):
    row = db.execute(f"SELECT payload_json FROM events WHERE kind=? AND json_extract(payload_json,'$.{key}')=? "
                     "ORDER BY id DESC LIMIT 1", (kind, value)).fetchone()
    return json.loads(row[0]) if row else None


def _comparison(runtime, store, run_id, summary, pin, deadline_seconds, cancel):
    from benchmark.feedback_artifacts import safe_path
    from orchestrator.budgets import enforce_disk
    from scripts.failure_atlas import replay_pair

    started = time.monotonic()

    if not pin["heads"]:
        raise AtlasUnavailable("NO_PINNED_INCUMBENT")
    if availability(store, run_id)["status"] != "FULL":
        raise AtlasUnavailable("ARTIFACT_RETIRED")
    job_root = runtime / "jobs"
    expected = job_root / run_id / "feedback" / summary["evaluation_id"]
    folder = safe_path(summary["artifact_dir"], job_root)
    if folder != expected:
        raise ValueError("unexpected evaluation receipt directory")
    payload = safe_path(folder / "case_scores.json", job_root).read_bytes()
    if sha256(payload).hexdigest() != summary["cache_artifact_hashes"]["case_scores.json"]:
        raise ValueError("evaluation case receipt hash changed")
    sample_hash = registry.canonical(sorted((row["category"], row["source_sha256"]) for row in json.loads(payload)))
    cohort_id, _ = registry.cohort(summary, sample_hash)
    head = pin["heads"].get(cohort_id)
    if not head:
        raise AtlasUnavailable("NO_COMPATIBLE_PINNED_INCUMBENT")
    with closing(store.connect()) as db:
        candidate = db.execute(
            "SELECT payload_json FROM events WHERE kind='MODEL_RETAINED' AND run_id=? "
            "AND json_extract(payload_json,'$.evaluation_id')=? ORDER BY id DESC LIMIT 1",
            (run_id, summary["evaluation_id"]),
        ).fetchone()
    with closing(store.connect()) as db:
        baseline = _record(db, "MODEL_RETAINED", "retention_id", head["retention_id"])
        row = db.execute(
            "SELECT payload_json FROM events WHERE kind='REAL_DEVELOPMENT_FEEDBACK' AND run_id=? "
            "AND json_extract(payload_json,'$.evaluation_id')=? ORDER BY id DESC LIMIT 1",
            (head["run_id"], baseline["evaluation_id"]),
        ).fetchone() if baseline else None
    if not row or availability(store, head["run_id"])["status"] != "FULL":
        raise AtlasUnavailable("INCUMBENT_ARTIFACT_UNAVAILABLE")
    baseline_feedback = json.loads(row[0])
    if baseline_feedback["cache_identity"] == summary["cache_identity"]:
        raise AtlasUnavailable("IDENTICAL_FROZEN_READOUT")
    if candidate:
        challenger = json.loads(candidate[0])
    else:
        checkpoint = safe_path(job_root / run_id / "checkpoint/model.pt", job_root)
        enforce_disk(runtime, required_bytes=checkpoint.stat().st_size + 2**20, cleanup=False)
        challenger = registry.retain(store, run_id, summary)
        from orchestrator.mlflow_tracker import enqueue_run_tracking
        enqueue_run_tracking(store, run_id, event_key_suffix="retained:" + challenger["retention_id"])
    details = []
    report = replay_pair(runtime, store, head["revision"], [(baseline, baseline_feedback), (challenger, summary)],
                         deadline_seconds=deadline_seconds, fast=True, cancel=cancel, details=details, started=started)
    return report, details


def _details_path(runtime, automatic_id):
    from benchmark.feedback_artifacts import safe_path
    from orchestrator.failure_atlas_registry import diagnostic_digest

    directory = runtime / "controller" / "failure_atlas_details"
    return safe_path(directory / (diagnostic_digest(automatic_id) + ".json"), runtime)


def _save_details(runtime, automatic_id, rows):
    path = _details_path(runtime, automatic_id)
    path.parent.mkdir(mode=0o700, exist_ok=True)
    data = json.dumps(rows, sort_keys=True, allow_nan=False).encode()
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError("trusted region details disagree with replay")
    else:
        with NamedTemporaryFile(dir=path.parent, prefix=".atlas-", delete=False) as stream:
            staging = Path(stream.name)
            stream.write(data)
        staging.replace(path)
    return sha256(data).hexdigest()


def load_private_details(runtime, report):
    """Human review only. Case details never flow through the agent dossier."""
    data = _details_path(runtime, report["automatic_id"]).read_bytes()
    if sha256(data).hexdigest() != report["private_details_sha256"]:
        raise ValueError("trusted region details hash changed")
    return json.loads(data)


def _compact(outcome, report):
    pair = report["pairs"][0]["slices"]
    logical, normal = pair.get("logical", {}), pair.get("normal", {})
    outcome.update(
        status="COMPLETE", report_id=report["report_id"], baseline_run_id=report["models"][0]["run_id"],
        logical_regions=logical.get("region_outcomes"),
        logical_spill_delta=logical.get("b_minus_a", {}).get("spill", {}).get("mean"),
        normal_alarm_delta=normal.get("b_minus_a", {}).get("normal_alarm", {}).get("mean"),
    )


def compare_feedback(runtime, store, run_id, summary, pin, *, deadline_seconds, cancel=None, retry_temporary=False):
    """Reuse completed/rejected receipts on retries and isolate optional replay failures."""
    if summary.get("status") != "COMPLETE_COMPATIBLE_DEVELOPMENT":
        return None
    evaluation_id = summary["evaluation_id"]
    automatic_id = registry.canonical([run_id, evaluation_id])
    from benchmark.feedback_artifacts import safe_path
    from orchestrator.budgets import DiskBudgetExceeded

    outcome = {"automatic_id": automatic_id, "run_id": run_id, "evaluation_id": evaluation_id,
               "campaign_id": pin["campaign_id"]}
    lock_dir = safe_path(runtime / "controller" / "failure-atlas-locks", runtime)
    lock_dir.mkdir(exist_ok=True, mode=0o700)
    lock_path = lock_dir / automatic_id
    with lock_path.open("a+") as lock:
        # The campaign may still finish scoring if an operator holds the replay lock.
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return dict(outcome, status="DEFERRED", reason="PAIR_IN_PROGRESS")
        with closing(store.connect()) as db:
            existing = _record(db, OUTCOME_EVENT, "automatic_id", automatic_id)
            if existing and not (retry_temporary and existing.get("reason") in
                                 {"REPLAY_BUDGET_OR_CANCELLED", "ARTIFACTS_BUSY", "DISK_BUDGET"}):
                return existing
            report = _record(db, REPORT_EVENT, "automatic_id", automatic_id)
        if report:
            _compact(outcome, report)
        else:
            try:
                if deadline_seconds <= 0 or cancel and cancel():
                    raise TimeoutError()
                # The same lock prevents storage cleanup from retiring or repacking
                # these artifacts while a live or historical comparison reads them.
                guards = safe_path(runtime / "controller" / "feedback.lock", runtime)
                with guards.open("a+") as guard:
                    fcntl.flock(guard, fcntl.LOCK_SH | fcntl.LOCK_NB)
                    replay, details = _comparison(runtime, store, run_id, summary, pin, deadline_seconds, cancel)
                    digest = _save_details(runtime, automatic_id, details)
                    report_id = publish_report(store, dict(replay, automatic_id=automatic_id, private_details_sha256=digest))
                    _compact(outcome, dict(replay, report_id=report_id))
            except AtlasUnavailable as exc:
                outcome.update(status="UNAVAILABLE", reason=str(exc))
            except BlockingIOError:
                outcome.update(status="UNAVAILABLE", reason="ARTIFACTS_BUSY")
            except DiskBudgetExceeded:
                outcome.update(status="UNAVAILABLE", reason="DISK_BUDGET")
            except FileNotFoundError:
                outcome.update(status="UNAVAILABLE", reason="ARTIFACT_MISSING")
            except TimeoutError:
                outcome.update(status="UNAVAILABLE", reason="REPLAY_BUDGET_OR_CANCELLED")
            except (OSError, EOFError, ValueError, KeyError, TypeError, RuntimeError, sqlite3.Error, subprocess.SubprocessError) as exc:
                outcome.update(status="UNAVAILABLE", reason="VERIFICATION_FAILED", error_type=type(exc).__name__)
        with closing(store.connect()) as db, db:
            registry.event(db, OUTCOME_EVENT, outcome, run_id)
    return outcome


def pending_artifact_runs(db):
    """Protect both sides while an active campaign owes a paired replay."""
    pending = db.execute(
        "SELECT p.run_id,p.payload_json FROM events p JOIN campaigns c "
        "ON c.id=json_extract(p.payload_json,'$.campaign_id') "
        "WHERE p.kind=? AND c.status IN ('RUNNING','PAUSED','STOPPING') AND ("
        "(p.id=(SELECT MAX(q.id) FROM events q WHERE q.kind=p.kind "
        "AND json_extract(q.payload_json,'$.campaign_id')=c.id) AND "
        "NOT EXISTS(SELECT 1 FROM events f WHERE f.kind='REAL_DEVELOPMENT_FEEDBACK' AND f.run_id=p.run_id)) OR "
        "EXISTS(SELECT 1 FROM events f WHERE f.kind='REAL_DEVELOPMENT_FEEDBACK' AND f.run_id=p.run_id "
        "AND json_extract(f.payload_json,'$.status')='COMPLETE_COMPATIBLE_DEVELOPMENT')) "
        "AND NOT EXISTS(SELECT 1 FROM events o WHERE o.kind=? AND o.run_id=p.run_id)",
        (PIN_EVENT, OUTCOME_EVENT),
    )
    protected = set()
    for run_id, payload in pending:
        protected.add(run_id)
        protected.update(head["run_id"] for head in json.loads(payload)["heads"].values())
    return protected


def recent_comparisons(store, *, limit=8, category=None, run_ids=None):
    scope, parameters = [], [OUTCOME_EVENT]
    if category is not None:
        scope.append("EXISTS (SELECT 1 FROM runs r WHERE r.run_id=e.run_id AND r.category=?)")
        parameters.append(category)
    if run_ids is not None:
        scope.append("e.run_id IN (SELECT value FROM json_each(?))")
        parameters.append(json.dumps(list(run_ids)))
    where = "".join(" AND " + clause for clause in scope)
    ordering = " ORDER BY e.id DESC"
    if run_ids is None:
        ordering += " LIMIT ?"
        parameters.append(limit)
    with closing(store.connect()) as db:
        rows = db.execute("SELECT e.payload_json FROM events e WHERE e.kind=?" + where + ordering, parameters)
        return [json.loads(row[0]) for row in rows]


def backfill_campaign(runtime, store, campaign_id):
    """Use each campaign run's latest feedback and the incumbent at scoring time."""
    with closing(store.connect()) as db:
        if not db.execute("SELECT 1 FROM campaigns WHERE id=?", (campaign_id,)).fetchone():
            raise ValueError("campaign not found")
        candidates = db.execute(
            "SELECT e.id,e.run_id,e.payload_json FROM events e JOIN campaign_runs cr USING(run_id) "
            "WHERE cr.campaign_id=? AND e.kind='REAL_DEVELOPMENT_FEEDBACK' AND e.id=(SELECT MAX(id) FROM events "
            "WHERE run_id=e.run_id AND kind=e.kind) ORDER BY e.id", (campaign_id,),
        ).fetchall()
        markers = db.execute(
            "SELECT e.id,e.kind,e.run_id,e.payload_json FROM events e "
            "WHERE kind IN ('RESEARCH_INCUMBENT_SELECTED','RESEARCH_INCUMBENT_UNAVAILABLE') "
            "AND e.id<=? ORDER BY e.id", (candidates[-1]["id"] if candidates else 0,),
        ).fetchall()
    heads, outcomes = {}, []
    offset = 0
    for evaluation in candidates:
        while offset < len(markers) and markers[offset]["id"] < evaluation["id"]:
            marker = markers[offset]
            _add_head(heads, marker["kind"], marker["run_id"], json.loads(marker["payload_json"]))
            offset += 1
        rid = evaluation["run_id"]
        pin = existing_pin(store, rid, campaign_id, historical_heads=dict(heads))
        result = compare_feedback(runtime, store, rid, json.loads(evaluation["payload_json"]), pin,
                                  deadline_seconds=MAX_REPLAY_SECONDS, retry_temporary=True)
        if result:
            outcomes.append(result)
    return outcomes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--campaign-id", required=True)
    opts = parser.parse_args()
    runtime = opts.runtime.resolve(strict=True)
    store = StateStore(runtime / "controller" / "experiments.sqlite")
    print(json.dumps(backfill_campaign(runtime, store, opts.campaign_id), sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
