# Controller failures and repair ownership

Campaign `9b7a82b8-7c69-4a89-87ee-c83d5baa7c72` recorded 75 unbound-local
validation failures. An import inside the new-training branch of the Implementer
validation closure made `time_based` local to that closure. The all-frozen branch
skipped the import and then used it for campaign-aware CPU validation. The import
now precedes both branches. The regression exercises `implement_proposal` with a
real active CampaignState, a frozen diagnostic provider, CPU validation, and no
training functions. It failed at the original binding before the correction.

## Ownership, not exception wording

Known generated-work checks raise `CandidateValidationError`, adapter contract
errors, `PlanningValidationError` or `InvalidAgentOutput`. These can use the
existing bounded correction and ten-failure recovery policy. Isolated candidate
imports/test workers report an explicit result marker; failure before that result
is infrastructure failure, not an assertion about candidate correctness. Unknown
Python exceptions, including a raw ValueError in trusted helpers, do not become
candidate repair requests. Successful-stage ledger updates are a separate trusted
phase, even when the preceding candidate validation passed.

`TrustedControllerError` records the full exception chain/traceback, operation,
source-code version, trusted locations and a stable fingerprint excluding candidate
IDs and dynamic messages. The durable `TRUSTED_INFRASTRUCTURE_ERROR` event is not
fed to the candidate Implementer as a repair request. Unknown planning/scoring
infrastructure exceptions are not silently converted into invalid agent output or
scientific negative results.

A pre-dispatch fault isolated to frozen-diagnostic validation quarantines that
operation for the campaign/code version. The same branch is blocked before another
Implementer invocation, including different hypotheses and controller restarts.
The Researcher sees the unavailable operation and must choose a safe executable
investigation or report the limitation. Pure frozen readouts without a diagnostic
provider do not require implementation. There is no architecture prescription.

Safe isolated recovery immediately uses the existing verified-state restoration;
it does not first burn ten candidate retries. Pending comparisons remain
INCOMPLETE, their plans and checkpoints are preserved, and abandoned attempts are
not replayed. Verified completed stages stay reusable. Fatal/unknown execution or
state-commit defects, unavailable verified recovery and integrity/safety failures
stop the campaign safely. The original campaign start/deadline is never reset.
A reviewed trusted-code correction changes the operation-version identity; this
never automatically resumes a stopped campaign or changes its authorization.

## Missing implementation files

The five missing-model failures had empty/no-work implementation responses. Saved
caveats explicitly cited the role instruction “Run only pre-approved bounded
commands via trusted runner.” That named no available agent tool. The actual
Codex Bubblewrap command supplies a writable `/workspace/candidates/<id>` mount,
mounted charter/program/evidence and the existing Codex shell/editing interface.
The controller's trusted candidate runner runs after the response, not as an agent
command tool. The role and invocation now explain that distinction and give exact
sandbox paths, without adding mounts, privileges, tools or security flags.

Validation requires actual model.py plus an implemented_files entry identifying
it, then source/interface and CPU-test checks. A blocked/empty response cannot
silently accept leftover files. Missing files return the exact required sandbox
path and remain candidate-owned errors. CPU/static work is permitted only within
the existing assigned mounts; GPU jobs, installs, protected edits and credential
access remain prohibited. Real historical CLI tool transcripts were not retained,
so exact per-call tool availability or internal agent reasoning cannot be proven
from caveats alone. Offline tests demonstrate that the production mounts support
policy reads and candidate file creation without invoking Codex.

## Verification boundaries

Offline tests cover the actual active frozen-only controller branch, new-training
validation, readout-only reuse, explicit candidate repairs, raw trusted failures,
durable operation blocking, safe independent continuation, fatal recovery,
immutable retained archives, ten recoverable failures and original deadlines.
CPU Bubblewrap tests use artificial fixtures/dummy credentials. No live agents,
GPU work, real-development evaluation or campaigns are run by this maintenance.
No model, metric definition, selection weight, live configuration or scientific
record is changed. Future adapter validators must explicitly identify genuine
candidate errors; unknown infrastructure errors intentionally fail closed.

Final offline verification: `LOCO_TEST_BWRAP=1 .venv/bin/python -m pytest -o addopts= -q`
passed **602 tests**, with no skips. This includes the actual active-campaign
all-frozen validation closure using real CPU Bubblewrap import and pytest, while
agent calls are mocked. The seed-607 incumbent archive for run
`0891b9a1-5f10-5611-80a2-cb9d1398e54b` was checked read-only: every recorded archive
hash verified and its exploratory selection score remained 0.7296111124829123.
Live Codex compliance with the clarified instructions remains unverified; no new
agent call or scientific evaluation was performed.

## October 28 checkpoint-loading compatibility repair

Run `9e4069ab-7b82-5218-adfb-3bef31b59278` completed 900.005 seconds of
training and 136,132 optimizer updates. Its original loader required
`schedule_trace.json`, but the development worker mounts only the weights,
checkpoint manifest and one opaque image. All four workers failed in `load()`
with `ValueError: authentic trace artifact missing or mismatched`. The stored
trace and weight hashes were valid; the trace was unavailable inside the worker.
The generic subprocess error incorrectly made this a fatal controller blocker.

The historical candidate remains unchanged at source SHA256
`0514aeda3d1f0f6e3fcc4c9dfc7550d12925f56a6f974c4af1ba12e5f85b5c45`.
The separate `candidates/dense_quadrant_group_statistics_loader_v2/model.py`
revision changes only `load()`. It hashes the exact original sorted-JSON
serialization of the embedded trace against the authenticated trace digest.
Missing/unverified/corrupt trace metadata and mismatched weights are rejected.
An optional sidecar, when present, must still pass the original integrity checks.
`packaging_repair.json` pins both source identities and original checkpoint hashes.
No checkpoint bytes or scientific definitions change.

Before scientific training, `execute_run` now creates a two-update disposable
CPU checkpoint from train/good through the existing training-phase worker, then
loads it using the actual restricted CPU evaluation worker and allowlist. The
CPU check precedes CUDA smoke and full training, shares the original job/campaign
deadline, and uses a representative normal input. Frozen jobs check their copied
checkpoint directly and need no training interface. No extra input mount is
allowed. Full-resolution map shape, finite output, inference-state integrity and
checkpoint immutability use the same production checks as evaluation. This does
not prove arbitrary later checkpoint contents are valid; evaluation still checks
its actual frozen checkpoint.

Candidate import/load/predict and adapter validation boundaries emit a structured,
source-bound failure with stage, exception and traceback. After rechecking frozen
inputs, the host records `PENDING_REPAIR` evaluation evidence and returns
`CandidateExecutionError` to the existing bounded recovery loop. The run's training
status/bytes stay unchanged. The comparison remains INCOMPLETE; subsequent
review/planning receives the recorded failure rather than replaying the failed
cell. Existing ten-failure restoration and independent research continuation keep
the original deadline. Peer cancellation cannot hide the originating exception.
Unknown worker exits, scorer errors, isolation failures, changed source/checkpoint
bytes, inference mutation and prohibited optimizer steps remain fatal. Reports are
candidate-writable diagnostics, never security or integrity attestations.

### Separately authorized evaluation-only recovery

This maintenance does **not** prepare a live-ledger repair, run development scoring,
resume the terminated campaign, or promote a model. After separate operator
authorization, use the existing controller evaluation entry point below. Load the
normal laboratory settings first, so `LOCO_RUNTIME` and the ledger refer to the
same runtime. Set `revision` to the committed repair source identity from this
maintenance commit, not a moving working-tree path:

```python
from pathlib import Path
from orchestrator.lab_cli import load_settings
from orchestrator.state_store import StateStore
from orchestrator.loader_recovery import prepare_loader_repair
from orchestrator.development_feedback import evaluate_run

runtime, ledger = load_settings()
store = StateStore(ledger)
repo = Path.cwd()
run_id = '9e4069ab-7b82-5218-adfb-3bef31b59278'
revision = {
    'git_commit': '<40-character maintenance commit containing the repaired loader>',
    'path': 'candidates/dense_quadrant_group_statistics_loader_v2/model.py',
    'source_sha256': '<repaired_source_sha256 from packaging_repair.json>',
}
proof = prepare_loader_repair(runtime, store, run_id, revision, repo=repo)
# The following is a new real-development evaluation and requires authorization.
summary = evaluate_run(runtime, store, run_id, timeout=600,
                       personal_mode_authorized=True,
                       loader_repair_id=proof['repair_id'])
```

Preparation verifies committed source/checkpoint provenance, allows only a
`load()` change, and demonstrates exact score/map equality on two deterministic
RGB fixtures in CPU Bubblewrap. It never trains or reads development data. A
failure preserves its technical evidence for review instead of silently retrying.
Disposable checkpoint copies are removed on successful preparation. Recovery
requires the originating full checkpoint to remain available under existing
rolling retention; retired or changed checkpoints are rejected.

Reevaluation has a new cache/evaluation identity linked to the original training
reference and committed repaired loader. It uses the original normal-only
threshold. Its separate `LOADER_REPAIR_DEVELOPMENT_FEEDBACK` event and tracking
outbox entry never replace the original feedback or fill a cell in the historical
comparison. MLflow places repaired metrics and artifacts under `loader_repairs/<repair_id>/`
and records both source hashes, without replacing historical metric names or
evaluator tags. The independent bounded evaluation does not reset or resume the old
campaign clock. The four-cell study remains INCOMPLETE until a separately
approved scientific protocol satisfies all required cells and conditions.

Regression entry points:

```bash
LOCO_TEST_BWRAP=1 .venv/bin/python -m pytest -o addopts= -q
LOCO_TEST_BWRAP=1 LOCO_TEST_SAVED_CHECKPOINT=1 .venv/bin/python -m pytest -o addopts= -q tests/test_checkpoint_loading_recovery.py
```

The second command also checks the saved October checkpoint read-only using a
technical RGB image, without opening development images, masks or manifests.

Maintenance verification (October 28, 2026): the full command with both
`LOCO_TEST_BWRAP=1` and `LOCO_TEST_SAVED_CHECKPOINT=1` passed **793 tests**, with
no skips. The original campaign remains FAILED, its 12-hour/15-minute/30-minute
settings are unchanged, and all three original checkpoint artifact hashes still
match the recorded packaging-repair provenance. No live-ledger repair was
registered and no campaign, GPU experiment, development scoring or promotion ran.
A read-only check found two pre-existing exploratory-incumbent settings referring
to seeds 461 and 1721, rather than the requested seed 863; maintenance leaves
those settings untouched and does not restore or promote a different model.
