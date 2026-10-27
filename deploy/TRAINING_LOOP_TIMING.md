# Authoritative model training-loop duration — v4

New autonomous plans use schema `4.0` and `elapsed-training-loop-v1`.
Training uses `training_minutes_per_experiment` and the campaign uses
`research_hours`; agent invocations separately obey the existing
`time_minutes_per_research_agents_calls` maximum. No live authorization is edited.

## Why the eight-hour attempt failed

The historical v3 controller waited for 900 accumulated forward/backward/optimizer
seconds. Repeated image decoding and other preparation were excluded, so its first
job ran about 7h46m and accumulated only 237.8 learning seconds. It was cancelled;
the six-cell comparison remains INCOMPLETE. Its metrics and checkpoints are not
reclassified or overwritten. The prior throughput audit remains historical evidence.

## Explicit boundary, no inferred initialization

```python
from scripts.training_phase import TrainingLoopStart, TrainingStep
TRAINING_PROTOCOL = 'elapsed-training-loop-v1'

def training_steps(config, allowed_train_manifest, output_dir):
    # Initialize the chosen model/optimizer and finite good-only pixel cache here.
    objective, optimizer = initialize(config, allowed_train_manifest)
    yield TrainingLoopStart(objective)
    while True:
        batch = fetch_and_prepare_next_batch()  # Counts, including the first batch.
        progress = yield TrainingStep(objective, optimizer, (batch,), source_exposures=len(batch))
        if progress['target_reached']:
            break
    return save_checkpoint_and_metadata(output_dir, progress)  # Does not count.
```

The functions in this example are candidate-defined placeholders, not a prescribed
architecture, loss or sampling method. The trusted runtime drains initialization
CUDA work before starting its monotonic loop clock. It checks model state around
batch preparation and executes real differentiable forward/loss, backward and
optimizer updates. Their completion synchronization is inside the loop duration.

Batch I/O, synthetic masks, augmentation, transfers, integrity checks and loop
bookkeeping count. Initialization, cache fill, disposable preflight, final saving,
evaluation and critique do not. They all consume the original overall campaign
deadline. Sleep padding is rejected inside the loop. No automatic restart of finite
schedules or silent extension of frozen experiments is allowed.

After each synchronized update, trusted progress contains elapsed loop seconds,
target seconds, target_reached, update count and source presentations. At the first
update boundary reaching the target, the clock is frozen before the generator saves.
The final iteration can cause a small overshoot, which is recorded and checked against
that iteration's duration. Early return, missing boundary, invalid output or campaign
cancellation is not successful full training. Frozen readout/diagnostic jobs train
for zero seconds and cannot accidentally enter this loop.

## Metrics and compatibility

| Measurement | Meaning for v4 |
|---|---|
| `training/loop_elapsed_seconds` | Authoritative elapsed training loop |
| `training/duration_seconds` | Compatibility alias for loop elapsed, v4 only |
| `training/learning_seconds` | Synchronized mathematical-update time, diagnostic |
| `training/loop_overhead_seconds` | Loop elapsed minus mathematical-update time |
| `training/initialization_seconds` | Setup before explicit loop boundary |
| `training/checkpoint_seconds` | Generator finalization after the last update |
| `protocol/optimizer_updates`, `protocol/source_exposures` | Actual instrumented counters |

The existing SQLite/outbox records these measurements. MLflow adds a timing-semantics
tag for new v4 training runs. Streamlit prominently shows loop elapsed and research
elapsed; efficiency diagnostics are expandable. Historical arithmetic-only durations
remain under their original definitions and do not enter loop totals. Confirmation
cannot claim matched training controls against a historical arithmetic-target frozen
baseline; exploratory frozen comparisons remain possible with explicit limitations.

## Admission and throughput

For six new models, allocate 6×900 = 5,400 loop seconds (90 minutes), then add
initialization, saving, diagnostics, inference-only feedback, critique and iteration
overshoot estimates. Do not multiply 900 seconds by the old arithmetic/wall ratio:
preparation is already counted. Existing measured post-warmup throughput informs
efficiency; measured non-loop preflight overhead and past v4 stage costs inform
admission. CPU observations are not presented as CUDA rates.

An unfit complete matrix returns a recoverable planning error and remains INCOMPLETE;
the controller does not omit seeds/arms, shorten training, reset the campaign clock
or introduce a job/GPU deadline. The existing 30-minute agent-call maximum,
ten-retry recovery and cancellation remain.

## October 27 efficiency audit (CPU measurements, no CUDA benchmark)

The target is campaign `9cc6b1ba-46d7-4129-9d53-360ad4ea8a4e`, ending October 26
at 22:22 Paris time, not the older `dd063885` campaign. Its 32 accepted training
loops totalled 8.00004 hours, with 1.54473 hours of synchronized learning and
6.45531 hours of overhead. Existing profiles recorded 15,797.995 preparation
seconds, 1,112.306 integrity seconds, 158.953 validation seconds, 57.395 setup-sync
seconds and 5.666 audit-I/O seconds. The 1,985.760 learning-sync seconds are already
included in learning time. Do not add nested counters or attribute all remaining
overhead to one category: paired-input hashing was previously uninstrumented.
Those loops recorded 3,101,308 updates and 24,810,464 source presentations:
6,461.0 updates/minute and 51,688.2 source presentations/minute in aggregate.
These are historical CUDA baseline rates, not post-optimization measurements.

A CPU profile of the authentic harmonization candidate source
`880515f9c3f5466c8314b6d1610bff3fdca9d7506bfb597092859079f013a358`
used seeded float32 8x3x128x128 arrays, the original prepare_batch and original
clean/four-route trace digests. In 250 profiled iterations, preparation took
0.589 seconds and provenance digests 0.591 seconds (SHA256 update 0.544 seconds;
extra NumPy tobytes copies 0.038 seconds). Its decoded cache is already filled
before the loop; this workload did not read/decode images inside iterations.

Exact byte views remove the extra allocation without caching hashes or skipping
any observations. Four-route hashing, five trials of 250 iterations: median
0.42526 seconds with copies versus 0.39506 seconds with views (1.076x). A second
benchmark including unchanged real synthetic preparation and clean/four-route
candidate provenance, five alternating trials of 400 iterations, measured median
1.88508 seconds versus 1.84418 seconds (1.022x). The candidate helper must be
explicitly adopted by a new implementation; frozen historical code is unchanged.
These modest CPU improvements do not prove substantial end-to-end CUDA speedup.

New profiles separately record paired snapshots (including device-to-host copies),
hashing, receipt writes and total paired-control work. Forward/loss, backward and
optimizer host-dispatch times are diagnostics, not isolated CUDA kernel timings.
Optional training_stage contexts annotate nested data_loading,
synthetic_preparation, augmentation, transfers, provenance and bookkeeping.
They add no synchronization or RNG operations; uninstrumented zero counters do
not establish that a stage is free. All stay inside the original loop clock.

Offline tests compare exact digest formats, stochastic source/mask sequences,
optimizer states and saved model state, and still reject buffer mutations.
Completion now reports descriptive paired-training-seed variability separately
from source-bootstrap intervals and normal-binomial uncertainty. Trusted joins
reject mislabeled seeds, duplicate cells and inconsistent update/exposure counts.
Design declarations alone do not authorize a causal claim. Unequal terminal
counts remain explicit even when the shared input prefix verifies.

Remaining physical benchmark, requiring separate authorization: one production
queue/Bubblewrap session, authentic candidate preparation and update path on the
RTX 4090, matched fixed-update windows before/after byte handling, at most 120
seconds of training-loop execution and 180 seconds session wall time. Use only
normal training data, disposable weights and technical artifacts; no development
evaluation or incumbent changes. Report preparation subcategories, transfer/sync,
hashing, updates/minute and source presentations/minute. Do not extrapolate the
CPU ratios into a claim of additional updates per 900 seconds.

The bounded, immutable decoded-training-pixel cache from `bef74ea` / candidate
revision `22dfd1d` remains available to maximize useful updates. It does not store
features for inference or change stochastic edit generation, masks, seeds or order.
Existing scientific model sources are not silently converted to v4: a new candidate
implementation must explicitly implement the boundary and receive a new source pin.

## Verification limits

### Explicit owned CPU-input delivery (offline verified; CUDA parity pending)

The default `TrainingStep` still accepts prepared device-resident inputs and
hashes their actual bytes. A candidate's CPU shadow is never accepted as proof
of an already existing CUDA tensor. Historical sources/plans are unchanged.

New, explicitly pinned implementations may opt in per step with
`input_transfer='trusted-cpu-input-v1'`. They must yield CPU data tensors **after**
all intended dtype conversions and preprocessing. Trusted code then:

1. Copies every tensor into private immutable `bytes`, preserving dtype, shape
   and canonical strides. Candidate-owned storage is no longer the source.
2. Hashes those owned bytes with the original dtype/shape/container SHA256 format.
3. Creates a private read-only CPU view solely for a blocking same-dtype copy to
   the declared device (`copy=True`, `non_blocking=False`). The view is never
   exposed to candidate code. Even CPU test delivery receives a fresh copy.
4. Delivers exactly those tensors to the original objective/optimizer. Existing
   CUDA setup/completion synchronization and model parameter/buffer checks remain.

This eliminates the **input** CUDA-to-CPU return copy. Model-state integrity
observations still read actual model state. The existing paired receipt format,
initial-state/optimizer observations and source-exposure counters remain intact.
Timing provenance records `input_delivery.cpu_snapshot_steps`,
`trusted_cpu_snapshot_seconds` and `trusted_cpu_transfer_seconds`. Both costs
remain inside the authoritative elapsed loop, outside diagnostic learning time.

This path rejects gradients/autograd inputs, noncanonical strides, nonzero storage
offsets, sparse/quantized tensors, unsupported dtypes, distinct tensors sharing
storage, inputs aliasing registered objective state, shared/cyclic containers,
and legacy timing protocols. Repeated references to the exact same tensor retain
their identity. CPU and CUDA delivery only; GPU preprocessing before yielding,
alias-sensitive computation and unsupported layouts must keep the original path.
Inputs must have value semantics; no dependency on external source-storage
identity is permitted. Casts or other GPU transformations cannot be hidden after
the CPU observation. Transformations inside the objective remain model computation,
as with the original objective-entry receipt boundary.

Immutable snapshot ownership plus the trusted blocking PyTorch copy establishes
the delivery relationship; no candidate-provided checksum or claimed CPU/CUDA
equivalence is trusted. This remains a checked Python protocol within Bubblewrap,
not OS isolation against hostile interpreter/PyTorch modification under a shared
Linux identity. No final-holdout or development data enter this interface.

CPU measurements using the authentic seed-1151 batch (four input/mask tensors,
batch 8, 128x128; seven alternating trials of 400 iterations) found:

| CPU-only operation | Existing CPU-input reference | Owned snapshot path |
|---|---:|---:|
| Total helper/receipt processing | 0.638 s | 0.944 s |
| Immutable snapshot creation | — | 0.157 s |
| Hashing | 0.628 s | 0.638 s |
| Private CPU delivery copy | — | 0.142 s |

The reference already has CPU inputs, so it incurs neither H2D nor D2H traffic.
The CPU delivery copy is not a measurement of CUDA transfer cost. A simpler
buffer-only prototype added 0.057 s, but omitted the actual helper's allocation
lifetime and delivery costs: it must not be used as the implementation speedup.
Extra copying consumes part of the prior 0.290-second D2H opportunity. Net RTX
4090 benefit and whether this complexity is worthwhile remain **unverified**;
retain the existing default and do not automatically convert candidate sources.
Raw CPU and authentic-candidate equivalence evidence is stored separately under
`results/technical/trusted-input-snapshot-cpu-20261027/`.

Before adopting this path for CUDA research, separately authorize one production
GPU-lock/queue/Bubblewrap A–B–B–A session: fresh workers, 16 warm-up + 400 measured
updates each, 120 cumulative loop seconds and 180 total session seconds maximum.
A uses the original device-input path; B supplies the same fully prepared CPU
values for trusted delivery. Both use identical candidate provenance hashing,
source/mask RNG, architecture, Adam, controls and timing instrumentation. Compare
every receipt and final model/optimizer state, loss/gradient summaries and valid
inference. Observe CPU/GPU conditions, count all warm-ups, never reset deadlines,
and reject equivalence/performance claims if required windows fail. No CUDA work
is authorized by the offline implementation or tests.

Scaled CPU tests cover counted batch work and updates, excluded initialization/
finalization/evaluation, early return, padding rejection, missing marker, overall
deadline cancellation, complete paired multi-seed dispatch, timing-labelled tracking
and rendering, and historical compatibility. A full CPU candidate worker runs inside
the existing Bubblewrap boundary. No live research campaign, real-development
evaluation or CUDA operation is authorized by these tests.

Six models can fit a four-hour campaign if measured non-loop research, implementation,
setup, evaluation and critique fit in the other approximately 150 minutes. This is a
conditional admission estimate, not a guarantee. A separately authorized short RTX
4090 verification of the new boundary and clock remains necessary; no 15-minute
training session is needed to validate it.
