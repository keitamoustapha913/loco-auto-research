# Research ideation and execution review

The operator approved the three lessons and a scoped exception for shared proposal/critic infrastructure, schemas and tests. This document records the concrete implementation design.

New autonomous proposals will describe five mechanism dimensions: representation, learning objective, context, anomaly scoring and localization. Separate prose explains scientific plausibility and exploration value relative to this laboratory's recorded history. Explicit nearest-prior references explain whether a proposal repeats a mechanism, asks a distinct question or investigates a different mechanism. Replication and ablation remain valid.

A deterministic comparison reports exact normalized descriptor matches and shared dimensions. It is an advisory index, not semantic equivalence, community availability or a novelty score. Agents must inspect referenced evidence; paraphrased repeats require their scientific judgment. Existing priority ranks remain the selection interface. No architecture quotas or novelty-weighted performance/promotion score is introduced.

The critic receives the original stored proposal alongside the immutable plan and available execution evidence. New proposals require a structured alignment assessment: aligned, justified change, drifted or insufficient evidence, with intended/implemented mechanisms, deviations, evidence references and implications. These are attributed agent assessments, never independently verified measurements. They do not override deterministic completion or confirmation gates.

Compatibility: preserve historical schemas/records and frozen plans. Inject the new versioned contract into newly generated autonomous proposal and relevant review schemas; old proposals/reviews remain readable. Persist descriptions, comparison summaries and audit through existing JSON/event storage and scientific-memory snapshots, without a database migration.

Alternatives considered: prompt-only guidance is cheap but cannot guarantee structured, retained answers. Reproducing the paper's learned scorers requires a relevant corpus and author histories, extra compute/dependencies and domain validation. Use structured explanations and advisory comparisons first.

Validation compares current text deduplication with mechanism comparisons on artificial paraphrases and recorded, redacted proposal fixtures; preserves legitimate follow-ups, missing historical data, existing rankings, budget accounting, completion and promotion protections. Offline tests establish plumbing and limited comparison behavior, not scientific benefit. No training, live research calls, data access, service restart or new dependency is authorized by this change.

## Provenance and preliminary checks

Inspired by *The Alien Space of Science*, arXiv:2603.01092v3, https://arxiv.org/html/2603.01092v3. This is an original lightweight adaptation of three research-process lessons. No paper implementation, model weights or trained scorer were imported. Local descriptor matching is not the paper's learned coherence/author-availability method.

A read-only replay of `tests/fixtures/research_decisions_campaign.json` found six recorded proposals and no structured mechanism descriptions. All five prior entries compared against the first proposal were correctly reported unavailable, with no invented matches. The historical archive therefore cannot by itself quantify a before/after mechanism-diversity benefit. Artificial paraphrase tests demonstrate only that identical normalized mechanism descriptors can expose overlap missed by claim-text similarity; arbitrary semantic paraphrases remain outside the deterministic comparator's capability.

The independent static review found two material gaps. Both received failing regression tests and fixes: retain no-run comparison audits through campaign decision memory, and explicitly request source evidence for every reviewed comparison run rather than rely on recent/retained selection. Source-reference contents remain attributed critic judgments, not machine-verified semantics.
