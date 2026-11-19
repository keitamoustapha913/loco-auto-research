"""Versioned, advisory local ideation assessments; never performance or promotion scores."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import re

from jsonschema import ValidationError, validate

from orchestrator.controller_errors import CandidateValidationError

SCHEMA = Path(__file__).resolve().parents[1] / 'schemas/research_ideation.schema.json'
DIMENSIONS = ('representation', 'learning_objective', 'context', 'anomaly_scoring', 'localization')

PROPOSAL_GUIDANCE = (
    'Provide idea_assessment using local-ideation-v1. Describe representation, learning_objective, context, '
    'anomaly_scoring and localization as concrete mechanisms, reusing prior descriptors when their meaning is unchanged. '
    'Explain scientific_plausibility (why it might work and a falsifying observation) separately from exploration_value '
    '(which decision or question it adds relative to recorded local history). '
    'Reference the nearest relevant prior hypotheses in nearest_prior_work, with an explicit relationship and distinction; '
    'use [] only when no relevant prior work is available, explaining that limitation in exploration_value. '
    'A repeated mechanism may be a valuable distinct question, replication, ablation or completion. '
    'Do not fabricate architectural diversity or penalize replication. Consider promise, exploration and total cost '
    'separately when assigning existing priority_rank/priority_rationale; no novelty score or architecture quota is imposed. '
    'This is local exploration, not the paper\'s author-community availability. Descriptors and assessments are agent '
    'judgments, not verified equivalence, measured quality or LOCO performance.'
)

ALIGNMENT_GUIDANCE = (
    'Compare original_proposal and its intended mechanism with the immutable plan, actual committed source and '
    'available execution/diagnostic evidence. Return execution_alignment: aligned, justified_change, drifted or '
    'insufficient_evidence; describe intended_mechanism, implemented_mechanism, deviations and impact_on_research_question. '
    'Cite exact supplied plan/run/source references in evidence_references. If source or execution evidence is missing, '
    'report insufficient_evidence rather than infer alignment from successful execution or shared vocabulary. '
    'Explain a justified scientific change; never rewrite a frozen plan. This audit is an advisory agent assessment, '
    'not a trusted source verification or permission to override completion, hypothesis-support or promotion gates.'
)


def _definition(name):
    return json.loads(SCHEMA.read_text())['$defs'][name]


def augment_proposal_schema(schema):
    """Require the new contract only on newly generated autonomous proposals."""
    result = copy.deepcopy(schema)
    proposal = result['$defs']['proposal']
    proposal['properties']['idea_assessment'] = _definition('idea_assessment')
    if 'idea_assessment' not in proposal['required']:
        proposal['required'].append('idea_assessment')
    return result


def augment_review_schema(schema):
    result = copy.deepcopy(schema)
    result['properties']['execution_alignment'] = _definition('execution_alignment')
    if 'execution_alignment' not in result['required']:
        result['required'].append('execution_alignment')
    return result


def _validate_payload(payload, name):
    try:
        validate(payload, _definition(name))
    except ValidationError as exc:
        raise CandidateValidationError(f'{name}: {exc.message}') from exc

    def nonblank(value):
        if isinstance(value, str) and not value.strip():
            raise CandidateValidationError(f'{name}: blank descriptions or references are not evidence')
        if isinstance(value, dict):
            for child in value.values():
                nonblank(child)
        elif isinstance(value, list):
            for child in value:
                nonblank(child)
    nonblank(payload)


def validate_assessment(proposal, known_ids):
    if 'idea_assessment' not in proposal:
        return  # Historical records remain unmodified and readable.
    assessment = proposal['idea_assessment']
    _validate_payload(assessment, 'idea_assessment')
    seen = set()
    for reference in assessment['nearest_prior_work']:
        identity = reference['hypothesis_id']
        if identity not in known_ids or identity == proposal['hypothesis_id'] or identity in seen:
            raise CandidateValidationError(f'nearest prior work must name a unique existing or batch peer hypothesis: {identity}')
        seen.add(identity)


def mechanism_comparisons(proposal, prior):
    """Exact normalized descriptions only; no embedding or semantic equivalence claim."""
    def normalized(value):
        return ' '.join(re.findall(r'\w+', value.casefold()))

    def described(item):
        assessment = item.get('idea_assessment')
        mechanism = assessment.get('mechanism') if isinstance(assessment, dict) else None
        if not isinstance(mechanism, dict) or not all(
                isinstance(mechanism.get(key), str) and normalized(mechanism[key]) for key in DIMENSIONS):
            return None
        return mechanism

    mechanism = described(proposal)
    matches, unavailable = [], []
    for old in prior:
        if old['hypothesis_id'] == proposal['hypothesis_id']:
            continue
        other = described(old)
        if not mechanism or not other:
            unavailable.append(old['hypothesis_id'])
            continue
        shared = [key for key in DIMENSIONS if normalized(mechanism[key]) == normalized(other[key])]
        if shared:
            matches.append({'hypothesis_id': old['hypothesis_id'], 'shared_dimensions': shared,
                            'all_dimensions_match': len(shared) == len(DIMENSIONS)})
    return {'scope': 'recorded_local_history', 'advisory': True,
            'descriptor_matches': matches, 'unavailable_hypothesis_ids': unavailable,
            'limitation': 'Exact normalized descriptor matches are not semantic equivalence; paraphrases can be missed. '
                          'Missing historical descriptions are unknown, not evidence of novelty.'}


def validate_alignment(review):
    if 'execution_alignment' not in review:
        raise CandidateValidationError('execution_alignment is required for a local-ideation-v1 proposal review')
    alignment = review['execution_alignment']
    _validate_payload(alignment, 'execution_alignment')
    if alignment['status'] != 'insufficient_evidence' and not alignment['evidence_references']:
        raise CandidateValidationError('execution_alignment requires evidence references for an alignment or drift judgment')
