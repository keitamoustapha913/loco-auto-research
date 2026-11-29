"""Agent research decisions grounded in trusted aggregate Failure Atlas evidence."""

from orchestrator.controller_errors import CandidateValidationError


def proposal_context(store, category):
    from orchestrator.failure_atlas_registry import agent_evidence

    dossier = agent_evidence(store, category=category)
    return {
        'reports': [
            {'report_id': report['report_id'], 'category': report['category'],
             'slices': list(report['slices'])}
            for report in dossier['reports']
        ],
        'automatic_comparisons': dossier['automatic_comparisons'],
    }


def review_context(store, run_ids):
    from orchestrator.automatic_atlas import recent_comparisons

    latest = {}
    for receipt in recent_comparisons(store, run_ids=run_ids):
        latest.setdefault(receipt['run_id'], receipt)
    return {'automatic_comparisons': list(latest.values())}


def _choices(context, review):
    comparisons = context['automatic_comparisons']
    reports = {report['report_id'] for report in context.get('reports', ())}
    reports.update(row['report_id'] for row in comparisons if row['status'] == 'COMPLETE')
    if reports:
        actions = ('addressed', 'not_addressed', 'inconclusive', 'redirected') if review else ('target', 'redirect')
        return sorted(reports), actions
    unavailable = sorted({row['automatic_id'] for row in comparisons if row['status'] == 'UNAVAILABLE'})
    return unavailable or [''], ('unavailable',)


def require_decision(object_schema, context, *, review=False):
    ids, actions = _choices(context, review)
    object_schema['properties']['atlas_research'] = {
        'type': 'object',
        'additionalProperties': False,
        'properties': {
            'evidence_id': {'type': 'string', 'enum': ids},
            'disposition': {'type': 'string', 'enum': list(actions)},
            'finding': {'type': 'string'},
            'decision': {'type': 'string'},
        },
        'required': ['evidence_id', 'disposition', 'finding', 'decision'],
    }
    object_schema['required'].append('atlas_research')


def validate_decision(response, context, *, review=False):
    record = response.get('atlas_research')
    if not isinstance(record, dict):
        raise CandidateValidationError('atlas_research must connect trusted Failure Atlas evidence to a decision')
    ids, actions = _choices(context, review)
    if record.get('evidence_id') not in ids or record.get('disposition') not in actions:
        raise CandidateValidationError('atlas_research must cite a supplied report or unavailable receipt and use its allowed disposition')
    for field in ('finding', 'decision'):
        if not isinstance(record.get(field), str) or not record[field].strip():
            raise CandidateValidationError(f'atlas_research.{field} requires a concrete finding or decision')


PROPOSAL_GUIDANCE = (
    'For each proposal complete atlas_research. Cite a supplied evidence_id. For target, name a measured '
    'failure or trade-off (slice, region outcome, normal alarms or spill), state how the proposed test addresses '
    'it, and state how success or failure changes the next action. For redirect, cite the finding and explain '
    'why a different direction is more informative. For unavailable, explain the recorded limitation and which '
    'other evidence guides this test. Use an empty evidence_id only if no report or receipt has been supplied. '
    'Use aggregate evidence and keep all training and calibration good-only. '
    'The Atlas guides research choices without adding model-selection thresholds.'
)

REVIEW_GUIDANCE = (
    'Complete atlas_research using the supplied current-run comparisons. Compare the result with the '
    'proposal\'s Atlas finding when present. State whether the measured failure was addressed, persisted, '
    'remains inconclusive or warrants redirecting research. If unavailable, give the limitation and what '
    'existing evidence can guide the next decision. State which specific next action follows. Cite the '
    'current report or unavailable receipt; use an empty ID only when no current receipt exists. '
    'Use aggregate evidence. Keep model selection under the existing score.'
)
