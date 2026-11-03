"""Between-job scientific decisions. No fitting, scoring or incumbent gate."""
from __future__ import annotations

import json


POLICY_SCHEMA = {
    'type': ['object', 'null'], 'additionalProperties': False,
    'properties': {
        'initial_seed_count': {'type': 'integer', 'minimum': 1},
        **{key: {'type': 'string', 'minLength': 20} for key in (
            'minimum_evidence', 'negative_evidence', 'promising_or_informative',
            'uncertainties_worth_resolving', 'safeguards')},
    },
    'required': ['initial_seed_count', 'minimum_evidence', 'negative_evidence',
                 'promising_or_informative', 'uncertainties_worth_resolving', 'safeguards'],
}
PRIMARY = ('dev_real/logical_au_spro_0_05_compatible', 'dev_real/logical_pixel_ap_pooled')
SAFEGUARDS = ('dev_real/normal_false_positives', 'dev_real/normal_images',
              'dev_real/structural_au_spro_0_05_compatible', 'dev_real/inference_e2e_ms_p95')


def validate_policy(plan):
    from orchestrator.controller_errors import CandidateValidationError
    policy = plan.get('adaptive_continuation')
    if not policy:
        return
    if (plan['schema_version'] != '4.0' or plan.get('confirmation') or
            len(plan['arms']) < 2 or policy['initial_seed_count'] >= len(plan['seeds'])):
        raise CandidateValidationError('Adaptive exploration needs multiple arms and optional seeds; confirmation remains fixed-sample.')
    if not plan['evaluation']['real_development_feedback']:
        raise CandidateValidationError('Adaptive localization decisions require trusted real-development feedback.')
    requested = {m['key'] for m in plan['required_measurements'] if m['source'] == 'real'}
    if not set(PRIMARY + SAFEGUARDS) <= requested:
        raise CandidateValidationError('Adaptive decisions require both logical endpoints, normal counts, structural localization and CPU latency.')
    if not (plan.get('confirmation_requirements') or {}).get('paired_controls'):
        raise CandidateValidationError('Adaptive controlled evidence must declare actual training-control receipts.')


def decisions(campaigns, campaign_id, plan):
    from orchestrator.experiment_plan import digest
    return [json.loads(e['payload_json']) for e in campaigns.events(campaign_id, 100000)
            if e['kind'] == 'EXPERIMENT_CONTINUATION' and
            json.loads(e['payload_json']).get('plan_sha256') == digest(plan)]


def authorized_seeds(campaigns, campaign_id, plan):
    """The registered seed order is binding; a decision permits only one more group."""
    policy = plan.get('adaptive_continuation')
    if not policy:
        return plan['seeds']
    count = policy['initial_seed_count']
    by_count = {len(d['evaluated_seeds']): d for d in decisions(campaigns, campaign_id, plan)}
    while count < len(plan['seeds']):
        decision = by_count.get(count)
        if not decision or not decision['schedule_next_seed']:
            break
        count += 1
    return plan['seeds'][:count]


def review_continuation(store, campaigns, campaign_id, plan, result, seeds):
    """Use the existing budgeted critic, with a durable, recovery-safe decision."""
    from orchestrator import controller
    from orchestrator.experiment_plan import digest
    prior = next((d for d in decisions(campaigns, campaign_id, plan)
                  if d['evaluated_seeds'] == seeds), None)
    if prior:
        return prior
    prompt = (
        'Decide whether to spend on the NEXT preregistered independent seed group. '
        'Apply the immutable adaptive_continuation framework, not final acceptance thresholds alone. '
        'Separate matched intervention effect, individual checkpoint ranking, reproducibility and information gain. '
        'A challenger below the selected incumbent may warrant continuation. One weak seed does not prove a useless method. '
        'CONTINUE requires a specific promising effect or decision-changing uncertainty. '
        'STOP_UNPROMISING requires sufficiently negative valid controlled evidence or an invalidated mechanism, '
        'not merely failure to beat the incumbent. INCONCLUSIVE must explicitly choose whether further evidence is worth its total cost; '
        'it does not automatically schedule training. Explain control integrity, both logical endpoints, normal counts, '
        'structural safeguards, CPU cost, intended mechanism, prior results and seed variability. '
        'No acceptance, causal confirmation or promotion is authorized by continuation. '
        'Never revise criteria, reorder seeds, hide unfavorable observations or sample until success. '
        'Every admitted model still requires the full elapsed training loop. '
        + json.dumps({'plan': plan, 'evaluated_seeds': seeds, 'measured_evidence': result}))

    def request(feedback, attempt):
        return controller._budgeted_invoke_once(
            store, 'critic', controller.REPO, controller.REPO / 'schemas/continuation_review.schema.json',
            prompt + feedback, campaign=(campaigns, campaign_id), timeout=180, personal_mode=True,
            evidence_run_ids=[c['run_id'] for c in result['cells'] if c.get('run_id')])

    def check(response):
        review = response['response']
        from jsonschema import validate
        # Fixtures and recovery use the same validation as the provider boundary.
        from orchestrator.experiment_plan import REPO
        validate(review, json.loads((REPO / 'schemas/continuation_review.schema.json').read_text()))
        if review['plan_id'] != plan['plan_id']:
            raise controller.CandidateValidationError('continuation plan identity mismatch')
        outcome, more = review['outcome'], review['schedule_next_seed']
        if ((outcome=='STOP_UNPROMISING' and review['criterion_applied']!='negative_evidence') or
            (outcome=='CONTINUE' and review['criterion_applied']=='negative_evidence') or
            (outcome=='INCONCLUSIVE' and review['criterion_applied']!='uncertainties_worth_resolving')):
            raise controller.CandidateValidationError('decision must cite its applicable predeclared criterion')
        if (outcome == 'CONTINUE' and not more) or (outcome == 'STOP_UNPROMISING' and more):
            raise controller.CandidateValidationError('continuation outcome contradicts scheduling choice')
        if (outcome == 'STOP_UNPROMISING' and
                result['comparison_controls']['paired_control_verification']['status'] != 'VERIFIED'):
            raise controller.CandidateValidationError('unverified controls permit only inconclusive closure or justified investigation')
        return review

    _, review, _ = controller._with_agent_correction(store, (campaigns, campaign_id), 'critic', request, check)
    value = dict(review, plan_sha256=digest(plan), evaluated_seeds=seeds,
                 evidence_sha256=digest(result), selection_process='adaptive; not an unbiased fixed-sample study')
    campaigns.event(campaign_id, 'EXPERIMENT_CONTINUATION', **value)
    return value


def finish_result(campaigns, campaign_id, plan, result):
    """Canceled cells stay visible; stopping never masquerades as confirmation."""
    if not plan.get('adaptive_continuation'):
        return result
    history = decisions(campaigns, campaign_id, plan)
    result['adaptive_continuation'] = {'policy': plan['adaptive_continuation'], 'decisions': history,
        'maximum_seeds': plan['seeds'],
        'interpretation': 'Adaptively sampled exploratory evidence; stopping and selection invalidate fixed-sample interpretations.'}
    result['scientific_eligibility'].update(promotion_eligible=False,
        evidence_level='INCOMPLETE' if result['status']=='INCOMPLETE' else 'EXPLORATORY')
    result['scientific_eligibility']['reasons'].append('Adaptive exploration requires a separate independent confirmation design.')
    stopped = next((d for d in history if not d['schedule_next_seed']), None)
    if stopped and result['status'] != 'INCOMPLETE':
        result['status'] = 'ADAPTIVELY_STOPPED'
        result['adaptive_continuation']['outcome'] = stopped['outcome']
        result['adaptive_continuation']['reason'] = stopped['reason']
        for arm in plan['arms']:
            for seed in plan['seeds'][len(stopped['evaluated_seeds']):]:
                result['cells'].append({'arm': arm['arm_id'], 'seed': seed, 'status': 'CANCELLED_UNSTARTED',
                                        'reason': stopped['reason']})
        result['expected_jobs'] = len(plan['arms']) * len(plan['seeds'])
    return result
