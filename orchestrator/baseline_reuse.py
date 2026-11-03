"""Conservative opt-in reuse of retained, byte-authenticated training controls.

An exact match can skip training, never inference validation or trusted scoring.
The existing frozen runner and feedback cache own those operations.
"""
import json
from pathlib import Path


# Only execution bookkeeping is ignored. All other fields, including unknown
# future scientific settings, must match. Source equality is whole-file equality.
OPERATIONAL = {
    'campaign_id', 'campaign_name', 'campaign_configuration_version', 'research_deadline',
    'timeout_seconds', 'execution_mode', 'execution_kind', 'diagnostics', 'paired_diagnostic_metrics',
    'cuda_smoke_required', 'diagnostic_preflight_required',
}


def scientific_configuration(config):
    return {k: v for k, v in config.items() if k not in OPERATIONAL and not k.startswith('plan_')}


def find_equivalent(store, plan, arm, effective, campaign_config, data_pin, repo_root):
    from orchestrator.model_registry import retained, verify_archive
    from orchestrator.experiment_plan import baseline_reference
    from orchestrator.experiment_runner import verify_completed_learning
    from orchestrator.confirmation import control_observations
    if plan.get('confirmation') or plan.get('baseline_reuse') != 'verified_equivalent':
        return None
    expected = dict(effective, category=campaign_config['campaign']['dataset'], device='cuda',
        synthetic_evaluation=plan['evaluation']['synthetic_diagnostics'],
        training_budget_seconds=campaign_config['limits']['training_minutes_per_experiment'] * 60,
        training_completion_policy='elapsed-training-loop-v1')
    expected.pop('metric_evaluator_version', None)  # Evaluation is separately authenticated below the frozen path.
    for model in sorted(retained(store).values(), key=lambda m: m['run_id']):
        row = store.get_run(model['run_id'])
        if not row or row['status'] not in {'COMPLETED', 'REVIEWED', 'PROMOTED', 'REJECTED'}:
            continue
        config = json.loads(row['config_json'])
        if config.get('execution_kind') != 'train' or config.get('frozen_baseline'):
            continue
        recorded = dict(config)
        recorded.pop('metric_evaluator_version', None)
        if scientific_configuration(recorded) != scientific_configuration(expected):
            continue
        try:
            if row['manifest_sha256'] != data_pin['fingerprint'] or row['category'] != expected['category']:
                raise ValueError('training data differs')
            verify_archive(model)
            reference, _, row = baseline_reference(store, row['run_id'], repo_root)
            receipt = verify_completed_learning(row, Path(row['artifact_dir']))
            requirements = (plan.get('confirmation_requirements') or {}).get('paired_controls', [])
            if requirements:
                control_observations(row, requirements)
            metrics = json.loads(row['metrics_json'])
            timing = receipt['training_timing']
            if (metrics.get('protocol/optimizer_updates') != timing['completed_steps'] or
                    metrics.get('protocol/source_exposures') != timing['source_exposures'] or
                    metrics.get('training/timing_verified') != 1 or
                    metrics.get('training/loop_elapsed_seconds') != timing['duration_seconds']):
                raise ValueError('training metric/receipt mismatch')
            inherited = {k: v for k, v in metrics.items() if k.startswith(('training/', 'protocol/'))}
            return reference, row, inherited
        except (ValueError, KeyError, OSError):
            # Missing/retired/ambiguous evidence requires fresh learning. No guess.
            continue
    return None
