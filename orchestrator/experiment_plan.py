"""Immutable scientific plans in the existing ledger; no agent-authored commands.

COMPLETE means the requested work was measured, never that a hypothesis is true.
Historical runs and their metrics are never reclassified or rewritten here.
"""
from __future__ import annotations

import hashlib
import copy
import json
import math
import re
import subprocess
import time
import uuid
from pathlib import Path

from jsonschema import validate
from orchestrator.controller_errors import CandidateValidationError, CandidateExecutionError

REPO = Path(__file__).resolve().parents[1]
VERSION = 'experiment-plan-v1.0'
RESERVED = {'device', 'seed', 'category', 'timeout_seconds', 'model_sha256', 'campaign_id',
            'campaign_name', 'execution_mode', 'metric_evaluator_version', 'synthetic_evaluation',
            'cuda_smoke_required', 'inference', 'diagnostics', 'frozen_baseline', 'execution_kind', 'diagnostic_provider',
            'trusted_source_sha256','data_pin','baseline_effective_configuration','training_budget_seconds','campaign_configuration_version','research_deadline',
            'max_job_seconds','max_gpu_seconds','max_wall_seconds','max_jobs','training_completion_policy',
            'training_target_seconds','diagnostic_preflight_required','paired_diagnostic_metrics','paired_control_requirements',
            'verified_baseline_reuse','reused_training_metrics'}
REQUIRED_TRAINING_POSITIVE = ('steps', 'batch_size', 'size', 'expected_source_exposures')
MATCHED_TRAINING_CONTROLS = REQUIRED_TRAINING_POSITIVE + ('expected_optimizer_updates',)


def canonicalize_diagnostic_measurements(plan):
    """Only normalize declared diagnostic aliases; preserve science and input bytes."""
    from benchmark.train_adapter import (DIAGNOSTIC_PREFIX,diagnostic_measurement_catalog,
                                          canonical_diagnostic_measurement)
    plan=copy.deepcopy(plan)
    catalog=diagnostic_measurement_catalog(plan['diagnostics'])
    seen=set()
    for request in plan['required_measurements']:
        source,key=request['source'],request['key']
        if source=='diagnostic':
            key=canonical_diagnostic_measurement(catalog,key)
            request['key']=key
            storage=catalog[key]
        elif source=='run' and key.startswith(DIAGNOSTIC_PREFIX):
            # Existing explicit ledger references are valid only when declared.
            canonical=canonical_diagnostic_measurement(catalog,key)
            storage=catalog[canonical]
            if storage!=key:raise CandidateValidationError('ambiguous run diagnostic storage alias: '+key)
        else:
            if source!='run' and key.startswith(DIAGNOSTIC_PREFIX):
                raise CandidateValidationError('diagnostic storage key conflicts with measurement source: '+source)
            storage=key
        identity=('real' if source=='real' else 'run',storage)
        if identity in seen:raise CandidateValidationError('duplicate/conflicting measurement after diagnostic canonicalization: '+storage)
        seen.add(identity)
    for comparison in plan['paired_comparisons']:
        canonical=f"{comparison['diagnostic_id']}/{comparison['metric']}"
        if canonical not in catalog:raise CandidateValidationError('paired comparison requests an undeclared diagnostic metric: '+canonical)
    return plan


def decode_agent_plan(plan):
    """Closed output-schema settings become ordinary canonical JSON dictionaries.

    Key/value_json arrays permit arbitrary scientific parameters without open
    object schemas in the CLI's constrained structured response.
    """
    plan = copy.deepcopy(plan)
    def settings(value):
        if isinstance(value,dict): return value
        if not isinstance(value,list): raise CandidateValidationError('settings must be JSON dictionaries or key/value_json arrays')
        result = {}
        for pair in value:
            if pair['name'] in result: raise CandidateValidationError('duplicate scientific setting')
            try:result[pair['name']] = json.loads(pair['value_json'])
            except (json.JSONDecodeError,TypeError) as exc:raise CandidateValidationError('invalid generated value_json: '+str(exc)) from exc
        return result
    plan['training'] = settings(plan['training'])
    for arm in plan['arms']:
        if arm.get('fixed_checkpoint_seed') is None:arm.pop('fixed_checkpoint_seed',None)
        for key in ('training_overrides','inference'): arm[key] = settings(arm[key])
        if isinstance(arm['baseline_by_seed'],list):
            values = arm['baseline_by_seed']
            arm['baseline_by_seed'] = {str(b['seed']):b['baseline_id'] for b in values}
            if len(arm['baseline_by_seed'])!=len(values):raise CandidateValidationError('duplicate frozen baseline seed')
    for diagnostic in plan['diagnostics']: diagnostic['config'] = settings(diagnostic['config'])
    return canonicalize_diagnostic_measurements(plan)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def training_settings(plan, arm):
    return dict(plan['training'], **arm['training_overrides'])


def training_seed(arm, pair_seed):
    return pair_seed if arm.get('fixed_checkpoint_seed') is None else arm['fixed_checkpoint_seed']


def campaign_timed(plan):
    return plan.get('schema_version') in {'2.0','3.0','4.0'}


def plan_schema(plan):
    schema = json.loads((REPO / 'schemas/experiment_plan.schema.json').read_text())
    if campaign_timed(plan):
        schema['properties']['schema_version']['const'] = plan['schema_version']
        schema['properties'].pop('resource_budget')
        schema['required'].remove('resource_budget')
    if plan.get('schema_version') in {'3.0','4.0'}:
        schema['properties']['confirmation']={'type':'boolean'}
        schema['required'].append('confirmation')
    if plan.get('schema_version')=='4.0':
        from orchestrator.planning_contract import CONFIRMATION_REQUIREMENTS
        from orchestrator.adaptive_experiments import POLICY_SCHEMA
        schema['properties']['confirmation_requirements']=copy.deepcopy(CONFIRMATION_REQUIREMENTS)
        schema['properties']['adaptive_continuation']=copy.deepcopy(POLICY_SCHEMA)
        schema['properties']['baseline_reuse']={'enum':['fresh_required','verified_equivalent']}
    return schema


def learning_controls(plan):
    return ('batch_size','size') if plan.get('schema_version') in {'3.0','4.0'} else MATCHED_TRAINING_CONTROLS


def contract_version(plan):
    return 'experiment-plan-v'+plan['schema_version']


def validate_plan(plan, hypothesis_id=None):
    validate(plan, plan_schema(plan))
    from orchestrator.adaptive_experiments import validate_policy
    validate_policy(plan)
    try:digest(plan)  # Reject NaN/infinity inside generated settings.
    except ValueError as exc:raise CandidateValidationError(str(exc)) from exc
    plan=canonicalize_diagnostic_measurements(plan)
    criteria=plan.get('confirmation_requirements')
    if criteria:
        import re
        keys=criteria['paired_controls']
        if len(keys)>8 or not any(k.startswith('input:') for k in keys) or any(
            k not in {'initial_state','optimizer'} and not re.fullmatch(r'input:[0-9]{1,2}',k) for k in keys):
            raise CandidateValidationError('confirmation paired_controls must identify relevant prepared input indices; at most eight controls')
        if criteria['max_additional_false_positives']>criteria['normal_images']:
            raise CandidateValidationError('additional false-positive count cannot exceed declared normal-image sample')
    from orchestrator.planning_contract import local_issues, PlanningValidationError
    issues=local_issues(plan)
    if issues:raise PlanningValidationError(issues)
    if hypothesis_id is not None and plan['hypothesis_id'] != hypothesis_id:
        raise CandidateValidationError('plan hypothesis identity differs from its proposal')
    ids = [a['arm_id'] for a in plan['arms']]
    if len(set(ids)) != len(ids):
        raise CandidateValidationError('duplicate experiment arm')
    if plan['baseline_arm_id'] not in ids:
        raise CandidateValidationError('comparison needs an explicit existing baseline arm identity')
    if plan['kind'] == 'controlled_comparison' and len(ids) < 2:
        raise CandidateValidationError('controlled comparison needs at least two arms')
    if plan['kind'] == 'controlled_comparison' and not plan['controlled_variables']:
        raise CandidateValidationError('controlled comparison must declare controlled variables')
    if not campaign_timed(plan) and len(plan['arms']) * len(plan['seeds']) > plan['resource_budget']['max_jobs']:
        raise CandidateValidationError('arm/seed matrix exceeds plan job allowance')
    baselines = {b['baseline_id']: b for b in plan['baselines']}
    if len(baselines) != len(plan['baselines']):
        raise CandidateValidationError('duplicate frozen baseline identity')
    seen = set()
    controlled = {}
    for arm in plan['arms']:
        settings = training_settings(plan, arm)
        if set(settings) & RESERVED or any(k.startswith('plan_') for k in settings):
            raise CandidateValidationError('training settings cannot override controller or security fields')
        if arm['execution'] == 'train':
            if arm.get('fixed_checkpoint_seed') is not None:raise CandidateValidationError('training arm cannot pretend to be a fixed checkpoint')
            if arm['source_arm_id'] or arm['baseline_by_seed']:
                raise CandidateValidationError('training arm cannot silently load a baseline')
            if plan.get('schema_version') in {'3.0','4.0'} and set(settings)&{'steps','epochs','expected_optimizer_updates','expected_source_exposures'}:
                raise CandidateValidationError('required-duration training cannot declare a fixed stopping schedule; declare phase/initial-block settings and use trusted progress')
            for name in (('batch_size','size') if plan.get('schema_version') in {'3.0','4.0'} else REQUIRED_TRAINING_POSITIVE):
                if isinstance(settings.get(name), bool) or not isinstance(settings.get(name), int) or settings[name] < 1:
                    raise CandidateValidationError(f'explicit positive training {name} required')
            updates = settings.get('expected_optimizer_updates',0)
            if isinstance(updates,bool) or not isinstance(updates,int) or updates < 0:
                raise CandidateValidationError('explicit nonnegative expected_optimizer_updates required')
            for key in plan['controlled_variables']:
                if key not in settings:
                    raise CandidateValidationError(f'controlled variable {key} is missing')
                if key in controlled and controlled[key] != settings[key]:
                    raise CandidateValidationError(f'controlled variable {key} differs between arms')
                controlled[key] = settings[key]
        else:
            if arm.get('fixed_checkpoint_seed') is not None and not arm['baseline_by_seed']:
                raise CandidateValidationError('fixed incumbent requires exact historical baseline references')
            if arm['training_overrides']:
                raise CandidateValidationError('frozen arm cannot change training settings')
            if bool(arm['source_arm_id']) == bool(arm['baseline_by_seed']):
                raise CandidateValidationError('frozen arm needs exactly one exact source')
            if arm['source_arm_id'] and arm['source_arm_id'] not in seen:
                raise CandidateValidationError('frozen source arm must precede its dependent arm')
            if arm['baseline_by_seed']:
                if set(arm['baseline_by_seed']) != {str(s) for s in plan['seeds']}:
                    raise CandidateValidationError('each requested seed needs its own pinned baseline')
                for seed, bid in arm['baseline_by_seed'].items():
                    if bid not in baselines or baselines[bid]['seed'] != training_seed(arm,int(seed)):
                        raise CandidateValidationError('frozen baseline seed mismatch')
        seen.add(arm['arm_id'])
    diagnostic_ids = [d['diagnostic_id'] for d in plan['diagnostics']]
    if len(diagnostic_ids) != len(set(diagnostic_ids)):
        raise CandidateValidationError('duplicate diagnostic identity')
    comparisons = plan['paired_comparisons']
    if len({c['comparison_id'] for c in comparisons}) != len(comparisons):
        raise CandidateValidationError('duplicate paired comparison identity')
    for comparison in comparisons:
        if (comparison['left_arm'] not in ids or comparison['right_arm'] not in ids or
            comparison['left_arm'] == comparison['right_arm'] or comparison['diagnostic_id'] not in diagnostic_ids):
            raise CandidateValidationError('paired comparison references an absent arm or diagnostic')
    for measurement in plan['required_measurements']:
        if measurement['source'] == 'real' and not plan['evaluation']['real_development_feedback']:
            raise CandidateValidationError('required real measurement has evaluation disabled')
        if measurement['source'] == 'run' and measurement['key'].startswith('dev_synthetic/') and not plan['evaluation']['synthetic_diagnostics']:
            raise CandidateValidationError('required synthetic measurement has evaluation disabled')
        if measurement['source'] == 'diagnostic':
            parts = measurement['key'].split('/', 1)
            if len(parts) != 2 or parts[0] not in diagnostic_ids:
                raise CandidateValidationError('required diagnostic has no executable declaration')
    return plan


def cells(plan):
    if plan.get('adaptive_continuation'):
        return [(arm, seed) for seed in plan['seeds'] for arm in plan['arms']]
    return [(arm, seed) for arm in plan['arms'] for seed in plan['seeds']]


def cell_run_id(campaign_id, plan, arm_id, seed):
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f'loco:{campaign_id}:{digest(plan)}:{arm_id}:{seed}'))


def register_plan(store, campaigns, campaign_id, plan):
    # Publish dependencies under the same lock as artifact retirement. Validation
    # and registration are atomic with respect to deleting a frozen baseline.
    import fcntl
    lock=store.path.parent/'storage_cleanup.lock'
    if lock.is_symlink():raise ValueError('unsafe retention lock')
    with lock.open('a+') as handle:
        fcntl.flock(handle,fcntl.LOCK_SH)
        return _register_plan(store,campaigns,campaign_id,plan)


def _register_plan(store, campaigns, campaign_id, plan):
    plan=canonicalize_diagnostic_measurements(plan)
    def existing(con):
        rows = con.execute("SELECT payload_json FROM campaign_events WHERE campaign_id=? AND kind='EXPERIMENT_PLAN_REGISTERED'",
                           (campaign_id,)).fetchall()
        for row in rows:
            prior = json.loads(row['payload_json'])
            if prior['plan']['plan_id'] == plan['plan_id']:
                if prior['plan_sha256'] != digest(plan):
                    raise ValueError('registered scientific protocol is immutable')
                return prior
    # Historical publications remain readable under their original policy.
    # execute_plan revalidates before any new work, after checking publication.
    with store.connect() as con:
        prior=existing(con)
    if prior:return prior
    from orchestrator.planning_contract import admit_plan
    from orchestrator import controller
    admit_plan(plan,store,controller.REPO)
    with store.connect() as con:
        con.execute('BEGIN IMMEDIATE')
        prior=existing(con)
        if prior:return prior
        from orchestrator.model_registry import plan_context
        record = {'plan': plan, 'plan_sha256': digest(plan), 'registered_at': time.time(), 'version': contract_version(plan),
                  'promotion_context': plan_context(store)}
        con.execute('INSERT INTO campaign_events(campaign_id,time,kind,payload_json) VALUES(?,?,?,?)',
                    (campaign_id, record['registered_at'], 'EXPERIMENT_PLAN_REGISTERED', json.dumps(record, sort_keys=True)))
    return record


def baseline_reference(store, run_id, repo_root=REPO):
    """Resolve a completed run by immutable commit and bytes, never by its name."""
    if not re.fullmatch(r'[A-Za-z0-9_-]+',run_id):
        raise PermissionError('invalid frozen baseline run identifier')
    from orchestrator.rolling_retention import availability
    if availability(store,run_id)['status']!='FULL':
        raise ValueError('baseline checkpoint intentionally retired; historical metrics and source remain, frozen replication unavailable')
    row = store.get_run(run_id)
    if not row or row['status'] not in {'COMPLETED', 'REVIEWED', 'PROMOTED', 'REJECTED','FAILED','OOM'}:
        raise ValueError('baseline must identify an existing completed frozen run')
    cfg = json.loads(row['config_json'])
    checkpoint = Path(row['artifact_dir']) / 'checkpoint/model.pt'
    metadata = checkpoint.parent/'checkpoint_manifest.json'
    runtime = store.path.parent.parent if store.path.parent.name=='controller' else store.path.parent
    expected = runtime/'jobs'/run_id
    if (Path(row['artifact_dir']).is_symlink() or Path(row['artifact_dir']).resolve()!=expected.resolve() or
        checkpoint.is_symlink() or metadata.is_symlink() or
        not checkpoint.resolve().is_relative_to(expected.resolve()) or not metadata.resolve().is_relative_to(expected.resolve())):
        raise PermissionError('frozen baseline artifacts escape the originating job')
    if row['status'] in {'FAILED','OOM'}:
        from orchestrator.experiment_runner import verify_completed_learning
        provenance=verify_completed_learning(row,expected)
        host=expected/'host_verified_training.json'
        if host.is_symlink() or not host.is_file() or json.loads(host.read_text())!=provenance:
            raise ValueError('failed run has no trusted completed-learning certification')
        with store.connect() as con:
            certified=con.execute("SELECT payload_json FROM events WHERE run_id=? AND kind='TRAINING_CHECKPOINT_VERIFIED' ORDER BY id DESC LIMIT 1",(run_id,)).fetchone()
        if not certified or json.loads(certified[0]).get('receipt_sha256')!=digest(provenance):
            raise ValueError('failed checkpoint lacks durable trusted certification')
    else:
        provenance = json.loads((Path(row['artifact_dir']) / 'run_manifest.json').read_text())
    source = subprocess.run(['git', '-C', str(repo_root), 'show',
                             f"{row['git_sha']}:candidates/{row['candidate_id']}/model.py"],
                            check=True, capture_output=True).stdout
    source_hash = hashlib.sha256(source).hexdigest()
    cp_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if source_hash != cfg['model_sha256'] or cp_hash != provenance['checkpoint_sha256']:
        raise ValueError('frozen baseline bytes differ from their recorded provenance')
    return {'baseline_id': run_id, 'run_id': run_id, 'seed': cfg['seed'],
            'source_sha256': source_hash, 'checkpoint_sha256': cp_hash,
            'checkpoint_manifest_sha256':hashlib.sha256(metadata.read_bytes()).hexdigest(),
            'configuration_sha256': digest(cfg)}, source, row


def verify_baseline(store, expected, repo_root=REPO):
    actual, source, row = baseline_reference(store, expected['run_id'], repo_root)
    if any(actual[k] != expected[k] for k in actual if k != 'baseline_id'):
        raise ValueError('pinned baseline source/checkpoint/configuration/seed changed')
    return source, row


def training_trajectory_observations(store, row):
    """Read numeric learning evidence, never weights or candidate code.

    A retained hash or trusted training receipt binds the manifest to this run.
    Candidate-authored curves remain observations, not trusted convergence claims.
    Frozen diagnostics refer to the originating learning run, not zero new updates.
    """
    from orchestrator.rolling_retention import availability, read_text, _safe
    runtime=store.path.parent.parent if store.path.parent.name=='controller' else store.path.parent
    original=row['run_id'];seen=set()
    while True:
        if row['run_id'] in seen or len(seen)>=16:
            return {'status':'RECORDED_NOT_EXPORTED','reason':'Invalid frozen learning provenance chain'}
        seen.add(row['run_id']);cfg=json.loads(row['config_json'])
        reference=cfg.get('frozen_baseline')
        if not reference:break
        parent=store.get_run(reference['run_id'])
        if not parent:
            return {'status':'MISSING','reason':'Originating learning record unavailable'}
        parent_cfg=json.loads(parent['config_json'])
        if (reference.get('configuration_sha256')!=digest(parent_cfg) or
            reference.get('source_sha256')!=parent_cfg.get('model_sha256')):
            return {'status':'RECORDED_NOT_EXPORTED','reason':'Frozen learning provenance does not match originating run'}
        row=parent
    def sha(v):return v if isinstance(v,str) and re.fullmatch('[0-9a-f]{64}',v) else None
    provenance={'observation_run_id':original,'learning_run_id':row['run_id'],
                'source_sha256':sha(cfg.get('model_sha256')), 'training_source_sha256':sha(row.get('manifest_sha256')),
                'configuration_sha256':digest(cfg)}
    result={'status':'MISSING','provenance':provenance,
            'interpretation':'Candidate-recorded normal-only learning observations; hashes bind attribution, not scientific validity. No convergence or real-localization improvement inferred.'}
    if not row.get('artifact_dir'):
        return dict(result,reason='No recorded model artifacts; whether trajectories were measured is unknown')
    folder=runtime/'jobs'/row['run_id']
    if Path(row['artifact_dir'])!=folder:
        raise PermissionError('training evidence escapes originating job')
    def read(path,root,limit):
        _safe(path,root)
        _safe(Path(str(path)+'.gz'),root)
        raw=read_text(path,max_bytes=limit)
        return raw
    bindings=[]
    with store.connect() as con:
        records=con.execute("SELECT payload_json FROM events WHERE run_id=? AND kind='MODEL_RETAINED' ORDER BY id DESC",(row['run_id'],)).fetchall()
    for record in records:
        model=json.loads(record[0]);ref=model.get('reference',{})
        if (ref.get('run_id')==row['run_id'] and ref.get('source_sha256')==cfg.get('model_sha256') and
            ref.get('configuration_sha256')==digest(cfg)):
            archive=store.path.parent/'retained_models'/model['retention_id']
            bindings.append((archive/'checkpoint_manifest.json',store.path.parent,
                             ref.get('checkpoint_manifest_sha256'),ref.get('checkpoint_sha256')))
    receipt_raw=read(folder/'training_receipt.json',runtime,65536)
    if receipt_raw:
        try:
            receipt=json.loads(receipt_raw)
            run_raw=read(folder/'run_manifest.json',runtime,65536)
            run=json.loads(run_raw) if run_raw else {}
            if (isinstance(receipt,dict) and isinstance(run,dict) and
                receipt.get('model_module_sha256')==cfg.get('model_sha256') and
                receipt.get('good_manifest_sha256')==row.get('manifest_sha256') and
                all(receipt.get(k) is not None and receipt[k]==run.get(k) for k in
                    ('checkpoint_sha256','config_sha256','model_module_sha256','good_manifest_sha256'))):
                bindings.insert(0,(folder/'checkpoint/checkpoint_manifest.json',runtime,
                    receipt.get('checkpoint_manifest_sha256'),receipt.get('checkpoint_sha256')))
        except (ValueError,TypeError):pass
    # A saved manifest without a trusted binding must not be misreported as absent.
    unbound=folder/'checkpoint/checkpoint_manifest.json'
    _safe(unbound,runtime);_safe(Path(str(unbound)+'.gz'),runtime)
    recorded=unbound.is_file() or Path(str(unbound)+'.gz').is_file()
    for path,root,expected,checkpoint in bindings:
        _safe(path,root);_safe(Path(str(path)+'.gz'),root)
        if not path.is_file() and not Path(str(path)+'.gz').is_file():continue
        recorded=True
        raw=read(path,root,4*2**20)
        if raw is None:
            result.update(status='RECORDED_NOT_EXPORTED',reason='Manifest exceeds bounded read size')
            continue
        if not sha(expected) or not sha(checkpoint) or hashlib.sha256(raw.encode()).hexdigest()!=expected:
            result.update(status='RECORDED_NOT_EXPORTED',reason='Manifest provenance hash mismatch')
            continue
        try:metadata=json.loads(raw)
        except ValueError:
            result.update(status='RECORDED_NOT_EXPORTED',reason='Manifest is not valid JSON');continue
        if not isinstance(metadata,dict):continue
        if (metadata.get('code_sha256',cfg.get('model_sha256'))!=cfg.get('model_sha256') or
            metadata.get('model_sha256',checkpoint)!=checkpoint):
            result.update(status='RECORDED_NOT_EXPORTED',reason='Manifest source/checkpoint attribution mismatch');continue
        audit=metadata.get('training_audit',{})
        measured=json.loads(row['metrics_json'])
        if not isinstance(audit,dict) or any(k in audit and 'protocol/'+k in measured and audit[k]!=measured['protocol/'+k]
                                             for k in ('seed','optimizer_updates','source_exposures')):
            result.update(status='RECORDED_NOT_EXPORTED',reason='Manifest training counts differ from recorded run');continue
        provenance.update(checkpoint_manifest_sha256=expected,checkpoint_sha256=checkpoint)
        for key in ('initial_state_sha256','entire_stream_sha256'):
            if sha(metadata.get(key)):provenance[key]=metadata[key]
        def number(v):return not isinstance(v,bool) and isinstance(v,(int,float)) and math.isfinite(v)
        def label(v):return isinstance(v,str) and re.fullmatch(r'[A-Za-z][A-Za-z0-9_]{0,63}',v)
        summaries={}
        for key,value in metadata.items():
            if not label(key):continue
            if key in {'training_audit','optimizer_configuration'} and isinstance(value,dict):
                summaries[key]={k:v for k,v in list(value.items())[:32] if label(k) and number(v)}
            elif key.endswith('_trace') and isinstance(value,dict):
                if sum(k.endswith('_trace') for k in summaries)>=4:continue
                names=value.get('names',[])
                if not isinstance(names,list):continue
                columns=[(i,n) for i,n in enumerate(names[:32]) if label(n)]
                deciles=[]
                records=value.get('deciles',[])
                if not isinstance(records,list):continue
                for record in records[:64]:
                    if not isinstance(record,dict):continue
                    means=record.get('means')
                    if not isinstance(means,list):continue
                    vals={n:means[i] for i,n in columns if i<len(means) and number(means[i])}
                    if vals:deciles.append(dict({k:record[k] for k in ('decile','updates') if number(record.get(k))},means=vals))
                summary={'deciles':deciles,'recorded_deciles':len(records),'truncated':len(records)>64 or len(names)>32}
                for k in ('loop_elapsed_seconds',):
                    if number(value.get(k)):summary[k]=value[k]
                last=value.get('last_update')
                if isinstance(last,list):summary['last_update']={n:last[i] for i,n in columns if i<len(last) and number(last[i])}
                rates=value.get('applied_rates')
                if isinstance(rates,list):
                    summary['applied_rates']=[{k:v for k,v in list(r.items())[:16] if label(k) and number(v)} for r in rates[:64] if isinstance(r,dict)]
                    summary['recorded_rate_samples']=len(rates)
                    summary['truncated']=summary['truncated'] or len(rates)>64
                if deciles:summaries[key]=summary
            elif label(key) and any(t in key.lower() for t in ('loss','gradient','grad_norm','update_norm','learning_rate')) and isinstance(value,list):
                if sum('samples' in v for v in summaries.values())>=8:continue
                samples=[v for v in value[:256] if number(v)]
                if samples:summaries[key]={'recorded_count':len(value),'samples':samples,'truncated':len(value)>256}
        exported=any('trace' in k or 'samples' in v for k,v in summaries.items())
        recorded=any((k.endswith('_trace') or any(t in k.lower() for t in ('loss','gradient','grad_norm','update_norm','learning_rate')))
                     and isinstance(v,(list,dict)) and v for k,v in metadata.items())
        result.update(status='AVAILABLE' if exported else ('RECORDED_NOT_EXPORTED' if recorded else 'NOT_RECORDED_IN_MANIFEST'),
                      summaries=summaries,
                      export_limits={'manifest_bytes':4*2**20,'trace_fields':4,'deciles_per_trace':64,
                                     'components_per_trace':32,'rate_samples_per_trace':64,'numeric_curves':8,'samples_per_curve':256})
        result.pop('reason',None)
        if not exported:
            result['reason']=('Recorded curves have no supported bounded numeric representation' if recorded else
                              'No trajectory recorded in the verified manifest; other historical measurements are unknown')
        return result
    if result['status']=='RECORDED_NOT_EXPORTED':return result
    if recorded:return dict(result,status='RECORDED_NOT_EXPORTED',reason='Saved manifest has no verified receipt or retained hash binding')
    if availability(store,row['run_id'])['status']!='FULL':
        return dict(result,status='ARCHIVED',reason='Manifest unavailable in metrics-only archive; no trajectory reconstructed')
    return dict(result,reason='Manifest missing; whether trajectories were measured is unknown')


def investigation_observations(store, row, feedback):
    """Safe research resources, not permissions to execute checkpoints as agents.

    Normal/synthetic case metrics are inspectable. Real-development cases are
    reduced to category aggregates: never mount images, masks or case identities.
    Missing learning curves/gradient measurements remain explicitly unavailable.
    """
    import math
    def number(v):return isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v)
    metrics=json.loads(row['metrics_json'])
    result={'training_and_efficiency':{k:v for k,v in metrics.items() if number(v) and
            k.startswith(('training/','train/','loss/','optimization/','protocol/','inference/','robustness/','diagnostic/'))},
            'artifacts':{},'unavailable':[], 'training_trajectory':training_trajectory_observations(store,row),
            'checkpoint_analysis':'Use pinned source/configuration/hash references. Model execution, representation probes and gradient diagnostics require a guarded declared plan on permitted normal data, never agent-side checkpoint execution.'}
    runtime=store.path.parent.parent if store.path.parent.name=='controller' else store.path.parent
    folder=Path(row['artifact_dir']) if row.get('artifact_dir') else None
    if folder is None:return dict(result,unavailable=['No recorded model artifacts'])
    if folder.is_symlink() or folder.resolve()!=(runtime/'jobs'/row['run_id']).resolve():
        raise PermissionError('research observation artifacts escape originating job')
    def read(path,cap):
        if path.is_symlink() or not path.resolve().is_relative_to(folder.resolve()):
            raise PermissionError('unsafe research observation artifact')
        if not path.is_file() and not Path(str(path)+'.gz').is_file():return None
        from orchestrator.rolling_retention import read_text
        text=read_text(path,max_bytes=cap)
        if text is None:
            result['unavailable'].append(path.name+' exceeds bounded aggregate-read size; request a declared diagnostic')
            return None
        try:return json.loads(text)
        except json.JSONDecodeError:
            result['unavailable'].append(path.name+' is invalid JSON; no observations inferred')
            return None
    for name in ('training_timing.json','training_audit.json'):
        value=read(folder/name,65536)
        if isinstance(value,dict):
            # Timing and trusted counters; candidate strings/paths are not a new
            # instruction channel, and large tensors/audits are not mounted.
            result['artifacts'][name]={k:v for k,v in value.items() if number(v) or isinstance(v,bool)}
            for key,curve in value.items():
                if (any(token in key.lower() for token in ('loss','gradient','grad_norm','learning_rate')) and
                    isinstance(curve,list) and curve and all(number(v) for v in curve)):
                    result['artifacts'][name][key]={'recorded_count':len(curve),
                        'samples':curve[:4096],'truncated':len(curve)>4096}
    for path in [folder/'development_case_metrics.json',*sorted(set(folder.glob('diagnostic_*.json')) | {Path(str(p)[:-3]) for p in folder.glob('diagnostic_*.json.gz')})[:20]]:
        value=read(path,2**21)
        if not isinstance(value,dict):continue
        cases=value.get('cases',value.get('per_image',[]))
        if not isinstance(cases,list):continue
        observations=[]
        for case in cases[:2000]:
            if not isinstance(case,dict):continue
            data=case.get('metrics',case)
            if not isinstance(data,dict):continue
            record={k:v for k,v in data.items() if number(v) or isinstance(v,bool)}
            if record:observations.append(record)
        result['artifacts'][path.name]={'scope':'authorized normal/synthetic development only; not official scores',
            'recorded_count':len(cases),'truncated':len(cases)>2000,'per_image_measurements':observations}
        # Nested records used to disappear from the agent's evidence view. Show
        # what is already saved without mounting arbitrary strings, IDs or maps;
        # availability does not certify that the cross-arm analysis was done.
        nested=value.get('evidence')
        if isinstance(nested,dict):
            inventory={}
            for key,part in nested.items():
                if not isinstance(key,str) or not re.fullmatch(r'[A-Za-z0-9_]{1,100}',key):continue
                if isinstance(part,list):
                    keys=part[0].keys() if part and isinstance(part[0],dict) else []
                    inventory[key]={'recorded_count':len(part),'record_fields':[k for k in keys
                        if isinstance(k,str) and re.fullmatch(r'[A-Za-z0-9_]{1,100}',k)]}
                elif key.endswith('status') and isinstance(part,str):
                    inventory[key]={'declared_status':part.split()[0] if part.split() and part.split()[0] in
                        {'COMPLETE','INCOMPLETE','PENDING'} else 'RECORDED_TEXT','verified_analysis':False}
            result['artifacts'][path.name]['saved_evidence_inventory']=inventory
    if feedback:
        import numpy as np
        output=Path(feedback['artifact_dir']);cases=read(output/'case_scores.json',2**22)
        if isinstance(cases,list):
            aggregates={}
            threshold=feedback.get('metrics',{}).get('dev_real/normal_only_threshold')
            for category in ('good','logical_anomalies','structural_anomalies'):
                scores=[c['image_score'] for c in cases if c.get('category')==category and number(c.get('image_score'))]
                if scores:aggregates[category]={'count':len(scores),'score_quantiles':np.quantile(scores,[0,.25,.5,.75,1]).tolist(),
                    'above_frozen_normal_threshold':sum(x>threshold for x in scores) if number(threshold) else None}
            result['real_development_aggregate_diagnostics']=aggregates
    if (result['training_trajectory']['status']!='AVAILABLE' and
        not any(k.startswith(('loss/','optimization/')) for k in result['training_and_efficiency']) and
        not any(isinstance(v,dict) and 'samples' in v for name in ('training_timing.json','training_audit.json')
                for v in result['artifacts'].get(name,{}).values())):
        result['unavailable'].append('Training trajectory export status: '+result['training_trajectory']['status']+
            '; inspect its reason and surviving observations before proposing more measurement')
    return result


def research_evidence(store, repo_root=REPO, requested=()):
    """Bounded durable context: requested baselines, recent failures, best and recent evidence.

    Only committed candidate source, configuration and aggregate evidence are exposed.
    No image, mask, checkpoint, credential, or live ledger enters the agent mount.
    """
    rows = store.list_runs(5000)
    for rid in requested:
        if not any(r['run_id']==rid for r in rows):
            row=store.get_run(rid)
            if row: rows.append(row)
    with store.connect() as con:
        records = con.execute("SELECT run_id,payload_json FROM events WHERE kind='REAL_DEVELOPMENT_FEEDBACK' AND id IN (SELECT MAX(id) FROM events WHERE kind='REAL_DEVELOPMENT_FEEDBACK' GROUP BY run_id)").fetchall()
    summaries = {r['run_id']:None for r in rows}
    summaries.update({r['run_id']:json.loads(r['payload_json']) for r in records if r['run_id'] in summaries})
    def quality(row):
        return (summaries[row['run_id']] or {}).get('metrics', {}).get('dev_real/logical_au_spro_0_05_compatible', -1)
    from orchestrator.model_registry import states, research_states, retained, frontier
    retained_models=retained(store)
    persistent_ids=[retained_models[s['retention_id']]['run_id'] for s in states(store).values()]
    persistent_ids += [retained_models[s['retention_id']]['run_id'] for s in research_states(store).values()]
    # Retained implementations are primary research resources, including methods
    # outside the current Pareto frontier. Keep the prompt an index, not a dump.
    persistent_ids += [m['run_id'] for m in retained_models.values()]
    for cid in {m['cohort_id'] for m in retained_models.values()}:
        group=[m for m in retained_models.values() if m['cohort_id']==cid]
        persistent_ids += [retained_models[rid]['run_id'] for rid in frontier(group)]
    wanted = list(requested) + persistent_ids + [r['run_id'] for r in sorted(rows,key=quality,reverse=True)[:3]]
    for rid in persistent_ids:
        if not any(r['run_id']==rid for r in rows):
            row=store.get_run(rid)
            if row:rows.append(row)
    wanted += [r['run_id'] for r in rows if r['status'] in {'FAILED','OOM','TIMED_OUT','INTERRUPTED'}]
    wanted += [r['run_id'] for r in rows[:3]]
    chosen = list(dict.fromkeys(wanted))
    context, files = [], {}
    for rid in chosen:
        row = next((r for r in rows if r['run_id']==rid), None)
        if not row or row['candidate_id']=='toy_normal_ae': continue
        item = {k:row[k] for k in ('run_id','hypothesis_id','candidate_id','status','error','git_sha','config_json')}
        item['real_feedback'] = summaries[rid]
        item['investigation_observations'] = investigation_observations(store,row,summaries[rid])
        with store.connect() as con:
            review = con.execute("SELECT payload_json FROM events WHERE run_id=? AND kind='CRITIC_REVIEW' ORDER BY id DESC LIMIT 1",(rid,)).fetchone()
            comparison = con.execute("SELECT payload_json FROM events WHERE run_id=? AND kind='SCIENTIFIC_COMPARISON' ORDER BY id DESC LIMIT 1",(rid,)).fetchone()
        item['critique'] = json.loads(review[0]) if review else {}
        item['comparison'] = json.loads(comparison[0]) if comparison else {'status':'HISTORICAL_UNDECLARED_PROTOCOL'}
        try:
            reference, _, _ = baseline_reference(store, rid, repo_root)
            item['frozen_reference'] = reference
        except (ValueError, FileNotFoundError, KeyError, subprocess.CalledProcessError, PermissionError):
            pass
        context.append(item)
        if not re.fullmatch(r'[A-Za-z0-9_-]+', rid) or not row['git_sha']: continue
        try:
            source = subprocess.run(['git','-C',str(repo_root),'show',f"{row['git_sha']}:candidates/{row['candidate_id']}/model.py"],
                                    check=True,capture_output=True).stdout
            if hashlib.sha256(source).hexdigest()!=json.loads(row['config_json']).get('model_sha256'): continue
        except subprocess.CalledProcessError:
            continue
        root = store.path.parent/'research_evidence'
        folder = root/rid/digest(item)[:16]
        if root.is_symlink() or any(p.is_symlink() for p in (root/rid,folder)):
            raise PermissionError('research context directory must not use symlinks')
        folder.mkdir(parents=True,exist_ok=True,mode=0o700)
        for name, data in {'model.py':source, 'configuration.json':row['config_json'].encode(),
                           'evidence.json':json.dumps(item,sort_keys=True).encode()}.items():
            target = folder/name
            if target.exists():
                if target.is_symlink() or target.read_bytes()!=data: raise PermissionError('immutable evidence snapshot changed')
            else:
                target.write_bytes(data); target.chmod(0o444)
            files[f'{rid}/{name}'] = target
    return context, files


def execution_source(run, store, runtime, repo_root=REPO):
    """Materialize only verified committed source into controller-owned job inputs."""
    reference = json.loads(run['config_json']).get('frozen_baseline')
    if not reference:
        from orchestrator.experiment_runner import candidate_file
        return candidate_file(repo_root, run['candidate_id'])
    source, _ = verify_baseline(store, reference, repo_root)
    folder = Path(runtime) / 'controller/job_inputs' / run['run_id'] / 'source'
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    target = folder / 'model.py'
    if target.exists():
        if target.is_symlink() or target.read_bytes() != source:
            raise PermissionError('pinned baseline source was changed')
    else:
        target.write_bytes(source); target.chmod(0o444)
    return target


def comparison_result(plan, runs, feedback=None, *, seeds=None):
    """Check actual cell coverage/configuration and finite measured endpoints."""
    from benchmark.train_adapter import diagnostic_measurement_catalog,canonical_diagnostic_measurement
    catalog=diagnostic_measurement_catalog(plan['diagnostics'])
    feedback = feedback or {}
    selected_seeds = plan['seeds'] if seeds is None else seeds
    selected_cells = [(a,s) for a,s in cells(plan) if s in selected_seeds]
    expected = {(a['arm_id'], s) for a, s in selected_cells}
    found = {}
    problems = []
    for row in runs:
        cfg = json.loads(row['config_json'])
        if cfg.get('plan_sha256') != digest(plan):
            continue
        key = (cfg.get('plan_arm'), cfg.get('plan_pair_seed',cfg.get('seed')))
        if key not in expected or key in found:
            problems.append(f'unexpected or repeated cell {key}')
        found[key] = row
    results = []
    for arm, seed in selected_cells:
        row = found.get((arm['arm_id'], seed))
        missing = []
        if row is None:
            problems.append(f"missing arm {arm['arm_id']} seed {seed}")
            results.append({'arm': arm['arm_id'], 'seed': seed, 'status': 'MISSING'})
            continue
        cfg = json.loads(row['config_json'])
        reused = cfg.get('verified_baseline_reuse')
        learning_cfg = cfg.get('baseline_effective_configuration',{}) if reused else cfg
        if cfg.get('execution_kind') != arm['execution'] and not (reused and arm['execution']=='train' and cfg.get('execution_kind')=='frozen'):
            missing.append('execution kind')
        for k, v in training_settings(plan, arm).items():
            if arm['execution'] == 'train' and learning_cfg.get(k) != v:
                missing.append(f'effective setting {k}')
        if cfg.get('inference') != arm['inference'] or cfg.get('diagnostics') != plan['diagnostics']:
            missing.append('inference/diagnostic configuration')
        if row['status'] not in {'COMPLETED', 'REVIEWED', 'PROMOTED', 'REJECTED'}:
            missing.append(f"job status {row['status']}: {row.get('error', '')}")
        run_metrics = json.loads(row['metrics_json'])
        if reused:
            run_metrics = dict(run_metrics, **cfg['reused_training_metrics'])
        real = feedback.get(row['run_id'], {}).get('metrics', {})
        measurements = {}
        for request in plan['required_measurements']:
            source, key = request['source'], request['key']
            storage=catalog[canonical_diagnostic_measurement(catalog,key)] if source=='diagnostic' else key
            value = real.get(key) if source == 'real' else run_metrics.get(storage)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                missing.append(f'{source}:{key}')
            else:
                measurements[f'{source}:{key}'] = value
        for d in plan['diagnostics']:
            for key in d['required_metrics']:
                if catalog[f"{d['diagnostic_id']}/{key}"] not in run_metrics:
                    missing.append(f"diagnostic:{d['diagnostic_id']}/{key}")
        for key in ('protocol/optimizer_updates', 'protocol/source_exposures'):
            if key not in run_metrics:
                missing.append(key)
        for key, requested in [('optimizer_updates','expected_optimizer_updates'), ('source_exposures','expected_source_exposures')]:
            actual_count=run_metrics.get('protocol/'+key)
            expected_count = 0 if arm['execution']=='frozen' else cfg.get(requested)
            dynamic = plan.get('schema_version') in {'3.0','4.0'} and arm['execution']=='train'
            if (dynamic and (isinstance(actual_count,bool) or not isinstance(actual_count,(int,float)) or actual_count<1)) or (not dynamic and actual_count != expected_count):
                missing.append('training count '+key)
        if plan.get('schema_version') in {'3.0','4.0'} and arm['execution']=='train':
            target=learning_cfg.get('training_budget_seconds',0)
            if not target or run_metrics.get('training/duration_seconds',-1)<target or run_metrics.get('training/target_reached')!=1:
                missing.append('required actual training duration not verified')
            if plan.get('schema_version')=='4.0' and (learning_cfg.get('training_completion_policy')!='elapsed-training-loop-v1' or
                run_metrics.get('training/loop_elapsed_seconds')!=run_metrics.get('training/duration_seconds') or
                run_metrics.get('training/timing_verified')!=1):
                missing.append('elapsed training-loop timing definition not verified')
        actual_seed=training_seed(arm,seed)
        if cfg.get('seed') != actual_seed or run_metrics.get('protocol/seed') != actual_seed:
            missing.append('measured seed')
        if missing:
            problems.append(f"{arm['arm_id']} seed {seed}: {', '.join(missing)}")
        results.append({'arm': arm['arm_id'], 'seed': seed, 'run_id': row['run_id'],
                        'training_seed':actual_seed,
                        'status': row['status'], 'missing': missing, 'measurements': measurements,
                        'effective_configuration_sha256':digest(cfg), 'source_sha256':cfg.get('model_sha256'),
                        'git_commit':row.get('git_sha'), 'optimizer_updates':run_metrics.get('protocol/optimizer_updates'),
                        'source_exposures':run_metrics.get('protocol/source_exposures')})
        if reused:
            results[-1]['reused_baseline'] = dict(reused, new_optimizer_updates=0, new_source_exposures=0)
        results[-1]['evaluation_reference'] = {k:v for k,v in feedback.get(row['run_id'],{}).items()
            if k in {'evaluation_id','split_id','evaluator_version','cache_identity','reused_from_evaluation_id','checkpoint_sha256'}}
    differences = []
    reference_arm = plan['baseline_arm_id']
    by_cell = {(r['arm'], r['seed']): r for r in results}
    for arm in (a for a in plan['arms'] if a['arm_id'] != reference_arm):
        for seed in selected_seeds:
            left, right = by_cell[(arm['arm_id'], seed)], by_cell[(reference_arm, seed)]
            for key, value in left.get('measurements', {}).items():
                if key in right.get('measurements', {}):
                    differences.append({'arm': arm['arm_id'], 'reference_arm': reference_arm,
                                        'seed': seed, 'measurement': key,
                                        'difference': value - right['measurements'][key]})
    intervals = []
    for comparison in plan['paired_comparisons']:
        for seed in selected_seeds:
            try:
                from benchmark.metrics_v2 import paired_image_difference
                measurements = []
                for arm_id in (comparison['left_arm'],comparison['right_arm']):
                    row = found[(arm_id,seed)]
                    folder = Path(row['artifact_dir'])
                    path = folder/f"diagnostic_{comparison['diagnostic_id']}.json"
                    if path.is_symlink() or not path.resolve().is_relative_to(folder.resolve()):
                        raise ValueError('unsafe paired diagnostic path')
                    items = json.loads(path.read_text()).get('per_image',[])
                    values = {item['source_id']:float(item['metrics'][comparison['metric']]) for item in items}
                    if not values or len(values)!=len(items): raise ValueError('missing/duplicate image units')
                    measurements.append(values)
                left,right=measurements
                if set(left)!=set(right):raise ValueError('paired assessment source identities differ')
                ids=sorted(left)
                interval=paired_image_difference([left[i] for i in ids],[right[i] for i in ids],
                    seed=comparison['bootstrap_seed'],repeats=comparison['repeats'])
                intervals.append(dict(interval,comparison_id=comparison['comparison_id'],training_seed=seed))
            except (KeyError,ValueError,TypeError,OSError) as exc:
                problems.append(f"paired comparison {comparison['comparison_id']} seed {seed}: {exc}")
    from orchestrator.planning_contract import evidence_classification, comparison_controls
    controls=comparison_controls(plan,runs,seeds=selected_seeds)
    eligibility=evidence_classification(plan, runs)
    if problems:
        eligibility.update(promotion_eligible=False,evidence_level='INCOMPLETE')
        eligibility['reasons'].append('Requested execution or measured evidence is incomplete.')
    fixed=any(a.get('fixed_checkpoint_seed') is not None for a in plan['arms'])
    from orchestrator.confirmation import normal_interval,paired_seed_summary
    normal_uncertainty=[]
    for row in runs:
        measurements=feedback.get(row['run_id'],{}).get('metrics',{})
        n=measurements.get('dev_real/normal_images');fp=measurements.get('dev_real/normal_false_positives')
        if isinstance(n,(int,float)) and isinstance(fp,(int,float)) and 0<=fp<=n and n>=1 and int(n)==n and int(fp)==fp:
            normal_uncertainty.append(dict(normal_interval(fp,n),run_id=row['run_id']))
    return {'comparison_controls':controls,'normal_false_positive_uncertainty':normal_uncertainty,
            'paired_training_seed_summary':paired_seed_summary(plan,differences),
            'scientific_eligibility':eligibility, 'plan_id': plan['plan_id'], 'hypothesis_id': plan['hypothesis_id'],
            'plan_sha256': digest(plan), 'version': contract_version(plan), 'kind': plan['kind'],
            'status': 'INCOMPLETE' if problems else ('COMPLETE_CONTROLLED' if plan['kind'] == 'controlled_comparison' and not fixed else 'COMPLETE_EXPLORATORY'),
            'expected_jobs': len(expected), 'recorded_jobs': len(found), 'problems': problems,
            'cells': results, 'paired_seed_differences': differences, 'paired_image_intervals': intervals,
            'interpretation': 'Execution completeness only; hypothesis support and uncertainty require critique.'}


def plan_history(campaigns, campaign_id):
    with campaigns.store.connect() as con:
        return [json.loads(r[0]) for r in con.execute(
            "SELECT payload_json FROM campaign_events WHERE campaign_id=? AND kind='EXPERIMENT_PLAN_REGISTERED' ORDER BY id",
            (campaign_id,))]


def record_result(store, campaigns, campaign_id, plan, runs, runtime, error=''):
    from orchestrator.development_feedback import latest_summary
    from orchestrator.mlflow_tracker import enqueue_run_tracking
    from orchestrator.adaptive_experiments import decisions, finish_result
    stopped = next((d for d in decisions(campaigns,campaign_id,plan) if not d['schedule_next_seed']),None)
    result = comparison_result(plan, runs, {r['run_id']: latest_summary(store, r['run_id']) or {} for r in runs},
                               seeds=stopped['evaluated_seeds'] if stopped else None)
    if error:
        result['status'] = 'INCOMPLETE'; result['problems'].append(error)
        result['scientific_eligibility'].update(promotion_eligible=False,evidence_level='INCOMPLETE')
    result = finish_result(campaigns,campaign_id,plan,result)
    campaigns.event(campaign_id, 'EXPERIMENT_PLAN_RESULT', result=result)
    for row in runs:
        if json.loads(row['config_json']).get('plan_sha256') != digest(plan):
            continue
        with store.connect() as con:
            con.execute('INSERT INTO events(run_id,time,kind,payload_json) VALUES(?,?,?,?)',
                        (row['run_id'], time.time(), 'SCIENTIFIC_COMPARISON', json.dumps(result, sort_keys=True)))
        folder = Path(row['artifact_dir']) if row['artifact_dir'] else None
        if folder and folder.resolve() == (Path(runtime)/'jobs'/row['run_id']).resolve():
            (folder/'plan_comparison.json').write_text(json.dumps({'plan': plan, 'result': result}, sort_keys=True, indent=2))
            enqueue_run_tracking(store, row['run_id'], event_key_suffix='plan:' + digest(result))
    return result


def execute_plan(store, campaigns, campaign_id, runtime, plan):
    """Execute exact arm/seed cells through the existing guarded queue. Never replay."""
    from orchestrator import controller
    from orchestrator.autonomy import await_authorized_stage, CampaignHalted
    from orchestrator.budgets import BudgetExceeded, CodexBudgetExhausted, enforce
    from orchestrator.codex_runner import ProviderSchemaError
    from orchestrator.experiment_runner import candidate_file, sha256

    runtime = Path(runtime)
    plan=canonicalize_diagnostic_measurements(plan)
    record = register_plan(store, campaigns, campaign_id, plan)
    with store.connect() as con:
        finished = con.execute("SELECT payload_json FROM campaign_events WHERE campaign_id=? AND kind='EXPERIMENT_PLAN_RESULT' ORDER BY id DESC",(campaign_id,)).fetchall()
    published = next((json.loads(r[0])['result'] for r in finished
                      if json.loads(r[0])['result']['plan_sha256']==digest(plan)),None)
    if published is not None:
        return published  # Published complete/incomplete comparisons are historical evidence.
    from orchestrator.planning_contract import admit_plan
    admit_plan(plan,store,controller.REPO)
    cfg = json.loads(campaigns.get(campaign_id)['config_json'])
    limits = cfg['limits']; budget = plan.get('resource_budget')
    if campaign_timed(plan):
        from orchestrator.campaign_config import time_based
        if not time_based(cfg):raise CandidateValidationError('campaign-timed plans require the two-time campaign configuration')
    error = ''
    try:
        # Admit the complete pending frozen matrix before dispatching its first
        # cell. Exact checkpoint-copy bytes are a lower bound; never invent a
        # reservation from agent prose or treat filesystem free space as quota.
        from orchestrator.budgets import enforce_disk
        required_bytes = 0
        for arm, seed in cells(plan):
            if arm['execution'] != 'frozen' or store.get_run(cell_run_id(campaign_id, plan, arm['arm_id'], seed)):
                continue
            if not arm['source_arm_id']:
                reference = next(b for b in plan['baselines'] if b['baseline_id'] == arm['baseline_by_seed'][str(seed)])
                _, origin = verify_baseline(store, reference, controller.REPO)
                required_bytes += sum((Path(origin['artifact_dir'])/'checkpoint'/name).stat().st_size
                                      for name in ('model.pt','checkpoint_manifest.json'))
        enforce_disk(runtime, required_bytes=required_bytes)
        if plan['evaluation']['real_development_feedback'] and not cfg['research'].get('real_development_feedback'):
            raise PermissionError('plan requested real feedback outside campaign authorization')
        usage = campaigns.usage(campaign_id)
        existing = [r for r in campaigns.runs(campaign_id) if json.loads(r['config_json']).get('plan_sha256') == digest(plan)]
        from orchestrator.adaptive_experiments import authorized_seeds
        initial_cells = [(a,s) for a,s in cells(plan) if s in authorized_seeds(campaigns,campaign_id,plan)]
        pending_cells = [(a,s) for a,s in initial_cells if not store.get_run(cell_run_id(campaign_id,plan,a['arm_id'],s))]
        remaining_cells = len(pending_cells)
        if budget and ((limits['max_experiments'] is not None and remaining_cells + usage['experiments'] > limits['max_experiments']) or
            budget['max_job_seconds'] > limits['max_job_seconds'] or
            budget['max_gpu_seconds'] > limits['max_gpu_hours']*3600 or
            budget['max_wall_seconds'] > limits['max_wall_hours']*3600):
            raise CandidateValidationError('scientific plan exceeds authorized campaign ceilings; no defaults substituted')
        from orchestrator.campaign_config import time_based, plan_seconds, operation_cancelled
        if time_based(cfg) and plan_seconds(plan,cfg) > limits['max_wall_hours']*3600-usage['wall_seconds']:
            raise BudgetExceeded('complete frozen comparison plus evaluation and critique cannot fit remaining research duration')
        if plan.get('schema_version') in {'3.0','4.0'}:
            from orchestrator.campaign_config import training_execution_estimate,remaining_wall
            estimate=training_execution_estimate(store,cfg,jobs=remaining_cells,
                newly_trained=sum(a['execution']=='train' for a,seed in pending_cells),
                real_feedback=plan['evaluation']['real_development_feedback'],critique=True,
                source_sha256=sha256(candidate_file(controller.REPO,plan['hypothesis_id'])) if any(a['execution']=='train' for a in plan['arms']) else None,loop_timed=plan.get('schema_version')=='4.0')
            campaigns.event(campaign_id,'TRAINING_TARGET_ADMISSION',plan_id=plan['plan_id'],estimate=estimate)
            if remaining_wall(campaigns.get(campaign_id),time.time())<estimate['required_seconds']:
                raise CandidateValidationError('insufficient research time for complete required-duration matrix, preparation, evaluation and critique; revise plan, never shorten training')
        train_arms = [a for a in plan['arms'] if a['execution'] == 'train']
        module = candidate_file(controller.REPO, plan['hypothesis_id']) if train_arms or plan['diagnostics'] else None
        if train_arms and time_based(cfg):
            from orchestrator.experiment_runner import require_training_phases
            require_training_phases(module,target=True,loop=plan.get('schema_version')=='4.0') if plan.get('schema_version') in {'3.0','4.0'} else require_training_phases(module)
        source_hash = sha256(module) if module else ''
        if train_arms:
            from benchmark.synthetic_geometry import validate_candidate_geometry
            from orchestrator.controller_errors import candidate_check
            candidate_check(validate_candidate_geometry,module)
        trusted_files = ['orchestrator/autonomy.py','orchestrator/controller.py','orchestrator/experiment_plan.py',
                         'orchestrator/planning_contract.py','orchestrator/experiment_runner.py','orchestrator/sandbox.py','orchestrator/development_feedback.py','orchestrator/loader_recovery.py',
                         'benchmark/synthetic_geometry.py','scripts/run_candidate.py','scripts/training_phase.py','scripts/paired_controls.py','scripts/tensor_bytes.py','scripts/feedback_infer.py','scripts/candidate_smoke.py',
                         'benchmark/train_adapter.py','benchmark/feedback_metrics.py','benchmark/feedback_data.py',
                         'benchmark/feedback_artifacts.py','orchestrator/storage_cleanup.py',
                         'schemas/experiment_plan.schema.json','configs/development_feedback.json']
        trusted_files += ['orchestrator/model_registry.py','configs/champion_policy.json',
                          'orchestrator/adaptive_experiments.py','orchestrator/baseline_reuse.py','orchestrator/confirmation.py',
                          'orchestrator/campaign_config.py','orchestrator/state_store.py','orchestrator/campaign_state.py','orchestrator/budgets.py',
                          'orchestrator/gpu_queue.py','orchestrator/codex_runner.py','orchestrator/codex_sandbox.py',
                          'benchmark/data_guard.py','benchmark/validation.py','benchmark/metrics_v2.py',
                          'benchmark/metrics.py','benchmark/inference_benchmark.py','pyproject.toml',
                          'RESEARCH_CHARTER.md','research_program.md']
        trusted_hashes = {f:sha256(REPO/f) for f in trusted_files}
        from benchmark.data_guard import load_manifest, manifest_fingerprint
        manifest, _ = load_manifest(runtime/'good_manifest.json')
        data_pin = {'fingerprint':manifest_fingerprint(manifest),'ordered_entries_sha256':digest(manifest['images'])}
        with store.connect() as con:
            pinned = con.execute("SELECT payload_json FROM campaign_events WHERE campaign_id=? AND kind='PLAN_SOURCE_PINNED' ORDER BY id", (campaign_id,)).fetchall()
        prior_pin = next((json.loads(r[0]) for r in pinned if json.loads(r[0])['plan_sha256'] == digest(plan)), None)
        if prior_pin and prior_pin['source_sha256'] != source_hash:
            raise PermissionError('candidate source changed during a registered comparison')
        if prior_pin and (prior_pin['trusted_source_sha256']!=trusted_hashes or prior_pin['data_pin']!=data_pin):
            raise PermissionError('trusted evaluator/protocol or ordered evaluation sources changed during comparison')
        if not prior_pin:
            campaigns.event(campaign_id, 'PLAN_SOURCE_PINNED', plan_sha256=digest(plan), source_sha256=source_hash,
                            trusted_source_sha256=trusted_hashes,data_pin=data_pin)
        def verify_inputs():
            current_manifest=json.loads((runtime/'good_manifest.json').read_text())
            if {'fingerprint':manifest_fingerprint(current_manifest),'ordered_entries_sha256':digest(current_manifest['images'])} != data_pin:
                raise PermissionError('training/calibration/assessment source order changed during comparison')
            if any(sha256(REPO/f)!=value for f,value in trusted_hashes.items()):
                raise PermissionError('trusted evaluation code changed during comparison')
            if module and sha256(module)!=source_hash:
                raise PermissionError('candidate or shared diagnostic source changed during comparison')
        def ensure_feedback(row):
            if not plan['evaluation']['real_development_feedback']:
                return
            from orchestrator.automatic_atlas import MAX_REPLAY_SECONDS, compare_feedback, existing_pin, pin_incumbents
            from orchestrator.development_feedback import evaluate_run, latest_summary

            import logging
            import sqlite3

            run_id = row['run_id']
            summary = latest_summary(store, run_id)
            pin = None
            deadline = min(campaigns.get(campaign_id)['created_at'] + limits['max_wall_hours'] * 3600,
                           float('inf') if campaign_timed(plan) else record['registered_at'] + budget['max_wall_seconds'])
            cancel = lambda: operation_cancelled(campaigns, campaign_id)
            if summary is None:
                await_authorized_stage(campaigns, campaign_id, finishing=True)
                remaining = deadline - time.time()
                if remaining < 1:
                    raise BudgetExceeded('wall budget reached before required feedback')
                try:
                    pin = pin_incumbents(store, run_id, campaign_id)
                except (sqlite3.Error, OSError, ValueError, KeyError) as exc:
                    logging.getLogger(__name__).warning("Atlas pin unavailable for %s (%s)", run_id, type(exc).__name__)
                timeout = remaining if time_based(cfg) else min(900, cfg['research'].get('feedback_cpu_timeout_seconds', 600), int(remaining))
                summary = evaluate_run(runtime, store, run_id, timeout=timeout, deadline=deadline,
                                       personal_mode_authorized=True, cancel=cancel)
            if not any(e['kind'] == 'REAL_DEVELOPMENT_FEEDBACK' and json.loads(e['payload_json']).get('run_id') == run_id
                       for e in campaigns.events(campaign_id, 100000)):
                campaigns.event(campaign_id, 'REAL_DEVELOPMENT_FEEDBACK', run_id=run_id, summary=summary)
            # This replay uses immutable maps and completes before the next critic and retention pass.
            if summary.get('status') == 'COMPLETE_COMPATIBLE_DEVELOPMENT':
                try:
                    if pin is None:
                        pin = existing_pin(store, run_id, campaign_id, evaluation_id=summary['evaluation_id'])
                    compare_feedback(runtime, store, run_id, summary, pin,
                                     deadline_seconds=min(MAX_REPLAY_SECONDS, deadline - time.time() - 90), cancel=cancel)
                except (sqlite3.Error, OSError, ValueError, KeyError) as exc:
                    logging.getLogger(__name__).warning("Atlas bookkeeping failed for %s (%s)", run_id, type(exc).__name__)
        for arm, seed in cells(plan):
            await_authorized_stage(campaigns, campaign_id)
            if plan.get('adaptive_continuation') and seed not in authorized_seeds(campaigns,campaign_id,plan):
                from orchestrator.adaptive_experiments import review_continuation
                from orchestrator.development_feedback import latest_summary
                prefix=plan['seeds'][:plan['seeds'].index(seed)]
                measured=comparison_result(plan,campaigns.runs(campaign_id),
                    {r['run_id']:latest_summary(store,r['run_id']) or {} for r in campaigns.runs(campaign_id)},seeds=prefix)
                if measured['status']=='INCOMPLETE':
                    error='Initial/continued seed group lacks complete measured evidence; no optional work admitted'
                    break
                decision=review_continuation(store,campaigns,campaign_id,plan,measured,prefix)
                if not decision['schedule_next_seed']:
                    break
                # Admission reserves the next scientifically justified group, never all optional seeds.
                estimate=training_execution_estimate(store,cfg,jobs=len(plan['arms']),
                    newly_trained=sum(a['execution']=='train' for a in plan['arms']),
                    real_feedback=plan['evaluation']['real_development_feedback'],critique=True,
                    source_sha256=source_hash,loop_timed=True)
                if remaining_wall(campaigns.get(campaign_id),time.time())<estimate['required_seconds']:
                    raise BudgetExceeded('insufficient duration for next complete seed group and review; never shorten training')
            rows = campaigns.runs(campaign_id)
            plan_runs = [r for r in rows if json.loads(r['config_json']).get('plan_sha256') == digest(plan)]
            rid = cell_run_id(campaign_id, plan, arm['arm_id'], seed)
            if store.get_run(rid):
                # Completed learning is never replayed; a crash before feedback
                # may finish its authorized evaluation through the existing cache.
                if store.get_run(rid)['status'] in {'COMPLETED','REVIEWED','PROMOTED','REJECTED'}:
                    verify_inputs()
                    ensure_feedback(store.get_run(rid))
                # Any recorded attempt is evidence. Interrupted/failed cells are not replayed.
                if store.get_run(rid)['status'] not in {'COMPLETED','REVIEWED','PROMOTED','REJECTED'}:
                    if plan['failure_criteria']['on_job_failure'] == 'stop':
                        break
                continue
            failed = sum(r['status'] in {'FAILED','OOM','TIMED_OUT','CANCELLED','INTERRUPTED'} for r in plan_runs)
            if failed >= plan['failure_criteria']['max_failed_jobs']:
                break
            if campaign_timed(plan):
                from orchestrator.campaign_config import remaining_wall
                remaining_wall_seconds = remaining_wall(campaigns.get(campaign_id), time.time())
                if remaining_wall_seconds <= 0:raise CampaignHalted('research duration exhausted')
                job_seconds = remaining_wall_seconds  # Original campaign deadline, never a job allowance.
                enforce(store, runtime=runtime, campaign_id=campaign_id)
            else:
                remaining_gpu = min(limits['max_gpu_hours']*3600-campaigns.usage(campaign_id)['gpu_seconds'],
                                    budget['max_gpu_seconds']-sum(r['gpu_seconds'] for r in plan_runs))
                remaining_wall = min(limits['max_wall_hours']*3600-campaigns.usage(campaign_id)['wall_seconds'],
                                     budget['max_wall_seconds']-(time.time()-record['registered_at']))
                if min(remaining_gpu, remaining_wall) < budget['max_job_seconds']:
                    raise BudgetExceeded('insufficient authorized time for the exact planned job allowance')
                enforce(store, next_gpu_seconds=budget['max_job_seconds'], runtime=runtime, campaign_id=campaign_id)
                job_seconds = budget['max_job_seconds']
            effective = training_settings(plan, arm)
            verify_inputs()
            effective.update(seed=seed, inference=arm['inference'], diagnostics=plan['diagnostics'],
                             plan_id=plan['plan_id'], plan_sha256=digest(plan), plan_arm=arm['arm_id'],
                             plan_contract_version=contract_version(plan), execution_kind=arm['execution'], model_sha256=source_hash,
                             metric_evaluator_version='development-v2.0')
            if arm.get('fixed_checkpoint_seed') is not None:
                effective.update(seed=arm['fixed_checkpoint_seed'],plan_pair_seed=seed)
            candidate_id = plan['hypothesis_id']
            if arm['execution'] == 'frozen':
                if arm['source_arm_id']:
                    source_id = cell_run_id(campaign_id, plan, arm['source_arm_id'], seed)
                    reference, _, origin = baseline_reference(store, source_id, controller.REPO)
                else:
                    reference = next(b for b in plan['baselines'] if b['baseline_id'] == arm['baseline_by_seed'][str(seed)])
                    _, origin = verify_baseline(store, reference, controller.REPO)
                origin_cfg = json.loads(origin['config_json'])
                if origin_cfg.get('seed') != effective['seed']:
                    raise CandidateValidationError('frozen checkpoint does not belong to requested seed')
                for key in set(plan['controlled_variables']) | {'size'}:
                    if origin_cfg.get(key) != effective.get(key):
                        raise CandidateValidationError(f'frozen baseline does not match controlled setting {key}')
                effective.update(frozen_baseline=reference, baseline_effective_configuration=origin_cfg,
                                 model_sha256=reference['source_sha256'])
                if plan['diagnostics']:
                    effective['diagnostic_provider'] = {'candidate_id':plan['hypothesis_id'],'source_sha256':source_hash}
                candidate_id = origin['candidate_id']
            if plan.get('schema_version') in {'3.0','4.0'}:
                effective['paired_diagnostic_metrics']={d['diagnostic_id']:sorted({x['metric'] for x in plan['paired_comparisons'] if x['diagnostic_id']==d['diagnostic_id']}) for d in plan['diagnostics']}
            if plan.get('confirmation_requirements') and arm['execution']=='train':
                effective['paired_control_requirements']=plan['confirmation_requirements']['paired_controls']
            effective['trusted_source_sha256'] = trusted_hashes
            effective['data_pin'] = data_pin
            if arm['arm_id']==plan['baseline_arm_id'] and arm['execution']=='train' and plan.get('baseline_reuse')=='verified_equivalent':
                from orchestrator.baseline_reuse import find_equivalent
                reuse=find_equivalent(store,plan,arm,effective,cfg,data_pin,controller.REPO)
                if reuse:
                    reference,origin,metrics=reuse
                    effective.update(execution_kind='frozen',frozen_baseline=reference,
                        baseline_effective_configuration=json.loads(origin['config_json']),
                        reused_training_metrics=metrics,
                        verified_baseline_reuse={'reference':reference,'training_run_id':origin['run_id'],
                            'equivalence':'exact source, scientific configuration, data and authenticated training receipts'})
                    if plan['diagnostics']:
                        effective['diagnostic_provider']={'candidate_id':plan['hypothesis_id'],'source_sha256':source_hash}
                    candidate_id=origin['candidate_id']
                    campaigns.event(campaign_id,'BASELINE_REUSED',plan_sha256=digest(plan),arm=arm['arm_id'],seed=seed,
                        run_id=origin['run_id'],reference=reference,execution_run_id=rid)
            rid = controller.queue_candidate(store, plan['hypothesis_id'], candidate_id, 'juice_bottle', 'pilot', 'cuda',
                runtime/'good_manifest.json', seconds=job_seconds, personal_mode_authorized=True,
                campaign_id=campaign_id, campaign_name=cfg['campaign']['name'],
                synthetic_evaluation=plan['evaluation']['synthetic_diagnostics'],
                cuda_smoke_required=effective['execution_kind']=='train', effective_config=effective, run_id=rid)
            campaigns.attach_run(campaign_id, rid)
            campaigns.event(campaign_id, 'EXPERIMENT_QUEUED', run_id=rid, plan_id=plan['plan_id'], arm=arm['arm_id'], seed=seed)
            outcome = controller.run_worker_once(store, runtime/'good_manifest.json', runtime,
                personal_mode_authorized=True, cancel=lambda: operation_cancelled(campaigns,campaign_id), expected_run_id=rid)
            if outcome.get('run_id') != rid:
                raise RuntimeError('guarded queue returned a different planned job')
            row = store.get_run(rid)
            campaigns.update(campaign_id, active_run_id='')
            campaigns.event(campaign_id, 'EXPERIMENT_FINISHED', run_id=rid, status=row['status'])
            if row['status'] == 'COMPLETED':
                ensure_feedback(row)
            elif plan['failure_criteria']['on_job_failure'] == 'stop':
                break
            verify_inputs()
            from orchestrator.storage_cleanup import maybe_cleanup
            maybe_cleanup(runtime,store,force=True,reason='experiment finalized')
    except CodexBudgetExhausted as exc:
        record_result(store,campaigns,campaign_id,plan,campaigns.runs(campaign_id),runtime,str(exc))
        raise
    except (CampaignHalted, BudgetExceeded) as exc:
        error = str(exc)
        from orchestrator.campaign_config import time_based, remaining_wall
        if time_based(cfg) and campaigns.get(campaign_id)['status']=='RUNNING' and remaining_wall(campaigns.get(campaign_id),time.time()) <= 0:
            campaigns.set_status(campaign_id,'LIMIT_REACHED',error)
    except (PermissionError, ProviderSchemaError) as exc:
        record_result(store, campaigns, campaign_id, plan, campaigns.runs(campaign_id), runtime, str(exc))
        raise
    except CandidateExecutionError as exc:
        # Preserve completed training and the immutable incomplete matrix. The
        # ordinary bounded recovery loop receives the actionable loader failure;
        # subsequent planning/review must use a new source revision, never replay
        # the known failed evaluation or rewrite a pinned comparison.
        campaigns.event(campaign_id,'CANDIDATE_EXECUTION_FAILED',**exc.detail)
        record_result(store,campaigns,campaign_id,plan,campaigns.runs(campaign_id),runtime,str(exc))
        raise
    except (CandidateValidationError,TimeoutError) as exc:
        error = f'{type(exc).__name__}: {exc}'
    except Exception as exc:
        # An internal execution defect is not an unsuccessful research method.
        from orchestrator.controller_errors import trusted_failure,record_trusted_failure
        failure=trusted_failure(exc,'plan.execution',fatal=True)
        record_trusted_failure(store,(campaigns,campaign_id),failure,hypothesis_id=plan['hypothesis_id'])
        record_result(store,campaigns,campaign_id,plan,campaigns.runs(campaign_id),runtime,failure.detail['error'])
        raise failure from exc
    active = campaigns.get(campaign_id)['active_run_id']
    if active and (store.get_run(active) or {}).get('status') not in {'RUNNING','QUEUED'}:
        campaigns.update(campaign_id,active_run_id='')
    result = record_result(store, campaigns, campaign_id, plan, campaigns.runs(campaign_id), runtime, error)
    return result


def pending_reviews(store, dataset=None):
    """Read-only durable queue, including completed studies from older campaigns."""
    with store.connect() as con:
        rows=con.execute("SELECT e.* FROM campaign_events e JOIN campaigns c ON c.id=e.campaign_id "
                         "WHERE e.kind IN ('EXPERIMENT_PLAN_REGISTERED','EXPERIMENT_PLAN_RESULT','CRITIQUE') ORDER BY e.id").fetchall()
        configs={r['id']:json.loads(r['config_json']) for r in con.execute('SELECT id,config_json FROM campaigns')}
    plans={};results={};reviewed=set()
    for row in rows:
        value=json.loads(row['payload_json']);cid=row['campaign_id']
        if dataset and configs[cid]['campaign']['dataset']!=dataset:continue
        if row['kind']=='EXPERIMENT_PLAN_REGISTERED':
            plan=value['plan'];plans[(cid,plan['plan_id'])]=plan
        elif row['kind']=='EXPERIMENT_PLAN_RESULT':
            result=value['result'];results[(cid,result['plan_id'])]=result
        elif value.get('plan_id'):reviewed.add((value.get('evidence_campaign_id',cid),value['plan_id']))
    return [{'evidence_campaign_id':key[0],'plan':plans[key],'result':result}
            for key,result in results.items() if key in plans and key not in reviewed
            and result['status'] in {'COMPLETE_CONTROLLED','COMPLETE_EXPLORATORY','ADAPTIVELY_STOPPED'}]


def reconstruct_review(store, campaigns, evidence_campaign_id, plan, result):
    """Verify persisted numerical evidence; never train, evaluate or invent review."""
    if result.get('plan_sha256')!=digest(plan):raise PermissionError('pending review plan hash mismatch')
    rows=[r for r in campaigns.runs(evidence_campaign_id)
          if json.loads(r['config_json']).get('plan_sha256')==digest(plan)]
    by_id={r['run_id']:r for r in rows};availability=[]
    from benchmark.data_guard import sha256_file
    for cell in result['cells']:
        if cell['status']=='CANCELLED_UNSTARTED':continue
        row=by_id.get(cell.get('run_id'))
        if row is None or row['status'] not in {'COMPLETED','REVIEWED','PROMOTED','REJECTED'}:
            raise PermissionError('pending review lacks completed originating run')
        cfg=json.loads(row['config_json'])
        if (cfg.get('plan_arm')!=cell['arm'] or cfg.get('plan_pair_seed',cfg['seed'])!=cell['seed'] or
            cell.get('effective_configuration_sha256')!=digest(cfg)):
            raise PermissionError('pending review effective configuration mismatch')
        checkpoint=Path(row['artifact_dir'])/'checkpoint/model.pt'
        expected=cell.get('checkpoint_sha256')
        if not expected:
            with store.connect() as con:
                feedback=con.execute("SELECT payload_json FROM events WHERE run_id=? AND kind='REAL_DEVELOPMENT_FEEDBACK' ORDER BY id DESC LIMIT 1",(row['run_id'],)).fetchone()
            if feedback:expected=json.loads(feedback[0]).get('checkpoint_sha256')
            else:
                manifest=Path(row['artifact_dir'])/'run_manifest.json'
                if manifest.is_file():expected=json.loads(manifest.read_text()).get('checkpoint_sha256')
        # Existing bytes must be intact. Archived bytes are explicitly unavailable;
        # the numerical critique remains possible, exact frozen replay does not.
        if checkpoint.is_symlink():raise PermissionError('unsafe pending checkpoint link')
        if checkpoint.is_file() and (not expected or sha256_file(checkpoint)!=expected):
            raise PermissionError('pending review checkpoint hash mismatch')
        if checkpoint.is_file():
            # Includes immutable Git source, original configuration and metadata.
            from orchestrator.controller import REPO as source_repo
            reference,_,_=baseline_reference(store,row['run_id'],source_repo)
            if cell.get('source_sha256')!=reference['source_sha256']:
                raise PermissionError('pending review source hash mismatch')
        availability.append({'run_id':row['run_id'],'checkpoint_available':checkpoint.is_file(),
                             'checkpoint_sha256':expected})
    if len(rows)!=sum(cell['status']!='CANCELLED_UNSTARTED' for cell in result['cells']):raise PermissionError('pending review run coverage mismatch')
    return rows,availability


def review_plan(store, campaigns, campaign_id, plan, result, *, evidence_campaign_id=None):
    from orchestrator import atlas_research, controller
    from orchestrator.mlflow_tracker import enqueue_run_tracking
    origin=evidence_campaign_id or campaign_id
    with store.connect() as con:
        proposal_row=con.execute('SELECT proposal_json FROM hypotheses WHERE hypothesis_id=?',
                                 (plan['hypothesis_id'],)).fetchone()
    original_proposal=json.loads(proposal_row['proposal_json']) if proposal_row else None
    alignment_required=bool(original_proposal and 'idea_assessment' in original_proposal)
    if result['status']!='INCOMPLETE':
        rows,availability=reconstruct_review(store,campaigns,origin,plan,result)
    else:
        rows=[r for r in campaigns.runs(origin) if json.loads(r['config_json']).get('plan_sha256')==digest(plan)]
        availability=[]
    run_ids = [row['run_id'] for row in rows]
    atlas_context = atlas_research.review_context(store, run_ids)
    atlas_required = any(atlas_context.values()) or bool(original_proposal and original_proposal.get('atlas_research'))
    campaigns.event(campaign_id,'REVIEW_PENDING',plan_id=plan['plan_id'],evidence_campaign_id=origin)
    prompt = ('Assess this scientific comparison using only measured evidence. Completion is execution completeness, '
              'Study the supplied model source, training controls, recorded learning behavior, diagnostics, failures and prior comparisons. '
              'Explain what changed, which localization or false-positive behavior supports your interpretation and what remains unmeasured. '
              'Do not claim to inspect raw real-development heatmaps or missing learning/gradient trajectories. '
              'Choose a useful next investigation: existing-model analysis, training improvement, replication, a new method or external research. '
              'Literature searches are optional, not the default next step. Maintain 80% localization priority and distinguish research ranking from confirmation. '
              'not hypothesis support. If INCOMPLETE or ADAPTIVELY_STOPPED, do not assert a causal result, supported hypothesis, or promotion. '
              'ADAPTIVELY_STOPPED preserves canceled optional seeds and the predeclared selection process; it is not full multi-seed confirmation. '
              'Exploratory screening does not establish causality. Include exact comparison_status and plan_id. '
              'Separate single-seed results, paired differences and uncertainty; never invent missing diagnostics. '
              + json.dumps({'original_proposal':original_proposal,'plan':plan,'completion':result,'runs':rows,'checkpoint_availability':availability}))
    from orchestrator.model_registry import DECISION_GUIDANCE
    prompt += ('\nDecision-driven critique: '+DECISION_GUIDANCE+
        ' Use suggested_falsification to state outcome-to-action branches and when to stop diagnosis, '
        'not automatically another diagnostic. Explain whether the finding now supports implementing a change, '
        'confirmation, redirection, or a genuinely decision-changing further investigation. '
        'Report unresolved required analysis separately even when scalar execution coverage is complete.')
    if alignment_required:
        from orchestrator.research_ideation import ALIGNMENT_GUIDANCE
        prompt += '\nOriginal-question execution audit: '+ALIGNMENT_GUIDANCE
    if atlas_required:
        prompt += '\n' + atlas_research.REVIEW_GUIDANCE + '\n' + json.dumps(atlas_context)
    def request(feedback, attempt):
        schema=REPO/'schemas/plan_review.schema.json'
        if alignment_required or atlas_required:
            import tempfile
            schema_data = json.loads(schema.read_text())
            if alignment_required:
                from orchestrator.research_ideation import augment_review_schema
                schema_data = augment_review_schema(schema_data)
            if atlas_required:
                atlas_research.require_decision(schema_data, atlas_context, review=True)
            with tempfile.TemporaryDirectory(prefix='loco-ideation-review-') as folder:
                generated=Path(folder)/'schema.json'
                generated.write_text(json.dumps(schema_data))
                return controller._budgeted_invoke_once(store, 'critic', controller.REPO, generated,
                    prompt+feedback, campaign=(campaigns,campaign_id), timeout=180, personal_mode=True,
                    evidence_run_ids=run_ids)
        return controller._budgeted_invoke_once(store, 'critic', controller.REPO, schema,
            prompt+feedback, campaign=(campaigns,campaign_id), timeout=180, personal_mode=True,
                    evidence_run_ids=run_ids)
    def check(response):
        review = response['response']
        if atlas_required:
            atlas_research.validate_decision(review, atlas_context, review=True)
        if alignment_required:
            from orchestrator.research_ideation import validate_alignment
            controller.candidate_check(validate_alignment,review)
        if review['plan_id'] != plan['plan_id'] or review['comparison_status'] != result['status']:
            raise controller.CandidateValidationError('critic comparison identity/status contradicts measured completion')
        if ((result['status'] in {'INCOMPLETE','ADAPTIVELY_STOPPED'} and (review['hypothesis_outcome']=='supported' or review['recommended_next_action']=='promote_for_review')) or
            (review['causal_claim'] and (result['status']!='COMPLETE_CONTROLLED' or not plan['paired_comparisons'] or
                plan.get('adaptive_continuation') or
                any(a.get('fixed_checkpoint_seed') is not None for a in plan['arms']) or
                (plan.get('schema_version')=='4.0' and not result.get('comparison_controls',{}).get('causal_claim_eligible',False))))):
            raise controller.CandidateValidationError('critic attempted a scientific claim unsupported by completed controlled work')
        return review
    try:
        _, review, _ = controller._with_agent_correction(store, (campaigns,campaign_id), 'critic', request, check)
    except Exception as exc:
        campaigns.event(campaign_id,'REVIEW_INTERRUPTED',plan_id=plan['plan_id'],evidence_campaign_id=origin,
                        error=str(exc),error_type=type(exc).__name__)
        from orchestrator.codex_runner import AgentTimedOut
        if isinstance(exc,AgentTimedOut):
            campaigns.event(campaign_id,'REVIEW_DEFERRED',plan_id=plan['plan_id'],evidence_campaign_id=origin,
                reason='Critic deadline expired; preserve completed evidence, allow independent work, resume in a later authorized campaign')
        raise
    for row in rows:
        with store.connect() as con:
            con.execute('INSERT INTO events(run_id,time,kind,payload_json) VALUES(?,?,?,?)',
                        (row['run_id'], time.time(), 'CRITIC_REVIEW', json.dumps(review)))
        if row['status']=='COMPLETED': store.transition(row['run_id'],'REVIEWED')
        enqueue_run_tracking(store,row['run_id'],event_key_suffix='plan-review:'+digest(plan))
    campaigns.event(campaign_id,'CRITIQUE',plan_id=plan['plan_id'],evidence_campaign_id=origin,review=review,
                    run_id=rows[-1]['run_id'] if rows else '')
    campaigns.event(campaign_id,'NEXT_DECISION',action=review['recommended_next_action'],
                    evidence_plan=plan['plan_id'],evidence_run=rows[-1]['run_id'] if rows else '',
                    reason=review['objective_measured_results'],comparison_status=result['status'],
                    **({'atlas_research': review['atlas_research']} if atlas_required else {}),
                    proposed_next_investigation=review.get('suggested_falsification',''),advisory=True,
                    next_hypothesis=f"evidence-followup:{plan['hypothesis_id']}:{review['recommended_next_action']}")
    campaigns.update(campaign_id,next_hypothesis=f"evidence-followup:{plan['hypothesis_id']}:{review['recommended_next_action']}")
    from orchestrator.campaign_config import time_based
    timed=time_based(json.loads(campaigns.get(campaign_id)['config_json']))
    if not timed:
        campaigns.update(campaign_id,consecutive_failures=0 if not any(r['status'] in {'FAILED','OOM','TIMED_OUT'} for r in rows) else campaigns.get(campaign_id)['consecutive_failures']+1)
    elif result['status']=='INCOMPLETE':
        campaigns.recoverable_failure(campaign_id,'comparison INCOMPLETE; preserved for critique, ineligible for promotion')
    if timed and result['status']!='INCOMPLETE':
        from orchestrator.development_feedback import latest_summary
        references=[]
        for row in rows:
            feedback=latest_summary(store,row['run_id']) or {}
            available=next((x['checkpoint_available'] for x in availability if x['run_id']==row['run_id']),False)
            if available and row['status'] in {'COMPLETED','REVIEWED','PROMOTED','REJECTED'} and feedback.get('checkpoint_unchanged') is True:
                reference,_,_=baseline_reference(store,row['run_id'],controller.REPO)
                references.append(reference)
        if references:
            campaigns.event(campaign_id,'VERIFIED_RESEARCH_STATE',plan_id=plan['plan_id'],references=references,
                            result_status=result['status'],critique=review)
    store.set_hypothesis_status(plan['hypothesis_id'],'INCOMPLETE' if result['status']=='INCOMPLETE' else 'COMPLETED')
    from orchestrator.model_registry import consider_comparison
    decisions=consider_comparison(store,campaigns,origin,plan,result,controller.REPO)
    for row in rows:
        with store.connect() as con:
            con.execute('INSERT INTO events(run_id,time,kind,payload_json) VALUES(?,?,?,?)',
                        (row['run_id'],time.time(),'CUMULATIVE_REVIEW',json.dumps(decisions,sort_keys=True)))
        enqueue_run_tracking(store,row['run_id'],event_key_suffix='cumulative:'+digest(plan))
    return review
