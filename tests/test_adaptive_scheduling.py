"""Production plan/queue/recovery paths; CPU receipts, no agents or inference."""
import copy
import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from orchestrator import controller, development_feedback, model_registry
from orchestrator.adaptive_experiments import PRIMARY, SAFEGUARDS
from orchestrator.campaign_config import remaining_plan_work
from orchestrator.experiment_plan import execute_plan, digest, register_plan, review_plan, validate_plan
from test_experiment_plan import laboratory
from test_required_training import plan3


def adaptive_plan(seeds=(3, 17, 29)):
    plan = plan3()
    plan.update(schema_version='4.0', seeds=list(seeds), baseline_reuse='fresh_required',
        confirmation_requirements={'normal_images':47, 'max_additional_false_positives':0,
            'paired_controls':['initial_state','optimizer','input:0'],
            'uncertainty':'Seed variation and source intervals are separate; development selection disclosed.'},
        adaptive_continuation={
            'initial_seed_count':1,
            'minimum_evidence':'All arms for the initial seed, complete training and verified input/state receipts.',
            'negative_evidence':'Large joint logical losses with verified controls and no decision-changing mechanism uncertainty justify closure.',
            'promising_or_informative':'Joint matched localization gains or a specified mechanism uncertainty may justify another seed despite incumbent deficit.',
            'uncertainties_worth_resolving':'Resolve seed reversals or localization/structural trade-offs only when expected information warrants full group cost.',
            'safeguards':'Inspect literal normal counts, structural localization, CPU cost and task evidence; no promotion or single-seed confirmation.'})
    plan['evaluation']['real_development_feedback']=True
    plan['required_measurements'] += [{'source':'real','key':key} for key in PRIMARY+SAFEGUARDS]
    plan['arms'][0]['inference']={}
    plan['arms'][1]['inference']={}
    return plan


@pytest.fixture
def adaptive_lab(laboratory, monkeypatch):
    store,c,cid,runtime,repo,calls,_=laboratory
    source=repo/'candidates/fixture/model.py'
    source.write_text("TRAINING_PROTOCOL='elapsed-training-loop-v1'\n"+source.read_text())
    schema=Path(__file__).resolve().parents[1]/'schemas/continuation_review.schema.json'
    (repo/'schemas').mkdir()
    (repo/'schemas/continuation_review.schema.json').write_bytes(schema.read_bytes())
    subprocess.run(['git','-C',str(repo),'add','.'],check=True)
    subprocess.run(['git','-C',str(repo),'-c','user.name=Fixture','-c','user.email=f@localhost','commit','-qm','loop fixture'],check=True)
    cfg=json.loads(c.get(cid)['config_json']);cfg['research']['real_development_feedback']=True
    with store.connect() as con:
        con.execute('UPDATE campaigns SET config_json=? WHERE id=?',(json.dumps(cfg),cid))
    evaluations=[];reviews=[];effects={};outcomes=[];checkpoints={}

    def worker(*args,**kwargs):
        rid=kwargs['expected_run_id'];row=store.get_run(rid);cfg=json.loads(row['config_json'])
        calls.append(cfg);store.transition(rid,'RUNNING')
        root=runtime/'jobs'/rid;cp=root/'checkpoint';cp.mkdir(parents=True)
        frozen=cfg['execution_kind']=='frozen'
        if frozen:
            origin=Path(store.get_run(cfg['frozen_baseline']['run_id'])['artifact_dir'])/'checkpoint'
            for name in ['model.pt','checkpoint_manifest.json']:(cp/name).write_bytes((origin/name).read_bytes())
        else:
            (cp/'model.pt').write_bytes(b'cpu fixture weights');(cp/'checkpoint_manifest.json').write_text('{}')
        m={'normal/image_false_positives':0,'normal/threshold':.95,'diagnostic/fixture_check/mean_score':1.,
           'protocol/seed':cfg['seed'],'protocol/optimizer_updates':0 if frozen else 2,
           'protocol/source_exposures':0 if frozen else 4}
        manifest={'checkpoint_sha256':hashlib.sha256((cp/'model.pt').read_bytes()).hexdigest()}
        if not frozen:
            m.update({'training/duration_seconds':900.,'training/loop_elapsed_seconds':900.,
                      'training/target_reached':1,'training/timing_verified':1})
            raw=hashlib.sha256(str(cfg['seed']).encode()).digest()*2
            (root/'paired_input_0.sha256').write_bytes(raw)
            observed={'initial_state':hashlib.sha256(str(cfg['seed']).encode()).hexdigest(),
                      'optimizer':'b'*64,'input:0':{'file':'paired_input_0.sha256',
                         'sha256':hashlib.sha256(raw).hexdigest(),'updates':2}}
            timing={'status':'COMPLETED','verified':True,'completion_policy':'elapsed-training-loop-v1',
                'duration_seconds':900.,'completed_steps':2,'source_exposures':4,
                'paired_controls':{'version':'trusted-prepared-controls-v1','observed':observed}}
            (root/'training_timing.json').write_text(json.dumps(timing))
            manifest['artifact_hashes']={name:hashlib.sha256((root/name).read_bytes()).hexdigest()
                for name in ['training_timing.json','paired_input_0.sha256']}
            receipt={'version':'completed-learning-v1','phase':'diagnostics_ready',
                'config_sha256':hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest(),
                'model_module_sha256':cfg['model_sha256'],'good_manifest_sha256':row['manifest_sha256'],
                'training_timing':timing,'training_audit':{'seed':cfg['seed'],'optimizer_updates':2,
                    'observed_optimizer_step_calls':2,'source_exposures':4},
                'checkpoint_sha256':manifest['checkpoint_sha256'],
                'checkpoint_manifest_sha256':hashlib.sha256((cp/'checkpoint_manifest.json').read_bytes()).hexdigest()}
            (root/'training_receipt.json').write_text(json.dumps(receipt))
        (root/'run_manifest.json').write_text(json.dumps(manifest))
        store.set_run_result(rid,m,gpu_seconds=0 if frozen else 900,artifact_dir=str(root))
        store.transition(rid,'COMPLETED')
        return {'run_id':rid,'status':'COMPLETED'}

    def evaluate(runtime,store,rid,**kwargs):
        evaluations.append(rid);row=store.get_run(rid);cfg=json.loads(row['config_json'])
        effect=effects.get((cfg['plan_arm'],cfg['seed']),0.)
        # These fixture scores are deliberately below the historical incumbent.
        metrics={PRIMARY[0]:.6+effect,PRIMARY[1]:.5+effect,SAFEGUARDS[0]:1,
            SAFEGUARDS[1]:47,SAFEGUARDS[2]:.65,SAFEGUARDS[3]:53.}
        summary={'metrics':metrics,'evaluation_id':rid,'split_id':'fixture-development',
                 'evaluator_version':'development-v2.0','checkpoint_unchanged':True,
                 'checkpoint_sha256':hashlib.sha256((Path(row['artifact_dir'])/'checkpoint/model.pt').read_bytes()).hexdigest()}
        development_feedback.record_summary(store,rid,summary)
        return summary

    def critic(*args,**kwargs):
        reviews.append((len(calls),len(evaluations),args[4]))
        outcome,more=outcomes.pop(0)
        return {'response':{'plan_id':json.JSONDecoder().raw_decode(args[4][args[4].index('{"plan":'):])[0]['plan']['plan_id'],
            'outcome':outcome,'schedule_next_seed':more,
            'reason':'Recorded matched effect and safeguards support this bounded scientific allocation decision.',
            'criterion_applied':{'STOP_UNPROMISING':'negative_evidence','CONTINUE':'promising_or_informative',
                                 'INCONCLUSIVE':'uncertainties_worth_resolving'}[outcome],
            'information_gain_and_cost':'Another complete seed group costs 1800 loop seconds plus evaluation and review.'}}

    monkeypatch.setattr(controller,'run_worker_once',worker)
    monkeypatch.setattr(development_feedback,'evaluate_run',evaluate)
    monkeypatch.setattr(controller,'_budgeted_invoke_once',critic)
    return dict(store=store,c=c,cid=cid,runtime=runtime,repo=repo,calls=calls,evaluations=evaluations,
                reviews=reviews,effects=effects,outcomes=outcomes,worker=worker,checkpoints=checkpoints)


def run(lab,plan):
    return execute_plan(lab['store'],lab['c'],lab['cid'],lab['runtime'],plan)


def test_initial_controlled_pair_precedes_review_and_negative_stops_optional_jobs(adaptive_lab):
    lab=adaptive_lab;plan=adaptive_plan();before=copy.deepcopy(plan)
    lab['effects'][('intervention',3)]=-.25;lab['outcomes'].append(('STOP_UNPROMISING',False))
    result=run(lab,plan)
    assert [(v['plan_arm'],v['seed']) for v in lab['calls']]==[('control',3),('intervention',3)]
    assert lab['reviews'][0][:2]==(2,2)
    assert result['status']=='ADAPTIVELY_STOPPED' and result['recorded_jobs']==2 and result['expected_jobs']==6
    assert result['comparison_controls']['paired_control_verification']['status']=='VERIFIED'
    assert len([c for c in result['cells'] if c['status']=='CANCELLED_UNSTARTED'])==4
    assert not result['scientific_eligibility']['promotion_eligible']
    assert all(not s['complete_seed_coverage'] for s in result['paired_training_seed_summary'])
    assert plan==before
    assert run(lab,plan)==result and len(lab['calls'])==2
    registered=next(json.loads(e['payload_json'])['plan'] for e in lab['c'].events(lab['cid']) if e['kind']=='EXPERIMENT_PLAN_REGISTERED')
    assert registered==before


def test_promising_relative_effect_below_incumbent_continues_in_order(adaptive_lab):
    lab=adaptive_lab;plan=adaptive_plan()
    lab['effects'].update({('intervention',3):.04,('intervention',17):.03})
    lab['outcomes'][:]=[('CONTINUE',True),('CONTINUE',True)]
    result=run(lab,plan)
    assert result['status']=='COMPLETE_CONTROLLED',result['problems']
    assert [(v['plan_arm'],v['seed']) for v in lab['calls']]==[(a,s) for s in plan['seeds'] for a in ('control','intervention')]
    assert [r[:2] for r in lab['reviews']]==[(2,2),(4,4)]
    assert max(c['measurements']['real:'+PRIMARY[0]] for c in result['cells'])<.812396
    assert not result['scientific_eligibility']['promotion_eligible']


@pytest.mark.parametrize('more',[True,False])
def test_inconclusive_is_explicit_and_not_automatic(adaptive_lab,more):
    lab=adaptive_lab;lab['outcomes'][:]=[('INCONCLUSIVE',more),('INCONCLUSIVE',False)]
    result=run(lab,adaptive_plan())
    assert len(lab['calls'])==(4 if more else 2)
    assert result['status']=='ADAPTIVELY_STOPPED'
    assert result['adaptive_continuation']['outcome']=='INCONCLUSIVE'


def test_initial_evidence_can_require_multiple_seeds_and_three_arms(adaptive_lab):
    lab=adaptive_lab;plan=adaptive_plan();plan['adaptive_continuation']['initial_seed_count']=2
    plan['arms'].append(dict(plan['arms'][1],arm_id='shortcut',difference='Equally computed shortcut task control'))
    lab['outcomes'][:]=[('STOP_UNPROMISING',False)]
    result=run(lab,plan)
    assert len(lab['calls'])==6 and lab['reviews'][0][:2]==(6,6)
    assert result['status']=='ADAPTIVELY_STOPPED'


def test_decision_and_completed_jobs_survive_process_interruption(adaptive_lab,monkeypatch):
    lab=adaptive_lab;plan=adaptive_plan();lab['outcomes'][:]=[('CONTINUE',True),('STOP_UNPROMISING',False)]
    original=lab['c'].event
    class Crash(BaseException):pass
    def event(cid,kind,**payload):
        value=original(cid,kind,**payload)
        if kind=='EXPERIMENT_CONTINUATION':raise Crash()
        return value
    monkeypatch.setattr(lab['c'],'event',event)
    with pytest.raises(Crash):run(lab,plan)
    assert len(lab['calls'])==2
    monkeypatch.setattr(lab['c'],'event',original)
    result=run(lab,plan)
    assert len(lab['calls'])==4 and len(lab['reviews'])==2
    assert result['status']=='ADAPTIVELY_STOPPED'


def test_stopping_rules_are_immutable_and_cannot_confirm(adaptive_lab,monkeypatch):
    lab=adaptive_lab;plan=adaptive_plan();register_plan(lab['store'],lab['c'],lab['cid'],plan)
    changed=copy.deepcopy(plan);changed['adaptive_continuation']['negative_evidence']='Altered criteria after seeing the first outcome.'
    with pytest.raises(ValueError,match='immutable'):register_plan(lab['store'],lab['c'],lab['cid'],changed)
    changed=copy.deepcopy(plan);changed['confirmation']=True
    with pytest.raises(ValueError,match='confirmation'):validate_plan(changed)
    lab['outcomes'].append(('STOP_UNPROMISING',False));result=run(lab,plan)
    def invalid(*a,**k):
        return {'response':{'plan_id':plan['plan_id'],'comparison_status':'ADAPTIVELY_STOPPED',
            'hypothesis_outcome':'supported','recommended_next_action':'promote_for_review','causal_claim':False}}
    monkeypatch.setattr(controller,'_budgeted_invoke_once',invalid)
    with pytest.raises(ValueError):review_plan(lab['store'],lab['c'],lab['cid'],plan,result)


def test_admission_and_throughput_reserve_only_authorized_stage(adaptive_lab):
    lab=adaptive_lab;plan=adaptive_plan();lab['outcomes'].append(('STOP_UNPROMISING',False))
    run(lab,plan)
    admission=next(json.loads(e['payload_json'])['estimate'] for e in lab['c'].events(lab['cid']) if e['kind']=='TRAINING_TARGET_ADMISSION')
    assert admission['training_seconds_per_model']==900
    assert admission['required_seconds']==2*(900+60+180)+90
    assert remaining_plan_work(lab['store'],lab['calls'][0])=={'jobs':0,'newly_trained':0}
    assert all(c['training_budget_seconds']==900 for c in lab['calls'])


@pytest.mark.parametrize('defect',[None,'objective','source','receipt','input','duration','data','retired','fresh'])
def test_exact_retained_baseline_reuse_or_fresh_training(adaptive_lab,monkeypatch,defect):
    lab=adaptive_lab;first=adaptive_plan((3,17));first['adaptive_continuation']=None
    run(lab,first)
    origin=next(r for r in lab['c'].runs(lab['cid']) if json.loads(r['config_json'])['plan_arm']=='control' and json.loads(r['config_json'])['seed']==3)
    before=copy.deepcopy(lab['store'].get_run(origin['run_id']))
    # The registry boundary is a CPU fixture; checkpoint/config/training/control
    # authentication below it remains the production implementation.
    archive=Path(origin['artifact_dir'])
    model={'run_id':origin['run_id'],'archive':str(archive),
           'hashes':{'checkpoint/model.pt':hashlib.sha256((archive/'checkpoint/model.pt').read_bytes()).hexdigest()}}
    monkeypatch.setattr(model_registry,'retained',lambda store:{'fixture':model})
    plan=adaptive_plan((3,17));plan['plan_id']='reuse_comparison';plan['baseline_reuse']='verified_equivalent'
    if defect=='objective':plan['training']['objective']='different objective'
    elif defect=='source':
        source=lab['repo']/'candidates/fixture/model.py';source.write_text(source.read_text()+'\n# changed training implementation\n')
    elif defect=='receipt':(Path(origin['artifact_dir'])/'training_receipt.json').unlink()
    elif defect=='input':(Path(origin['artifact_dir'])/'paired_input_0.sha256').unlink()
    elif defect=='duration':
        cfg=json.loads(lab['c'].get(lab['cid'])['config_json']);cfg['limits']['training_minutes_per_experiment']=16
        with lab['store'].connect() as con:con.execute('UPDATE campaigns SET config_json=? WHERE id=?',(json.dumps(cfg),lab['cid']))
    elif defect=='data':
        path=lab['runtime']/'good_manifest.json';data=json.loads(path.read_text());data['images'].reverse();path.write_text(json.dumps(data))
    elif defect=='retired':
        with lab['store'].connect() as con:con.execute('INSERT INTO settings(name,value) VALUES(?,?)',('artifact_retention:'+origin['run_id'],json.dumps({'status':'RETIRED'})))
    elif defect=='fresh':plan['baseline_reuse']='fresh_required'
    lab['calls'].clear();lab['outcomes'].append(('INCONCLUSIVE',False))
    result=run(lab,plan)
    assert len(lab['calls'])==2
    assert lab['calls'][0]['execution_kind']==('frozen' if defect is None else 'train')
    if defect is None:
        cell=next(v for v in result['cells'] if v['arm']=='control' and v.get('run_id'))
        assert cell['reused_baseline']['training_run_id']==origin['run_id']
        assert cell['reused_baseline']['new_optimizer_updates']==0
        assert cell['evaluation_reference']['evaluation_id']==cell['run_id']
        assert cell['optimizer_updates']==2
        assert result['comparison_controls']['paired_control_verification']['status']=='VERIFIED'
        assert lab['calls'][0]['frozen_baseline']['run_id']==origin['run_id']
    assert lab['store'].get_run(origin['run_id'])==before


def test_controller_can_move_to_next_hypothesis_after_stop(adaptive_lab,monkeypatch):
    from orchestrator import autonomy
    lab=adaptive_lab;plan=adaptive_plan();lab['outcomes'].append(('STOP_UNPROMISING',False))
    run(lab,plan)
    # Finish review through production run_cycle. Then a following cycle reaches
    # proposal selection rather than reopening the canceled cells.
    def critic(*a,**kw):
        return {'response':{'plan_id':plan['plan_id'],'comparison_status':'ADAPTIVELY_STOPPED',
            'hypothesis_outcome':'inconclusive','recommended_next_action':'investigate',
            'objective_measured_results':'Stopped exploratory branch; not a confirmed negative.',
            'suggested_falsification':'Redirect to a distinct mechanism after closing this branch.',
            'causal_claim':False}}
    monkeypatch.setattr(controller,'_budgeted_invoke_once',critic)
    monkeypatch.setattr(model_registry,'consider_comparison',lambda *a,**k:[])
    cfg=json.loads(lab['c'].get(lab['cid'])['config_json'])
    autonomy.run_cycle(lab['store'],lab['c'],lab['cid'],lab['runtime'])
    assert any(e['kind']=='CRITIQUE' for e in lab['c'].events(lab['cid']))
    class ReachedNextProposal(BaseException):pass
    def proposals(*a,**k):raise ReachedNextProposal()
    monkeypatch.setattr(controller,'add_research_proposals',proposals)
    with pytest.raises(ReachedNextProposal):autonomy.run_cycle(lab['store'],lab['c'],lab['cid'],lab['runtime'])
    assert len(lab['calls'])==2


REPLAY_CASES = [
    ('dense_input_adversarial_risk_control_v1_plan','CONTINUE',True),
    ('dense_coordinate_aligned_foreign_copy_ablation_v1_plan','STOP_UNPROMISING',False),
    ('dense_normal_cross_region_matching_auxiliary_v1_plan','STOP_UNPROMISING',False),
    ('dense_mean4_alarm_stability_replication_v4_plan','INCONCLUSIVE',True),
    ('dense_native_detail_resolution_control_v1_plan','STOP_UNPROMISING',False),
    ('dense_disconnected_mask_coverage_learning_v1_plan','STOP_UNPROMISING',False),
    ('dense_gradient_accumulation_packed_comparison_v2_plan','CONTINUE',True),
    ('dense_unchanged_exterior_counterfactual_consistency_v1_plan','STOP_UNPROMISING',False),
]


@pytest.mark.parametrize('plan_id,outcome,more',REPLAY_CASES)
def test_recorded_campaign_endpoint_replay_through_controller(adaptive_lab,monkeypatch,plan_id,outcome,more):
    """Counterfactual allocation, not a rerun of original models or agent judgment.

    Original endpoints/criteria/conclusions are immutable fixture evidence. CPU
    fixture receipts verify the scheduler path, not original artifact equivalence.
    Explicit scripted choices test the documented scientific decision scenarios.
    """
    lab=adaptive_lab
    path=Path(__file__).parent/'fixtures/adaptive_campaign_evidence.json'
    evidence=json.loads(path.read_text());before=path.read_bytes()
    historical=next(p for c in evidence['campaigns'] for p in c['plans'] if p['plan_id']==plan_id)
    assert historical['paired_controls']=='VERIFIED'
    plan=adaptive_plan(historical['seeds']);template=plan['arms'][0]
    names=list(dict.fromkeys(c['arm'] for c in historical['cells']))
    plan['arms']=[dict(template,arm_id=name,difference='CPU replay arm '+name) for name in names]
    plan['baseline_arm_id']=historical['baseline_arm_id']
    plan['completion_criteria']=historical['completion_criteria']
    recorded={(c['arm'],c['seed']):c['real_metrics'] for c in historical['cells']}
    def evaluate(runtime,store,rid,**kwargs):
        lab['evaluations'].append(rid);row=store.get_run(rid);cfg=json.loads(row['config_json'])
        summary={'metrics':recorded[cfg['plan_arm'],cfg['seed']], 'evaluation_id':rid,
                 'checkpoint_unchanged':True,'split_id':'fixture-replayed-aggregates'}
        development_feedback.record_summary(store,rid,summary)
        return summary
    monkeypatch.setattr(development_feedback,'evaluate_run',evaluate)
    lab['outcomes'][:]=[(outcome,more)]*(len(plan['seeds'])-1)
    result=run(lab,plan)
    expected=len(plan['arms'])*(len(plan['seeds']) if more else 1)
    assert len(lab['calls'])==expected
    assert result['status']==('COMPLETE_CONTROLLED' if more else 'ADAPTIVELY_STOPPED')
    for cell in result['cells']:
        if cell.get('run_id'):
            assert cell['measurements']['real:'+PRIMARY[0]]==recorded[cell['arm'],cell['seed']][PRIMARY[0]]
    assert path.read_bytes()==before


def test_optional_seed_cannot_bypass_controller_admission(adaptive_lab):
    lab=adaptive_lab;plan=adaptive_plan();register_plan(lab['store'],lab['c'],lab['cid'],plan)
    with pytest.raises(ValueError,match='continuation'):
        controller.queue_candidate(lab['store'],'fixture','fixture','juice_bottle','pilot','cuda',
            lab['runtime']/'good_manifest.json',personal_mode_authorized=True,campaign_id=lab['cid'],
            effective_config={'plan_sha256':digest(plan),'plan_contract_version':'experiment-plan-v4.0','seed':17})
    assert not lab['store'].list_runs()


def test_missing_controls_cannot_be_certified_as_negative(adaptive_lab,monkeypatch):
    lab=adaptive_lab;worker=lab['worker']
    def corrupt(*a,**kw):
        value=worker(*a,**kw)
        (lab['runtime']/'jobs'/value['run_id']/'paired_input_0.sha256').unlink()
        return value
    monkeypatch.setattr(controller,'run_worker_once',corrupt)
    lab['outcomes'][:]=[('STOP_UNPROMISING',False),('INCONCLUSIVE',False)]
    result=run(lab,adaptive_plan())
    assert len(lab['reviews'])==2 and len(lab['calls'])==2
    assert result['adaptive_continuation']['outcome']=='INCONCLUSIVE'


def test_continuation_uses_original_budgeted_agent_path(adaptive_lab,monkeypatch):
    import importlib.util
    from orchestrator import experiment_plan
    lab=adaptive_lab;plan=adaptive_plan()
    # Restore the real budgeted invocation with only its external provider mocked.
    spec=importlib.util.spec_from_file_location('budgeted_fixture_controller',Path(experiment_plan.REPO)/'orchestrator/controller.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    monkeypatch.setattr(controller,'_budgeted_invoke_once',module._budgeted_invoke_once)
    monkeypatch.setattr(model_registry,'initialize',lambda *a:None)
    monkeypatch.setattr(model_registry,'recover_comparisons',lambda *a:None)
    monkeypatch.setattr(model_registry,'scientific_memory',lambda *a:{'cohorts':[]})
    monkeypatch.setattr(experiment_plan,'research_evidence',lambda *a:([],{}))
    response={'plan_id':plan['plan_id'],'outcome':'STOP_UNPROMISING','schedule_next_seed':False,
        'reason':'Valid large joint losses justify stopping optional seeds under the predeclared framework.',
        'criterion_applied':'negative_evidence','information_gain_and_cost':'No further decision-changing question warrants the next complete seed group.'}
    monkeypatch.setattr(module,'invoke',lambda *a,**kw:{'response':response})
    result=run(lab,plan)
    assert result['status']=='ADAPTIVELY_STOPPED'
    assert lab['c'].get(lab['cid'])['codex_calls']==1
    assert len([e for e in lab['c'].events(lab['cid']) if e['kind']=='CODEX_CALL_ADMITTED'])==1


def test_crash_before_feedback_does_not_duplicate_completed_learning(adaptive_lab,monkeypatch):
    lab=adaptive_lab;plan=adaptive_plan();original=development_feedback.evaluate_run
    class Crash(BaseException):pass
    monkeypatch.setattr(development_feedback,'evaluate_run',lambda *a,**k:(_ for _ in ()).throw(Crash()))
    with pytest.raises(Crash):run(lab,plan)
    assert len(lab['calls'])==1 and not lab['evaluations']
    monkeypatch.setattr(development_feedback,'evaluate_run',original)
    lab['outcomes'][:]=[('STOP_UNPROMISING',False)]
    result=run(lab,plan)
    assert result['status']=='ADAPTIVELY_STOPPED' and len(lab['calls'])==2 and len(lab['evaluations'])==2


def test_agent_budget_exhaustion_admits_no_optional_models(adaptive_lab,monkeypatch):
    from orchestrator.budgets import CodexBudgetExhausted
    lab=adaptive_lab
    def denied(*a,**kw):raise CodexBudgetExhausted('fixture campaign call limit reached')
    monkeypatch.setattr(controller,'_budgeted_invoke_once',denied)
    with pytest.raises(CodexBudgetExhausted):run(lab,adaptive_plan())
    assert len(lab['calls'])==2
    result=next(json.loads(e['payload_json'])['result'] for e in lab['c'].events(lab['cid']) if e['kind']=='EXPERIMENT_PLAN_RESULT')
    assert result['status']=='INCOMPLETE' and not result['scientific_eligibility']['promotion_eligible']


def test_stopped_comparison_reporting_and_retention_remain_distinct(adaptive_lab):
    from dashboard.research_data import comparison_records, campaign_runs, campaign_stats
    from orchestrator.rolling_retention import selection
    lab=adaptive_lab;lab['outcomes'][:]=[('STOP_UNPROMISING',False)]
    run(lab,adaptive_plan())
    records=comparison_records(lab['cid'])
    assert records[0]['status']=='Stopped early'
    assert records[0]['completed']==2 and records[0]['expected']==6
    campaign=lab['c'].get(lab['cid'])
    campaign['config']=json.loads(campaign['config_json'])
    stats=campaign_stats(campaign,campaign_runs(lab['cid']),records)
    assert stats['complete']==0 and stats['stopped']==1 and stats['trained']==2
    retention=selection(lab['store'])
    assert len(retention['selected'])<=9
    assert not set(r['run_id'] for r in lab['c'].runs(lab['cid'])) & set(retention['protected'])


def test_automatic_atlas_publishes_before_critic_and_reuses_report_on_retry(adaptive_lab, monkeypatch):
    from orchestrator import automatic_atlas
    from orchestrator.failure_atlas_registry import REPORT_EVENT
    from test_failure_atlas_registry import recorded_report

    lab = adaptive_lab
    store = lab['store']
    old_run, new_run = [store.create_run('fixture', 'fixture', 'juice_bottle') for _ in range(2)]
    cohort = 'e' * 64
    key = model_registry.RESEARCH_PREFIX + cohort

    def head(run_id, revision, retention_id):
        with store.connect() as db:
            model_registry.event(db, 'MODEL_RETAINED', {'retention_id': retention_id}, run_id)
            db.execute('INSERT OR REPLACE INTO settings(name,value) VALUES(?,?)', (key, json.dumps({
                'retention_id': retention_id, 'revision': revision, 'category': 'juice_bottle',
            })))

    head(old_run, 1, 'a' * 64)
    score = development_feedback.record_summary

    def scoring_finished(store, run_id, summary):
        summary.update(status='COMPLETE_COMPATIBLE_DEVELOPMENT',
                       evaluation_id=hashlib.sha256(run_id.encode()).hexdigest()[:24])
        score(store, run_id, summary)
        if len(lab['evaluations']) == 1:
            head(new_run, 2, 'b' * 64)

    compared = []

    def measured(runtime, store, run_id, summary, pin, seconds, cancel):
        assert development_feedback.latest_summary(store, run_id)['evaluation_id'] == summary['evaluation_id']
        baseline = pin['heads'][cohort]
        compared.append((baseline['run_id'], run_id))
        report = recorded_report()
        report['models'][0]['run_id'] = baseline['run_id']
        report['models'][1]['run_id'] = run_id
        report['models'][1]['evaluation_id'] = summary['evaluation_id']
        report['incumbent_revision'] = baseline['revision']
        return report, []

    review = controller._budgeted_invoke_once

    def check_before_critic(*args, **kwargs):
        receipts = automatic_atlas.recent_comparisons(store)
        assert len(receipts) == 2 and all(row['status'] == 'COMPLETE' for row in receipts)
        return review(*args, **kwargs)

    monkeypatch.setattr(development_feedback, 'record_summary', scoring_finished)
    monkeypatch.setattr(automatic_atlas, '_comparison', measured)
    monkeypatch.setattr(controller, '_budgeted_invoke_once', check_before_critic)
    lab['outcomes'].append(('STOP_UNPROMISING', False))
    plan = adaptive_plan()
    assert run(lab, plan)['status'] == 'ADAPTIVELY_STOPPED'
    assert [baseline for baseline, _ in compared] == [old_run, new_run]
    assert len(model_registry.records(store, REPORT_EVENT)) == 2
    assert run(lab, plan)['status'] == 'ADAPTIVELY_STOPPED'
    assert len(compared) == 2 and len(model_registry.records(store, REPORT_EVENT)) == 2
