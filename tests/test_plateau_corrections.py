"""Offline evidence/admission replays; artificial artifacts, no research execution."""
import copy
import gzip
import hashlib
import json
from pathlib import Path

import pytest

from orchestrator import controller, experiment_plan as execution
from orchestrator.model_registry import DECISION_GUIDANCE
from orchestrator.planning_contract import inspect_plan, PlanningValidationError
from test_model_registry import lab
from test_planning_contract import frozen_plan


def saved_learning(lab):
    store,_,_,_,add=lab
    rid=add();row=store.get_run(rid);folder=Path(row['artifact_dir'])
    run=json.loads((folder/'run_manifest.json').read_text())
    cfg=json.loads(row['config_json'])
    metadata={'code_sha256':cfg['model_sha256'],'model_sha256':run['checkpoint_sha256'],
        'training_audit':{'seed':3,'optimizer_updates':2,'source_exposures':4},
        'schedule_trace':{'names':['bce','brier','gradient_norm','update_norm','learning_rate','/private/path'],
            'deciles':[{'decile':i,'updates':1,'means':[.04/(i+1),.01,.3,.02,.001,999]} for i in range(10)],
            'loop_elapsed_seconds':900.004,'last_update':[.004,.001,.02,.023,.001],
            'applied_rates':[{'index':i,'applied_rate':.001,'path':'private-sentinel'} for i in range(300)]},
        'indexed_source_edit_digests':[{'source_paths':['private-sentinel']}],
        'config':{'private_path':'private-sentinel'}}
    path=folder/'checkpoint/checkpoint_manifest.json';path.write_text(json.dumps(metadata))
    receipt={'checkpoint_manifest_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
        'checkpoint_sha256':run['checkpoint_sha256'],'model_module_sha256':cfg['model_sha256'],
        'good_manifest_sha256':row['manifest_sha256'],'config_sha256':'f'*64}
    run.update({k:v for k,v in receipt.items() if k!='checkpoint_manifest_sha256'})
    (folder/'run_manifest.json').write_text(json.dumps(run))
    (folder/'training_receipt.json').write_text(json.dumps(receipt))
    return store,row,path,metadata


def test_authentic_bounded_curves_and_provenance_reach_context(lab):
    store,row,path,metadata=saved_learning(lab)
    before=path.read_bytes()
    observed=execution.investigation_observations(store,row,None)
    evidence=observed['training_trajectory']
    assert evidence['status']=='AVAILABLE'
    assert evidence['provenance']['learning_run_id']==row['run_id']
    assert evidence['provenance']['source_sha256']==metadata['code_sha256']
    assert evidence['provenance']['checkpoint_manifest_sha256']==hashlib.sha256(before).hexdigest()
    trace=evidence['summaries']['schedule_trace']
    assert trace['deciles'][0]['means']['bce']==.04
    assert trace['deciles'][-1]['means']['bce']==.004
    assert trace['loop_elapsed_seconds']==900.004
    assert len(trace['applied_rates'])==64 and trace['recorded_rate_samples']==300 and trace['truncated']
    assert evidence['summaries']['training_audit']['optimizer_updates']==2
    text=json.dumps(observed,allow_nan=False)
    assert 'private-sentinel' not in text and '/private/path' not in text
    assert 'No recorded loss/gradient' not in text and not observed['unavailable']
    assert path.read_bytes()==before
    context,files=execution.research_evidence(store,lab[3],requested=[row['run_id']])
    item=next(x for x in context if x['run_id']==row['run_id'])
    assert item['investigation_observations']['training_trajectory']==evidence
    exported=json.loads(next(p for k,p in files.items() if k==row['run_id']+'/evidence.json').read_text())
    assert exported['investigation_observations']['training_trajectory']==evidence
    assert all(p.suffix in {'.json','.py'} for p in files.values())


@pytest.mark.parametrize('defect',['hash','source','counts','oversize','symlink','compressed_symlink','ancestor'])
def test_bad_manifest_cannot_supply_trusted_curves(lab,tmp_path,defect):
    store,row,path,metadata=saved_learning(lab)
    if defect in {'source','counts'}:
        if defect=='source':metadata['code_sha256']='0'*64
        else:metadata['training_audit']['optimizer_updates']=999
        path.write_text(json.dumps(metadata))
        receipt=path.parent.parent/'training_receipt.json';r=json.loads(receipt.read_text())
        r['checkpoint_manifest_sha256']=hashlib.sha256(path.read_bytes()).hexdigest();receipt.write_text(json.dumps(r))
    elif defect=='hash':path.write_text(json.dumps(dict(metadata,schedule_trace={})))
    elif defect=='oversize':path.write_text(' '* (4*2**20+1))
    elif defect in {'symlink','compressed_symlink'}:
        outside=tmp_path/'outside';outside.write_text(json.dumps(metadata));path.unlink()
        (path if defect=='symlink' else Path(str(path)+'.gz')).symlink_to(outside)
    else:
        moved=path.parent.with_name('moved');path.parent.rename(moved);path.parent.symlink_to(moved)
    if defect in {'symlink','compressed_symlink','ancestor'}:
        with pytest.raises(ValueError,match='linked'):execution.training_trajectory_observations(store,row)
    else:
        result=execution.training_trajectory_observations(store,row)
        assert result['status']=='RECORDED_NOT_EXPORTED' and 'summaries' not in result


def test_retained_manifest_fallback_and_compressed_archive(lab):
    store,row,path,metadata=saved_learning(lab)
    archive=store.path.parent/'retained_models'/('e'*64);archive.mkdir(parents=True)
    raw=path.read_bytes();(archive/path.name).write_bytes(raw)
    cfg=json.loads(row['config_json'])
    payload={'retention_id':'e'*64,'reference':{'run_id':row['run_id'],
        'source_sha256':cfg['model_sha256'],'configuration_sha256':execution.digest(cfg),
        'checkpoint_manifest_sha256':hashlib.sha256(raw).hexdigest(),'checkpoint_sha256':metadata['model_sha256']}}
    with store.connect() as con:
        con.execute('INSERT INTO events(run_id,time,kind,payload_json) VALUES(?,0,?,?)',
                    (row['run_id'],'MODEL_RETAINED',json.dumps(payload)))
    path.unlink()
    result=execution.training_trajectory_observations(store,row)
    assert result['status']=='AVAILABLE'
    packed=Path(str(archive/path.name)+'.gz');packed.write_bytes(gzip.compress(raw));(archive/path.name).unlink()
    assert execution.training_trajectory_observations(store,row)==result


def test_archived_missing_unexported_and_unmeasured_are_distinct(lab):
    store,row,path,_=saved_learning(lab)
    path.unlink()
    assert execution.training_trajectory_observations(store,row)['status']=='MISSING'
    with store.connect() as con:
        con.execute('INSERT INTO settings(name,value) VALUES(?,?)',
            ('artifact_retention:'+row['run_id'],json.dumps({'status':'METRICS_ONLY','checkpoint_available':False})))
    assert execution.training_trajectory_observations(store,row)['status']=='ARCHIVED'
    path.write_text('{}')
    # Receipt does not authorize newly fabricated/reconstructed bytes.
    assert execution.training_trajectory_observations(store,row)['status']=='RECORDED_NOT_EXPORTED'
    receipt=path.parent.parent/'training_receipt.json';r=json.loads(receipt.read_text())
    r['checkpoint_manifest_sha256']=hashlib.sha256(path.read_bytes()).hexdigest();receipt.write_text(json.dumps(r))
    result=execution.training_trajectory_observations(store,row)
    assert result['status']=='NOT_RECORDED_IN_MANIFEST' and not result['summaries']


def test_frozen_observations_are_attributed_to_learning_run(lab):
    store,row,_,_=saved_learning(lab)
    cfg=json.loads(row['config_json']);frozen=copy.deepcopy(row)
    frozen['run_id']='frozen-diagnostic'
    frozen['config_json']=json.dumps({'frozen_baseline':{'run_id':row['run_id'],
        'source_sha256':cfg['model_sha256'],'configuration_sha256':execution.digest(cfg)}})
    result=execution.training_trajectory_observations(store,frozen)
    assert result['status']=='AVAILABLE'
    assert result['provenance']['observation_run_id']=='frozen-diagnostic'
    assert result['provenance']['learning_run_id']==row['run_id']


def test_run_without_artifacts_does_not_block_research_context(lab):
    store,row,_,_=saved_learning(lab)
    row=dict(row,artifact_dir='')
    observed=execution.investigation_observations(store,row,None)
    assert observed['training_trajectory']['status']=='MISSING'
    assert observed['training_and_efficiency']['protocol/optimizer_updates']==2


SPATIAL_PLANS=(
    ('dense_spatial_only_real_transfer_v2','reflection_gaussian5_sigma2_single_pass'),
    ('dense_spatial_loader_transfer_completion_v3','spatial_gaussian5_sigma2'),
    ('dense_spatial_production_completion_v4','spatial_gaussian5_sigma2'),
    ('dense_spatial_candidate_loader_completion_v5','spatial_gaussian5_sigma2'))


@pytest.mark.parametrize('hypothesis,readout',SPATIAL_PLANS)
def test_replay_spatial_loader_rejected_before_any_execution_or_repair(lab,monkeypatch,tmp_path,hypothesis,readout):
    p,store,repo,ref=frozen_plan(lab)
    p.update(plan_id=hypothesis+'_plan',hypothesis_id=hypothesis)
    dependent=p['arms'][1]
    dependent.update(execution='frozen',source_arm_id=p['arms'][0]['arm_id'],
        inference=dict(p['arms'][0]['inference'],probability_readout=readout))
    monkeypatch.setattr(controller,'REPO',repo)
    monkeypatch.setattr(controller,'run_worker_once',lambda *a,**k:pytest.fail('must reject before worker'))
    monkeypatch.setattr(controller,'implement_proposal',lambda *a,**k:pytest.fail('immutable loader cannot be repaired by Implementer'))
    monkeypatch.setattr(controller,'budgeted_invoke',lambda *a,**k:pytest.fail('offline rejection needs no agent'))
    before=copy.deepcopy(p)
    report=inspect_plan(p,store,repo)
    issue=next(e for e in report['errors'] if e['code']=='UNSUPPORTED_FROZEN_INFERENCE')
    assert issue['source_sha256']==ref['source_sha256']
    assert 'immutable historical load()' in issue['message'] and 'distinct-source wrapper' in issue['message']
    campaigns,cid=lab[1:3]
    for _ in range(2):
        with pytest.raises(PlanningValidationError,match='UNSUPPORTED_FROZEN_INFERENCE'):
            execution.execute_plan(store,campaigns,cid,tmp_path,p)
        # Also cover recovery of an older publication before it reaches execution.
        from orchestrator.autonomy import prepare_plan_candidate
        with pytest.raises(PlanningValidationError,match='UNSUPPORTED_FROZEN_INFERENCE'):
            prepare_plan_candidate(store,campaigns,cid,tmp_path,p,{})
    assert not campaigns.runs(cid) and not execution.plan_history(campaigns,cid)
    assert p==before
    assert not any(e['kind']=='REPAIR_REQUESTED' for e in campaigns.events(cid))


def test_transitive_historical_loader_inheritance_and_supported_diagnostics(lab):
    p,store,repo,_=frozen_plan(lab)
    dependent=p['arms'][1]
    dependent.update(execution='frozen',source_arm_id=p['arms'][0]['arm_id'],
                     inference=copy.deepcopy(p['arms'][0]['inference']))
    assert inspect_plan(p,store,repo)['valid']
    third=copy.deepcopy(dependent);third.update(arm_id='third',source_arm_id=dependent['arm_id'],inference={'unsupported':True})
    p['arms'].append(third);p['resource_budget']['max_jobs']=9
    assert any(e['code']=='UNSUPPORTED_FROZEN_INFERENCE' and e['arm']=='third' for e in inspect_plan(p,store,repo)['errors'])


def test_plateau_guidance_preserves_open_science_and_separate_outcomes():
    for phrase in ('normal images','implementation convenience','previous negative',
                   'relationship/compatibility','spatial detail','training-seed uncertainty',
                   'image-source bootstrap','fresh matched training seeds','trusted initialization',
                   'repeatedly misleading proxy','not proof of real localization',
                   'measured mechanism effect','logical localization effect','predeclared acceptance',
                   'research-incumbent selection','independent scientific confirmation',
                   'not established causes','fixed experiment queue','exploratory screens remain permitted',
                   'fixed 60/20/10/10 ranking'):
        assert phrase in DECISION_GUIDANCE
    for role in ('researcher','critic'):
        text=(Path(__file__).parents[1]/'agents'/f'{role}.md').read_text()
        assert 'training_trajectory' in text and 'immutable' in text
        assert 'overall acceptance' in text and 'scientific confirmation' in text
