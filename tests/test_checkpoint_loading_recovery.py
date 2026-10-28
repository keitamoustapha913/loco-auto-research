"""Maintenance regressions: deterministic CPU fixtures, never real anomaly data."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
from PIL import Image
import pytest

from orchestrator.controller_errors import CandidateExecutionError, candidate_subprocess_failure
from orchestrator.experiment_runner import restricted_checkpoint_preflight

REPO=Path(__file__).resolve().parents[1]
REPAIRED=REPO/'candidates/dense_quadrant_group_statistics_loader_v2/model.py'
ORIGINAL_HASH='0514aeda3d1f0f6e3fcc4c9dfc7550d12925f56a6f974c4af1ba12e5f85b5c45'
ORIGINAL_LOAD="""    trace_path=path.parent / 'schedule_trace.json'
    if (not trace_path.is_file() or hashlib.sha256(trace_path.read_bytes()).hexdigest()!=metadata.get('trace_artifact_sha256')
        or json.loads(trace_path.read_text())!=metadata.get('schedule_trace')):
        raise ValueError('authentic trace artifact missing or mismatched')
"""


def historical_source():
    s=REPAIRED.read_text()
    a=s.index('    # Packaging-only revision:',s.index('def load('))
    b=s.index('    net = Localizer',a)
    old=s[:a]+ORIGINAL_LOAD+s[b:]
    assert hashlib.sha256(old.encode()).hexdigest()==ORIGINAL_HASH
    return old


def module(path):
    s=importlib.util.spec_from_file_location('technical_fixture',path)
    m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
    return m


def checkpoint(path):
    import torch
    m=module(REPAIRED);torch.manual_seed(2707)
    path.mkdir(parents=True)
    torch.save(m.Localizer().state_dict(),path/'model.pt')
    trace={'names':['bce'],'deciles':[{'updates':2,'means':[.75]}], 'loop_elapsed_seconds':.01}
    encoded=json.dumps(trace,sort_keys=True).encode()
    (path/'schedule_trace.json').write_bytes(encoded)
    meta=dict(architecture='dense_quadrant_group_statistics_learning_v1',normalization_mode='groupnorm',
              spatial_statistics_tiles=1,model_sha256=hashlib.sha256((path/'model.pt').read_bytes()).hexdigest(),
              schedule_trace=trace,trace_artifact_sha256=hashlib.sha256(encoded).hexdigest(),trace_artifact_verified=True)
    (path/'checkpoint_manifest.json').write_text(json.dumps(meta))
    return meta


def test_authenticated_embedded_trace_exact_prediction_equivalence(tmp_path):
    import torch
    torch.set_num_threads(2)
    old=tmp_path/'original.py';old.write_text(historical_source())
    cp=tmp_path/'checkpoint';checkpoint(cp)
    original=module(old).load(cp/'checkpoint_manifest.json')
    before={p.name:p.read_bytes() for p in cp.iterdir()}
    (cp/'schedule_trace.json').unlink()
    fixed=module(REPAIRED).load(cp/'checkpoint_manifest.json')
    x=np.random.default_rng(29).random((2,3,37,53),dtype=np.float32)
    a,b=original.predict(x),fixed.predict(x)
    for k in ('anomaly_maps','image_scores'):assert np.array_equal(a[k],b[k])
    for p in cp.iterdir():assert p.read_bytes()==before[p.name]
    with pytest.raises(ValueError,match='authentic trace artifact missing'):
        module(old).load(cp/'checkpoint_manifest.json')
    (cp/'schedule_trace.json').write_text('{}')
    with pytest.raises(ValueError,match='artifact mismatched'):module(REPAIRED).load(cp/'checkpoint_manifest.json')


@pytest.mark.parametrize('mutation',['missing_trace','missing_hash','corrupt_trace','corrupt_hash','unverified','weights','architecture'])
def test_corrupted_authentic_metadata_rejected(tmp_path,mutation):
    cp=tmp_path/'checkpoint';meta=checkpoint(cp);(cp/'schedule_trace.json').unlink()
    if mutation=='missing_trace':del meta['schedule_trace']
    if mutation=='missing_hash':del meta['trace_artifact_sha256']
    if mutation=='corrupt_trace':meta['schedule_trace']['deciles'][0]['updates']=3
    if mutation=='corrupt_hash':meta['trace_artifact_sha256']='0'*64
    if mutation=='unverified':meta['trace_artifact_verified']=False
    if mutation=='weights':(cp/'model.pt').write_bytes(b'corrupted')
    if mutation=='architecture':meta['architecture']='other'
    (cp/'checkpoint_manifest.json').write_text(json.dumps(meta))
    with pytest.raises(ValueError):module(REPAIRED).load(cp/'checkpoint_manifest.json')


def fixture_repo(tmp_path):
    repo=tmp_path/'repo'
    from orchestrator.sandbox import BENCHMARK_FILES
    for package,names in [('benchmark',(*BENCHMARK_FILES,'feedback_metrics.py','feedback_artifacts.py')),('scripts',('__init__.py','run_candidate.py','training_phase.py','paired_controls.py','tensor_bytes.py','candidate_smoke.py','stage7_eval.py','stage7_texture_eval.py','stage8_eval.py','feedback_infer.py'))]:
        (repo/package).mkdir(parents=True)
        for name in names:shutil.copyfile(REPO/package/name,repo/package/name)
    shutil.copyfile(REPO/'pyproject.toml',repo/'pyproject.toml')
    old=repo/'candidates/original/model.py';old.parent.mkdir(parents=True);old.write_text(historical_source())
    new=repo/'candidates/repaired/model.py';new.parent.mkdir();shutil.copyfile(REPAIRED,new)
    return repo,old,new


def bwrap_required():
    if os.getenv('LOCO_TEST_BWRAP')!='1':pytest.skip('enable explicit CPU Bubblewrap integration')


def test_production_restricted_worker_reproduces_failure_and_accepts_repair(tmp_path):
    bwrap_required()
    repo,old,new=fixture_repo(tmp_path)
    cp=tmp_path/'checkpoint';checkpoint(cp)
    image=tmp_path/'image.png';Image.new('RGB',(53,37),(17,29,93)).save(image)
    with pytest.raises(CandidateExecutionError) as failed:
        restricted_checkpoint_preflight(repo,old,cp,tmp_path/'old',image,128)
    d=failed.value.detail
    assert d['stage']=='checkpoint_load' and d['source_sha256']==ORIGINAL_HASH
    assert d['exception']=='authentic trace artifact missing or mismatched'
    assert '/candidate/model.py' in d['traceback'] and 'ValueError' in d['traceback']
    report=restricted_checkpoint_preflight(repo,new,cp,tmp_path/'new',image,128)
    assert report['width']==53 and report['height']==37
    assert report['state_before_sha256']==report['state_after_sha256']
    assert np.load(tmp_path/'new/map.npy').shape==(37,53)
    # Unauthorized extra file dependencies fail at the same candidate boundary.
    rogue=repo/'candidates/extra/model.py';rogue.parent.mkdir()
    rogue.write_text(new.read_text().replace('    path = Path(checkpoint_manifest)',
        "    Path('/inputs/unsupported_asset').read_bytes()\n    path = Path(checkpoint_manifest)"))
    with pytest.raises(CandidateExecutionError) as extra:
        restricted_checkpoint_preflight(repo,rogue,cp,tmp_path/'extra',image,128)
    assert extra.value.detail['exception_type']=='FileNotFoundError'


def test_cpu_preflight_precedes_production_gpu_stages(tmp_path,monkeypatch):
    bwrap_required()
    from scripts.demo_run import make_fixture
    from benchmark.data_guard import build_manifest
    from orchestrator import controller,experiment_runner
    from orchestrator.state_store import StateStore
    repo,old,new=fixture_repo(tmp_path)
    make_fixture(tmp_path/'data')
    for i in range(4,281):
        Image.new('RGB',(16,16),(i%256,i//256,23)).save(tmp_path/'data/juice_bottle/train/good'/f'{i:04}.png')
    mp=tmp_path/'manifest.json';mp.write_text(json.dumps(build_manifest(tmp_path/'data')))
    runtime=tmp_path/'runtime';store=StateStore(runtime/'controller/experiments.sqlite')
    monkeypatch.setenv('LOCO_RUNTIME',str(runtime))
    monkeypatch.setattr(controller,'REPO',repo)
    from orchestrator.campaign_state import CampaignState
    from test_time_campaigns import simple
    cid=CampaignState(store).create(simple('new'))
    reached=[]
    # Let actual CPU fixture and restricted worker run. No GPU commands permitted.
    real=experiment_runner.subprocess.Popen
    def no_gpu(cmd,*args,**kw):
        if 'scripts.run_candidate' in cmd or ('scripts.candidate_smoke' in cmd and '--cpu-checkpoint-only' not in cmd):
            reached.append(cmd)
            raise RuntimeError('STOP_BEFORE_GPU')
        return real(cmd,*args,**kw)
    monkeypatch.setattr(experiment_runner.subprocess,'Popen',no_gpu)
    cfg=dict(campaign_id=cid,device='cuda',size=128,seed=2707,category='juice_bottle',training_budget_seconds=900,
             training_completion_policy='elapsed-training-loop-v1',batch_size=8,spatial_statistics_tiles=1,
             cuda_smoke_required=True,timeout_seconds=120,inference={'restore_mode':'bilinear','score_mode':'sigmoid_dense_logit'})
    def queue(name):
        rid=store.create_run('technical',name,'juice_bottle',config=cfg)
        for status in ('IMPLEMENTED','VALIDATED','QUEUED'):store.transition(rid,status)
        return rid
    rid=queue('original')
    outcome=controller.run_worker_once(store,mp,runtime,personal_mode_authorized=True,expected_run_id=rid)
    assert outcome['status']=='FAILED' and not reached
    assert 'authentic trace artifact missing' in store.get_run(rid)['error']
    assert not (runtime/'jobs'/rid/'checkpoint').exists()  # no scientific training
    rid=queue('repaired')
    with pytest.raises(RuntimeError,match='STOP_BEFORE_GPU'):
        controller.run_worker_once(store,mp,runtime,personal_mode_authorized=True,expected_run_id=rid)
    assert len(reached)==1
    assert any(e['kind']=='RESTRICTED_LOADING_PREFLIGHT' and e['run_id']==rid for e in store.events())


def test_unclassified_worker_failure_and_integrity_violation_remain_fatal(tmp_path):
    bwrap_required()
    from orchestrator.development_feedback import SubprocessStageError
    repo,old,new=fixture_repo(tmp_path);cp=tmp_path/'cp';checkpoint(cp)
    image=tmp_path/'image.png';Image.new('RGB',(53,37)).save(image)
    # Candidate mutates its registered model state. This trusted integrity
    # rejection occurs outside the recoverable prediction execution boundary.
    source=new.read_text().replace('        shape = x.shape[-2:]',
        '        self.net.layers[0].weight.add_(1)\n        shape = x.shape[-2:]')
    new.write_text(source)
    with pytest.raises(SubprocessStageError):restricted_checkpoint_preflight(repo,new,cp,tmp_path/'mutation',image,128)
    assert candidate_subprocess_failure(tmp_path/'mutation',hashlib.sha256(source.encode()).hexdigest()) is None
    assert 'state changed during evaluation' in (tmp_path/'mutation/worker.log').read_text()
    report=tmp_path/'report';report.mkdir();(report/'candidate_failure.json').symlink_to(tmp_path/'mutation/worker.log')
    with pytest.raises(PermissionError):candidate_subprocess_failure(report,'0'*64)


def technical_run(tmp_path,monkeypatch):
    """Real frozen checkpoint in an artificial ledger, only technical RGB inputs."""
    from orchestrator.state_store import StateStore
    from orchestrator import development_feedback as feedback
    repo,old,new=fixture_repo(tmp_path)
    for args in (['init','-q'],['add','.'],['-c','user.name=Fixture','-c','user.email=fixture@localhost','commit','-qm','technical loaders']):
        subprocess.run(['git','-C',str(repo),*args],check=True,capture_output=True)
    commit=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
    runtime=tmp_path/'runtime';store=StateStore(runtime/'controller/experiments.sqlite')
    monkeypatch.setenv('LOCO_RUNTIME',str(runtime))
    rid=store.create_run('technical','original','juice_bottle',config=dict(seed=2707,size=128,model_sha256=ORIGINAL_HASH),
                         git_sha=commit,manifest_sha256='normal-fixture')
    job=runtime/'jobs'/rid;checkpoint(job/'checkpoint')
    (job/'run_manifest.json').write_text(json.dumps(dict(model_module_sha256=ORIGINAL_HASH,
        checkpoint_sha256=hashlib.sha256((job/'checkpoint/model.pt').read_bytes()).hexdigest(),
        good_manifest_sha256='normal-fixture',size=128)))
    for status in ('IMPLEMENTED','VALIDATED','QUEUED','RUNNING'):store.transition(rid,status)
    store.set_run_result(rid,{'normal/threshold':.5},gpu_seconds=900,artifact_dir=str(job))
    store.transition(rid,'COMPLETED')
    image=runtime/'technical_normal.png';Image.new('RGB',(53,37),(13,27,99)).save(image)
    monkeypatch.setattr(feedback,'REPO',repo)
    monkeypatch.setattr(feedback,'imported_root',lambda runtime:runtime)
    monkeypatch.setattr(feedback,'verify_import',lambda root:{'split_id':'technical-only','images':[
        dict(path=image.name,width=53,height=37,category='good',sha256=str(i),masks=[]) for i in range(4)],
        'summary':{'images':4,'categories':{'good':4}}})
    monkeypatch.setattr(feedback,'load_manifest',lambda path:({'images':[{'split':'train/good','category':'juice_bottle'}]*335},[]))
    monkeypatch.setattr(feedback,'manifest_fingerprint',lambda manifest:'normal-fixture')
    return store,runtime,repo,rid,new,commit


def test_actual_evaluation_boundary_preserves_training_and_traceback(tmp_path,monkeypatch):
    bwrap_required()
    from orchestrator import development_feedback as feedback
    store,runtime,repo,rid,new,commit=technical_run(tmp_path,monkeypatch)
    original=store.get_run(rid)
    cp=runtime/'jobs'/rid/'checkpoint';before={p.name:p.read_bytes() for p in cp.iterdir()}
    with pytest.raises(CandidateExecutionError) as error:
        feedback.evaluate_run(runtime,store,rid,personal_mode_authorized=True)
    assert store.get_run(rid)==original
    for p in cp.iterdir():assert p.read_bytes()==before[p.name]
    detail=error.value.detail
    assert detail['stage']=='checkpoint_load' and detail['status']=='PENDING_REPAIR'
    assert detail['run_id']==rid and 'ValueError' in detail['traceback']
    failure=next(json.loads(e['payload_json']) for e in store.events() if e['kind']=='REAL_FEEDBACK_FAILED')
    assert failure['source_sha256']==ORIGINAL_HASH and failure['checkpoint_sha256']==detail['checkpoint_sha256']
    assert any('feedback-failed:' in r['event_key'] for r in store.pending_tracking())
    assert feedback.latest_summary(store,rid) is None


def test_evaluation_only_recovery_pins_new_loader_without_training_or_old_result_replacement(tmp_path,monkeypatch):
    bwrap_required()
    from orchestrator import development_feedback as feedback,loader_recovery
    store,runtime,repo,rid,new,commit=technical_run(tmp_path,monkeypatch)
    original=store.get_run(rid)
    cp=runtime/'jobs'/rid/'checkpoint';before={p.name:p.read_bytes() for p in cp.iterdir()}
    revision=dict(git_commit=commit,path='candidates/repaired/model.py',source_sha256=hashlib.sha256(new.read_bytes()).hexdigest())
    proof=loader_recovery.prepare_loader_repair(runtime,store,rid,revision,repo=repo)
    assert proof['training_reference']['source_sha256']==ORIGINAL_HASH
    assert proof['loader_revision']['source_sha256']!=ORIGINAL_HASH
    assert all(r['exact_prediction_equivalence'] for r in proof['fixture_results'])
    assert loader_recovery.prepare_loader_repair(runtime,store,rid,revision,repo=repo)==proof
    # Exercise the production reevaluation entry point on technical inputs with
    # a stub trusted scorer. No anomalous images, masks, research or training.
    monkeypatch.setattr(feedback,'detection_metrics',lambda rows,threshold:{})  # no anomaly data in this technical test
    real=feedback.run_bounded
    def bounded(cmd,log,*a,**kw):
        if 'benchmark.feedback_metrics' in cmd:
            Path(cmd[-1]).write_text('{}')
        else:
            assert 'scripts.feedback_infer' in cmd
            return real(cmd,log,*a,**kw)
    monkeypatch.setattr(feedback,'run_bounded',bounded)
    summary=feedback.evaluate_run(runtime,store,rid,personal_mode_authorized=True,loader_repair_id=proof['repair_id'])
    assert summary['loader_repair_id']==proof['repair_id'] and 'plan_id' not in summary
    assert summary['training_source_sha256']==ORIGINAL_HASH
    assert summary['source_sha256']==revision['source_sha256']
    assert summary['original_comparison_unchanged']
    assert store.get_run(rid)==original
    assert feedback.latest_summary(store,rid) is None  # repair never fills original scientific cell
    assert any(e['kind']=='LOADER_REPAIR_DEVELOPMENT_FEEDBACK' for e in store.events())
    for p in cp.iterdir():assert p.read_bytes()==before[p.name]
    # A changed proof/source cannot be used for later evaluation.
    path=runtime/'controller/loader_repairs'/proof['repair_id']/'proof.json'
    path.write_text('{}')
    with pytest.raises(PermissionError,match='proof changed'):
        loader_recovery.verify_repair(runtime,store,rid,proof['repair_id'],repo)


from test_experiment_plan import laboratory


def test_production_plan_candidate_error_enters_bounded_recovery_and_research_continues(laboratory,monkeypatch):
    from orchestrator import autonomy,development_feedback as feedback
    from orchestrator.experiment_plan import execute_plan
    from plan_fixtures import experiment_plan
    store,c,cid,runtime,repo,calls,worker=laboratory
    plan=experiment_plan();plan['evaluation']['real_development_feedback']=True
    cfg=json.loads(c.get(cid)['config_json']);cfg['research']['real_development_feedback']=True
    with store.connect() as con:con.execute('UPDATE campaigns SET config_json=? WHERE id=?',(json.dumps(cfg),cid))
    detail=dict(version='candidate-execution-failure-v1',ownership='candidate',stage='checkpoint_load',
                source_sha256='a'*64,exception_type='FileNotFoundError',exception='unsupported fixture sidecar',
                traceback='Traceback: candidate.load -> FileNotFoundError: unsupported fixture sidecar')
    def fail(*a,**kw):raise CandidateExecutionError(detail)
    monkeypatch.setattr(feedback,'evaluate_run',fail)
    created=c.get(cid)['created_at'];attempts=[]
    monkeypatch.setattr(autonomy,'preflight',lambda *a,**kw:None)
    def cycle(*a):
        attempts.append(1)
        if len(attempts)==1:
            execute_plan(store,c,cid,runtime,plan)
        else:
            assert c.get(cid)['consecutive_failures']==1
            assert len(calls)==1 and c.runs(cid)[0]['status']=='COMPLETED'
            result=next(json.loads(e['payload_json'])['result'] for e in c.events(cid) if e['kind']=='EXPERIMENT_PLAN_RESULT')
            assert result['status']=='INCOMPLETE' and result['recorded_jobs']==1
            assert c.get(cid)['created_at']==created
            c.set_status(cid,'STOPPING','technical fixture complete')
    monkeypatch.setattr(autonomy,'run_cycle',cycle)
    autonomy.run_forever(cid,runtime,store.path,idle_seconds=0)
    assert len(attempts)==2 and c.get(cid)['status']=='STOPPED'
    assert not any(e['kind']=='TRUSTED_INFRASTRUCTURE_ERROR' for e in c.events(cid))
    assert any(e['kind']=='CANDIDATE_EXECUTION_FAILED' for e in c.events(cid))


def test_saved_october_checkpoint_on_technical_rgb_only(tmp_path):
    bwrap_required()
    if os.getenv('LOCO_TEST_SAVED_CHECKPOINT')!='1':pytest.skip('explicit read-only saved-checkpoint verification')
    from orchestrator.sandbox import command
    from orchestrator.development_feedback import run_bounded
    repo,old,new=fixture_repo(tmp_path)
    saved=Path('/home/theyeq-admin-pc/workspace-research/loco-runtime/jobs/9e4069ab-7b82-5218-adfb-3bef31b59278/checkpoint')
    cp=tmp_path/'complete/checkpoint';cp.mkdir(parents=True)
    hashes={}
    for name in ('model.pt','checkpoint_manifest.json','schedule_trace.json'):
        data=(saved/name).read_bytes();hashes[name]=hashlib.sha256(data).hexdigest();(cp/name).write_bytes(data)
    meta=json.loads((cp/'checkpoint_manifest.json').read_text())
    assert hashes['model.pt']==meta['model_sha256']
    assert hashes['schedule_trace.json']==meta['trace_artifact_sha256']
    assert json.loads((cp/'schedule_trace.json').read_text())==meta['schedule_trace']
    assert meta['code_sha256']==ORIGINAL_HASH
    image=tmp_path/'normal_technical.png'
    Image.fromarray(np.random.default_rng(29).integers(0,256,(67,43,3),dtype=np.uint8)).save(image)
    with pytest.raises(CandidateExecutionError,match='authentic trace artifact missing'):
        restricted_checkpoint_preflight(repo,old,cp,tmp_path/'restricted_original',image,128)
    report=restricted_checkpoint_preflight(repo,new,cp,tmp_path/'restricted_repair',image,128)
    empty=tmp_path/'empty';empty.mkdir()
    cmd=command(repo,old,empty,cp.parent,['-c',
        "from scripts.feedback_infer import infer_one; infer_one('/candidate/model.py','/output/checkpoint/checkpoint_manifest.json','/inputs/image.png',128,'/output')"],input_files={'image.png':image})
    run_bounded(cmd,cp.parent/'worker.log',30)
    original=json.loads((cp.parent/'inference.json').read_text())
    assert original['image_score']==report['image_score']
    assert np.array_equal(np.load(cp.parent/'map.npy'),np.load(tmp_path/'restricted_repair/map.npy'))
    for name,value in hashes.items():assert hashlib.sha256((saved/name).read_bytes()).hexdigest()==value


def test_frozen_loader_needs_no_training_interface_and_bad_output_is_candidate_owned(tmp_path):
    bwrap_required()
    repo,old,new=fixture_repo(tmp_path);cp=tmp_path/'cp';checkpoint(cp)
    image=tmp_path/'image.png';Image.new('RGB',(29,41)).save(image)
    # Known fixture source, with all learning entry points removed.
    import ast
    tree=ast.parse(new.read_text())
    tree.body=[n for n in tree.body if not isinstance(n,ast.FunctionDef) or n.name not in {'train','training_steps'}]
    new.write_text(ast.unparse(tree))
    restricted_checkpoint_preflight(repo,new,cp,tmp_path/'frozen',image,128)
    new.write_text(new.read_text().replace('maps.cpu().numpy()', 'maps.cpu().numpy()[:, :, :1, :1]'))
    with pytest.raises(CandidateExecutionError) as failure:
        restricted_checkpoint_preflight(repo,new,cp,tmp_path/'invalid',image,128)
    assert failure.value.detail['stage']=='prediction'
    assert failure.value.detail['exception_type']=='CandidateContractError'


@pytest.mark.parametrize('source,kind',[("raise AssertionError()\n",'AssertionError'),('def broken(:\n','SyntaxError')])
def test_candidate_import_exceptions_keep_structured_ownership_even_without_message(tmp_path,source,kind):
    bwrap_required()
    repo,old,new=fixture_repo(tmp_path);cp=tmp_path/'cp';checkpoint(cp)
    image=tmp_path/'image.png';Image.new('RGB',(29,41)).save(image)
    new.write_text(source)
    with pytest.raises(CandidateExecutionError) as failure:
        restricted_checkpoint_preflight(repo,new,cp,tmp_path/'error',image,128)
    assert failure.value.detail['exception_type']==kind
    assert failure.value.detail['stage']=='checkpoint_load'
