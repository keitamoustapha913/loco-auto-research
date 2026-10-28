"""Explicit evaluation-only loader repair; never edits runs or starts research.

Preparation uses disposable RGB fixtures only. Development scoring remains a
separately authorized call to development_feedback.evaluate_run.
"""
from __future__ import annotations
import ast
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import time


def sha(data):
    return hashlib.sha256(data).hexdigest()


def committed_loader(repo, revision):
    commit, relative = revision['git_commit'], revision['path']
    if (not re.fullmatch(r'[0-9a-f]{40}', commit) or
        not re.fullmatch(r'candidates/[A-Za-z0-9_-]+/model.py', relative)):
        raise PermissionError('loader revision must pin committed candidate source')
    source = subprocess.run(['git','-C',str(repo),'show',f'{commit}:{relative}'],
                            check=True,capture_output=True).stdout
    if sha(source) != revision['source_sha256']:
        raise PermissionError('committed loader hash mismatch')
    return source


def packaging_only(original, repaired):
    """Only load() may differ; architecture, prediction and training stay exact."""
    def stripped(source):
        tree = ast.parse(source)
        loaders = [n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='load']
        if len(loaders)!=1:raise ValueError('exactly one loader required')
        tree.body.remove(loaders[0])
        return ast.dump(tree,include_attributes=False)
    if original == repaired or stripped(original) != stripped(repaired):
        raise ValueError('repair must change only checkpoint load(), never model or training')


def materialize(runtime, ident, name, source):
    folder=Path(runtime)/'controller/job_inputs'/ident/name
    folder.mkdir(parents=True,exist_ok=True)
    target=folder/'model.py'
    if target.is_symlink() or (target.exists() and target.read_bytes()!=source):
        raise PermissionError('pinned compatibility loader changed')
    if not target.exists():
        target.write_bytes(source);target.chmod(0o444)
    return target


def verify_repair(runtime, store, run_id, repair_id, repo):
    """Revalidate original training provenance, committed loader and proof bytes."""
    from orchestrator.experiment_plan import verify_baseline
    with store.connect() as con:
        row=con.execute("SELECT payload_json FROM events WHERE run_id=? AND kind='LOADER_REPAIR_PREPARED' AND json_extract(payload_json,'$.repair_id')=?",
                        (run_id,repair_id)).fetchone()
    if not row:raise ValueError('unknown prepared loader repair')
    proof=json.loads(row[0])
    original,_=verify_baseline(store,proof['training_reference'],repo)
    repaired=committed_loader(repo,proof['loader_revision'])
    packaging_only(original,repaired)
    path=Path(runtime)/'controller/loader_repairs'/repair_id/'proof.json'
    if path.is_symlink() or json.loads(path.read_text())!=proof:
        raise PermissionError('loader compatibility proof changed')
    return materialize(runtime,repair_id,'repaired',repaired),proof


def prepare_loader_repair(runtime, store, run_id, revision, *, repo, timeout=120):
    """Pin a new committed loader, demonstrate CPU parity, record separate proof.

    No real-development data, training, calibration, promotion or campaign reset.
    The old loader runs with copied complete checkpoint artifacts. The new loader
    runs with the production restricted inputs. Both use identical technical RGB.
    """
    import numpy as np
    from PIL import Image
    from benchmark.data_guard import sha256_file
    from orchestrator.experiment_plan import baseline_reference, verify_baseline
    from orchestrator.experiment_runner import restricted_checkpoint_preflight
    from orchestrator.sandbox import command
    from orchestrator.development_feedback import run_bounded
    runtime=Path(runtime);repo=Path(repo)
    reference, original, run=baseline_reference(store,run_id,repo)
    repaired=committed_loader(repo,revision)
    packaging_only(original,repaired)
    identity=dict(training_reference=reference,loader_revision=revision)
    ident=sha(json.dumps(identity,sort_keys=True).encode())[:24]
    root=runtime/'controller/loader_repairs'/ident
    if root.exists():
        return verify_repair(runtime,store,run_id,ident,repo)[1]
    root.mkdir(parents=True)
    original_module=materialize(runtime,ident,'original',original)
    new_module=materialize(runtime,ident,'repaired',repaired)
    checkpoint=Path(run['artifact_dir'])/'checkpoint'
    empty=root/'empty_data';empty.mkdir()
    config=json.loads(run['config_json']);size=config.get('size',128)
    deadline=time.monotonic()+timeout
    results=[]
    for index,(width,height) in enumerate(((53,37),(128,128))):
        image=root/f'fixture_{index}.png'
        values=np.arange(width*height*3,dtype=np.uint32).reshape(height,width,3)
        Image.fromarray(((values*(index+3)+17)%256).astype(np.uint8)).save(image)
        complete=root/f'original_{index}';complete.mkdir()
        copied=complete/'checkpoint';copied.mkdir()
        for name in ('model.pt','checkpoint_manifest.json','schedule_trace.json'):
            src=checkpoint/name
            if src.is_file():shutil.copyfile(src,copied/name)
        # The complete-directory reference reproduces the historical loading
        # environment, without mounting the host dataset or modifying originals.
        script=("from scripts.feedback_infer import infer_one, verify_state_integrity; "
                "verify_state_integrity(); infer_one('/candidate/model.py',"
                "'/output/checkpoint/checkpoint_manifest.json','/inputs/image.png',"
                f"{size},'/output',{config.get('inference')!r})")
        cmd=command(repo,original_module,empty,complete,['-c',script],
                    input_files={'image.png':image},pinned_source=True)
        run_bounded(cmd,complete/'worker.log',deadline-time.monotonic())
        restricted=root/f'repaired_{index}'
        report=restricted_checkpoint_preflight(repo,new_module,checkpoint,restricted,image,size,
            config.get('inference'),deadline-time.monotonic(),pinned_source=True)
        before=json.loads((complete/'inference.json').read_text())
        if (not np.array_equal(np.load(complete/'map.npy'),np.load(restricted/'map.npy')) or
            before['image_score']!=report['image_score'] or before['parameters']!=report['parameters']):
            raise ValueError('loader compatibility prediction mismatch')
        results.append({'fixture_sha256':sha256_file(image),'heatmap_sha256':sha256_file(restricted/'map.npy'),
                        'image_score':report['image_score'],'shape':[height,width],
                        'exact_prediction_equivalence':True})
    verify_baseline(store,reference,repo)
    proof=dict(identity,version='loader-compatibility-repair-v1',repair_id=ident,run_id=run_id,
               fixture_results=results,scope='technical CPU fixtures; no new scientific results',
               training_reused=True,original_comparison_unchanged=True)
    (root/'proof.json').write_text(json.dumps(proof,sort_keys=True,indent=2))
    # Disposable reference copies are not a second retained scientific model.
    # The proof links to the existing immutable checkpoint; rolling retention
    # may still retire it, in which case verify_baseline rejects later recovery.
    for copied in root.glob('original_*/checkpoint'):
        shutil.rmtree(copied)
    with store.connect() as con:
        con.execute('INSERT INTO events(run_id,time,kind,payload_json) VALUES(?,?,?,?)',
                    (run_id,time.time(),'LOADER_REPAIR_PREPARED',json.dumps(proof,sort_keys=True)))
    return proof
