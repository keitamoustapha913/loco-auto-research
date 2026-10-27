"""CPU equivalence and accounting; never certify CUDA throughput from fixtures."""
import hashlib
import json
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.tensor_bytes import named_tensor_digest
from scripts.paired_controls import tensor_hash
from scripts.training_phase import (run_training_phases,TrainingLoopStart,TrainingStep,
    LOOP_VERSION,training_stage)
from orchestrator.confirmation import paired_seed_summary
from test_confirmation_controls import future_plan


def legacy_hash(value):
    h=hashlib.sha256()
    def visit(v):
        if isinstance(v,torch.Tensor):
            h.update(str((str(v.dtype),tuple(v.shape))).encode())
            h.update(v.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy().tobytes())
        elif isinstance(v,(list,tuple)):
            h.update(str(type(v)).encode())
            for x in v:visit(x)
        elif isinstance(v,dict):
            for k in sorted(v):h.update(str(k).encode());visit(v[k])
        else:h.update(json.dumps(v,sort_keys=True,allow_nan=False).encode())
    visit(value)
    return h.digest()


@pytest.mark.parametrize('value',[
    torch.tensor(3.),torch.empty(0),torch.arange(24).reshape(2,3,4).transpose(0,2),
    torch.tensor([1,2],dtype=torch.bfloat16),torch.tensor([True,False]),
    {'buffer':torch.tensor(1,dtype=torch.int64),'data':[torch.arange(8.),None,True]},
])
def test_hash_bytes_and_format_are_exactly_unchanged(value):
    assert tensor_hash(value)==legacy_hash(value)


def test_named_digest_preserves_candidate_trace_and_detects_buffer_mutation():
    bn=torch.nn.BatchNorm2d(3)
    def old():
        h=hashlib.sha256()
        for name,t in bn.state_dict().items():
            h.update(name.encode());h.update(t.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()
    before=named_tensor_digest(bn.state_dict().items())
    assert before==old()
    bn.running_mean.add_(1)
    assert named_tensor_digest(bn.state_dict().items())==old()!=before
    # No cached hash or stale byte snapshot, even for in-place changes.
    x=torch.ones(2);a=tensor_hash(x);x[0]=2
    assert a!=tensor_hash(x)


def test_full_update_source_mask_receipts_and_checkpoint_equivalence(tmp_path,monkeypatch):
    import scripts.paired_controls as pc
    def module():
        def steps(config,manifest,output):
            class Loss(torch.nn.Module):
                def __init__(self):super().__init__();self.net=torch.nn.Linear(4,1)
                def forward(self,x):return self.net(x).square().mean()
            torch.manual_seed(71)
            model=Loss();opt=torch.optim.Adam(model.parameters(),lr=.001)
            rng=np.random.default_rng(37);records=[]
            yield TrainingLoopStart(model)
            while True:
                sources=rng.integers(0,10,4)
                clean=torch.tensor(sources,dtype=torch.float32).repeat(4,1)
                mask=torch.tensor(rng.integers(0,2,(4,4)),dtype=torch.float32)
                inputs=clean*mask;records.append((sources.tolist(),mask.tolist()))
                progress=yield TrainingStep(model,opt,(inputs,),source_exposures=4)
                if progress['target_reached']:break
            output.mkdir()
            torch.save(model.state_dict(),output/'model.pt')
            return {'state':{k:v.tolist() for k,v in model.state_dict().items()},
                    'optimizer':tensor_hash(opt.state_dict()).hex(),'samples':records}
        return SimpleNamespace(training_steps=steps)
    cfg={'device':'cpu','training_completion_policy':LOOP_VERSION,
         'paired_control_requirements':['initial_state','optimizer','input:0']}
    results=[];receipts=[]
    original=pc.tensor_byte_view
    for i,view in enumerate((lambda t:bytes(original(t)),original)):
        root=tmp_path/str(i);root.mkdir()
        monkeypatch.setattr(pc,'tensor_byte_view',view)
        meta,_=run_training_phases(module(),cfg,tmp_path,root/'checkpoint',preflight_steps=12)
        results.append(meta)
        timing=json.loads((root/'training_timing.json').read_text())
        receipts.append(timing['paired_controls'])
        assert timing['completed_steps']==12 and timing['source_exposures']==48
        assert timing['execution_profile']['costs']['paired_controls_seconds']>0
        assert timing['execution_profile']['costs']['paired_hash_seconds']>0
        assert timing['execution_profile']['costs']['forward_loss_dispatch_seconds']>0
        assert timing['execution_profile']['costs']['backward_dispatch_seconds']>0
        assert timing['execution_profile']['costs']['optimizer_dispatch_seconds']>0
        assert torch.load(root/'checkpoint/model.pt',weights_only=True)
    assert results[0]==results[1] and receipts[0]==receipts[1]


def test_optional_preparation_stages_are_nested_not_new_limits(tmp_path,monkeypatch):
    now=[0.];monkeypatch.setattr(time,'perf_counter',lambda:now[0])
    def steps(config,manifest,output):
        class Loss(torch.nn.Module):
            def __init__(self):super().__init__();self.p=torch.nn.Parameter(torch.tensor(.5))
            def forward(self,x):now[0]+=.1;return (self.p*x).square().mean()
        with training_stage('data_loading'):now[0]+=5
        loss=Loss();opt=torch.optim.SGD(loss.parameters(),lr=.01)
        yield TrainingLoopStart(loss)
        while True:
            with training_stage('data_loading'):now[0]+=.2
            with training_stage('synthetic_preparation'):now[0]+=.3
            feedback=yield TrainingStep(loss,opt,(torch.ones(2),),source_exposures=2)
            if feedback['target_reached']:break
        with training_stage('bookkeeping'):now[0]+=4
        return {}
    _,elapsed=run_training_phases(SimpleNamespace(training_steps=steps),
        {'device':'cpu','training_completion_policy':LOOP_VERSION},tmp_path,tmp_path/'checkpoint',budget=1.)
    t=json.loads((tmp_path/'training_timing.json').read_text());cost=t['execution_profile']['costs']
    assert elapsed==pytest.approx(1.2) and t['learning_seconds']==pytest.approx(.2)
    assert cost['candidate_data_loading_seconds']==pytest.approx(.4)
    assert cost['candidate_synthetic_preparation_seconds']==pytest.approx(.6)
    assert cost['candidate_bookkeeping_seconds']==0
    assert t['completed_steps']==2 and now[0]==pytest.approx(10.2)
    with pytest.raises(ValueError):
        with training_stage('invented'):pass


def test_seed_summary_never_turns_single_seed_or_frozen_reuse_into_confirmation():
    p=future_plan();p['seeds']=[7,19,31]
    d=[{'arm':'intervention','reference_arm':'control','measurement':'real:logical',
        'seed':s,'difference':v} for s,v in zip(p['seeds'],[.1,-.1,.03])]
    r=paired_seed_summary(p,d)[0]
    assert r['seed_count']==3 and r['positive_seeds']==2 and r['negative_seeds']==1
    assert r['sample_standard_deviation']>0 and r['complete_seed_coverage']
    one=paired_seed_summary(p,d[:1])[0]
    assert one['sample_standard_deviation'] is None and not one['complete_seed_coverage']
    p['arms'][0]['fixed_checkpoint_seed']=7
    assert 'conditional on frozen' in paired_seed_summary(p,d)[0]['scope']
    with pytest.raises(ValueError,match='duplicate'):paired_seed_summary(p,d+d[:1])
