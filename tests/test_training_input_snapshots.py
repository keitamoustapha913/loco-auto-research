"""CPU-only delivery checks and limits of untrusted pre-transfer shadows.

No CUDA operation executes here. Candidate CPU shadows never attest CUDA tensors;
the explicit fast path instead owns the bytes and their exact blocking delivery.
"""
from dataclasses import replace
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.paired_controls import PairedControls,tensor_hash
from scripts.tensor_bytes import tensor_byte_view,snapshot_cpu_inputs,transfer_cpu_inputs
from scripts.training_phase import (TrainingLoopStart,TrainingStep,LOOP_VERSION,CPU_INPUT_VERSION,
    TrainingTimeUnverifiable,run_training_phases)


def snapshot(tensor):
    return tensor.dtype,tuple(tensor.shape),bytes(tensor_byte_view(tensor))


def restore_cpu(record):
    dtype,shape,raw=record
    # A separate writable delivery copy; never expose immutable backing bytes
    # through PyTorch's writable-buffer API. Its cost is not a CUDA measurement.
    if not raw:return torch.empty(shape,dtype=dtype)
    return torch.frombuffer(bytearray(raw),dtype=dtype).reshape(shape)


@pytest.mark.parametrize('value',[
    torch.tensor(.1),torch.empty(0),torch.arange(24).reshape(2,3,4),
    torch.ones(4,dtype=torch.float16),torch.ones(4,dtype=torch.bfloat16),
    torch.tensor([True,False]),torch.tensor([1,2],dtype=torch.int64),
])
def test_private_byte_snapshot_preserves_dtype_shape_and_digest(value):
    frozen=snapshot(value);before=tensor_hash(value)
    delivered=restore_cpu(frozen)
    assert before==tensor_hash(delivered) and value.dtype==delivered.dtype and value.shape==delivered.shape
    if value.numel():
        value.fill_(0);delivered.fill_(2)
        # Neither party has a mutable alias to the captured bytes.
        assert tensor_hash(restore_cpu(frozen))==before
    with pytest.raises(TypeError):frozen[2][0]=0


def test_receipts_observe_consumed_arguments_instead_of_unchanged_cpu_shadow(tmp_path):
    shadow=torch.arange(8,dtype=torch.float32)
    consumed=shadow.clone()  # CPU-only stand-in for separately owned destination storage.
    model=torch.nn.Linear(8,1);optimizer=torch.optim.SGD(model.parameters(),lr=.01)
    observer=PairedControls(['initial_state','optimizer','input:0'],tmp_path)
    observer.step(TrainingStep(model,optimizer,(consumed,)))
    first=tensor_hash(shadow);consumed.add_(1)
    observer.step(TrainingStep(model,optimizer,(consumed,)))
    receipt=observer.finish()
    raw=(tmp_path/receipt['observed']['input:0']['file']).read_bytes()
    assert raw[:32]==first and raw[32:]==tensor_hash(consumed)!=first
    assert tensor_hash(shadow)==first  # A shadow-only shortcut would miss this change.


def test_same_values_before_conversion_do_not_prove_same_learning_bytes():
    source=torch.tensor([.12345678,1.2345678],dtype=torch.float32)
    converted=source.half().float()
    assert source.shape==converted.shape and source.dtype==converted.dtype
    assert not torch.equal(source,converted) and tensor_hash(source)!=tensor_hash(converted)
    assert tensor_hash(torch.ones(2))!=tensor_hash(torch.ones(2,dtype=torch.float16))


def test_equal_digests_do_not_establish_layout_or_alias_equivalence():
    noncontiguous=torch.arange(24.).reshape(4,6).t()
    restored=restore_cpu(snapshot(noncontiguous))
    assert tensor_hash(noncontiguous)==tensor_hash(restored)
    assert not noncontiguous.is_contiguous() and restored.is_contiguous()
    # The current contract permits aliasing; independent snapshots can change
    # the computation of a model which intentionally updates an aliased input.
    base=torch.arange(8.);left,right=base[:4],base[2:6]
    a,b=restore_cpu(snapshot(left)),restore_cpu(snapshot(right))
    assert tensor_hash(left)==tensor_hash(a) and tensor_hash(right)==tensor_hash(b)
    left.add_(1);a.add_(1)
    assert not torch.equal(right,b)


def test_detached_snapshot_is_not_a_general_autograd_substitute():
    source=torch.ones(2,requires_grad=True);prepared=source*2
    frozen=restore_cpu(snapshot(prepared));weight=torch.nn.Parameter(torch.tensor(.5))
    (prepared*weight).sum().backward();assert torch.equal(source.grad,torch.ones(2))
    source.grad=None;(frozen*weight).sum().backward()
    assert source.grad is None and not frozen.requires_grad


def test_delayed_copy_needs_owned_bytes_not_a_hash_of_intended_input():
    source=torch.arange(8.);intended=tensor_hash(source)
    frozen=snapshot(source)
    pending=lambda:source.clone()  # Deterministic ordering fixture, not CUDA execution.
    source.add_(1);actual=pending()
    assert tensor_hash(actual)!=intended
    assert tensor_hash(restore_cpu(frozen))==intended
    # Even immutable source bytes cannot attest an arbitrary later transform.
    actual.add_(1)
    assert tensor_hash(actual)!=tensor_hash(restore_cpu(frozen))


def test_current_cuda_contract_rejects_cpu_arguments_before_any_learning(tmp_path,monkeypatch):
    initialized=torch.cuda.is_initialized()
    # No actual CUDA call: exercise admission before input/device mismatch.
    monkeypatch.setattr(torch.cuda,'synchronize',lambda *a:None)
    def steps(config,manifest,output):
        model=torch.nn.Linear(2,1);optimizer=torch.optim.SGD(model.parameters(),lr=.01)
        yield TrainingLoopStart(model)
        yield TrainingStep(model,optimizer,(torch.ones(2),),source_exposures=1)
    with pytest.raises(TrainingTimeUnverifiable,match='prepare and transfer batch tensors'):
        run_training_phases(SimpleNamespace(training_steps=steps),
            {'device':'cuda','training_completion_policy':LOOP_VERSION},tmp_path,tmp_path/'checkpoint',preflight_steps=1)
    audit=json.loads((tmp_path/'training_timing.json').read_text())
    assert not audit['verified'] and audit['completed_steps']==0
    assert audit['status']=='UNVERIFIABLE' and torch.cuda.is_initialized()==initialized


def test_narrow_detached_contiguous_cpu_case_matches_full_update_state_and_receipts(tmp_path):
    def candidate(use_snapshot):
        def steps(config,manifest,output):
            class Loss(torch.nn.Module):
                def __init__(self):
                    super().__init__();self.net=torch.nn.Sequential(torch.nn.Linear(4,4),torch.nn.BatchNorm1d(4),torch.nn.ReLU(),torch.nn.Linear(4,1))
                def forward(self,x):return self.net(x).square().mean()
            torch.manual_seed(1151);model=Loss();optimizer=torch.optim.Adam(model.parameters(),lr=.001)
            rng=np.random.default_rng(28101);records=[]
            initial=tensor_hash(model.state_dict()).hex();initial_optimizer=tensor_hash(optimizer.state_dict()).hex()
            yield TrainingLoopStart(model)
            while True:
                sources=rng.integers(0,281,8);masks=rng.integers(0,2,(8,4)).astype(np.float32)
                inputs=torch.from_numpy(sources[:,None].astype(np.float32)*masks/281)
                original=TrainingStep(model,optimizer,(inputs,),source_exposures=8)
                dispatched=(replace(original,input_transfer=CPU_INPUT_VERSION) if use_snapshot==2 else
                    replace(original,args=(restore_cpu(snapshot(inputs)),)) if use_snapshot else original)
                records.append((sources.tolist(),masks.tolist(),tensor_hash(dispatched.args).hex()))
                progress=yield dispatched
                if progress['target_reached']:break
            output.mkdir();torch.save(model.state_dict(),output/'model.pt')
            return {'initial':initial,'initial_optimizer':initial_optimizer,'final':tensor_hash(model.state_dict()).hex(),
                    'final_optimizer':tensor_hash(optimizer.state_dict()).hex(),'records':records}
        return SimpleNamespace(training_steps=steps)
    results=[];receipts=[]
    for i in (0,1,2):
        root=tmp_path/str(i);root.mkdir()
        cfg={'device':'cpu','training_completion_policy':LOOP_VERSION,'paired_control_requirements':['initial_state','optimizer','input:0']}
        result,_=run_training_phases(candidate(i),cfg,tmp_path,root/'checkpoint',preflight_steps=6)
        audit=json.loads((root/'training_timing.json').read_text());results.append(result);receipts.append(audit['paired_controls'])
        assert audit['completed_steps']==6 and audit['source_exposures']==48 and audit['verified']
        assert audit['input_delivery']['cpu_snapshot_steps']==(6 if i==2 else 0)
        assert audit['learning_seconds']<=audit['loop_elapsed_seconds']
        assert (root/'checkpoint/model.pt').is_file()
    assert results[0]==results[1]==results[2] and receipts[0]==receipts[1]==receipts[2]


@pytest.mark.parametrize('dtype',[torch.float16,torch.bfloat16,torch.float32,torch.float64,
    torch.int8,torch.uint8,torch.int16,torch.int32,torch.int64,torch.bool,torch.complex64,torch.complex128])
def test_trusted_snapshot_hash_and_delivered_bytes_preserve_dtype_shape(dtype):
    x=torch.ones((2,3),dtype=dtype)
    args,kw=snapshot_cpu_inputs((x,),{'mask':torch.ones((2,1),dtype=torch.bool)})
    expected=tensor_hash((x,));x.zero_()
    assert tensor_hash(args)==expected
    delivered,kwargs=transfer_cpu_inputs(args,kw,'cpu')
    assert tensor_hash(delivered)==expected and torch.equal(delivered[0],torch.ones((2,3),dtype=dtype))
    delivered[0].zero_()
    assert tensor_hash(args)==expected and kwargs['mask'].dtype==torch.bool


def test_trusted_snapshot_repeated_tensor_identity_empty_scalar_and_metadata():
    x=torch.ones(2);original=(x,[x,torch.empty(0),torch.tensor(2.)],None,True,1.5)
    args,kwargs=snapshot_cpu_inputs(original,{})
    assert tensor_hash(args)==tensor_hash(original)
    delivered,_=transfer_cpu_inputs(args,kwargs,'cpu')
    assert delivered[0] is delivered[1][0]
    assert tensor_hash(args)==tensor_hash(delivered)


@pytest.mark.parametrize('kind',['noncontiguous','gradient','alias','protected','sparse','container_alias','singleton_stride','offset'])
def test_unsupported_semantics_are_rejected_instead_of_silently_rewritten(kind):
    protected=[]
    if kind=='noncontiguous':args=(torch.ones(3,4).t(),)
    elif kind=='gradient':args=(torch.ones(3,requires_grad=True)*2,)
    elif kind=='alias':
        x=torch.ones(8);args=(x[:4],x[4:])
    elif kind=='protected':
        x=torch.ones(4);args=(x,);protected=[x]
    elif kind=='sparse':args=(torch.eye(3).to_sparse(),)
    elif kind=='singleton_stride':args=(torch.as_strided(torch.ones(3),(1,3),(99,1)),)
    elif kind=='offset':args=(torch.ones(5)[1:],)
    else:
        x=[torch.ones(2)];args=(x,x)
    with pytest.raises(ValueError):snapshot_cpu_inputs(args,{},protected)


def test_exact_snapshot_is_hashed_before_blocking_copy_and_has_no_source_alias(tmp_path,monkeypatch):
    source=torch.arange(8.);expected=tensor_hash((source,))
    args,kwargs=snapshot_cpu_inputs((source,),{})
    source.add_(100)
    calls=[];original_to=torch.Tensor.to
    def copy(self,*a,**kw):
        calls.append(kw)
        assert tensor_hash(args)==expected
        assert kw['non_blocking'] is False and kw['copy'] is True and kw['dtype']==torch.float32
        return original_to(self,*a,**kw)
    monkeypatch.setattr(torch.Tensor,'to',copy)
    delivered,_=transfer_cpu_inputs(args,kwargs,'cpu')
    assert calls and tensor_hash(delivered)==expected
    assert not torch.equal(source,delivered[0])


def test_copy_metadata_changes_fail_closed(monkeypatch):
    args,kwargs=snapshot_cpu_inputs((torch.ones(2),),{})
    monkeypatch.setattr(torch.Tensor,'to',lambda self,*a,**kw:torch.ones(2,dtype=torch.float16))
    with pytest.raises(ValueError,match='changed dtype'):transfer_cpu_inputs(args,kwargs,'cpu')


def test_nan_payload_negative_zero_and_subnormal_bytes_survive_delivery():
    source=torch.tensor([2141266757,-2147483648,1],dtype=torch.int32).view(torch.float32)
    args,kw=snapshot_cpu_inputs((source,),{})
    delivered,_=transfer_cpu_inputs(args,kw,'cpu')
    assert tensor_hash(delivered)==tensor_hash((source,))
    assert torch.equal(delivered[0].view(torch.int32),source.view(torch.int32))


def test_production_dispatch_hashes_owned_bytes_then_delivers_them_despite_source_mutation(tmp_path,monkeypatch):
    source=torch.ones(4);expected=tensor_hash(source);received=[];order=[]
    original=PairedControls.step
    def observe(self,step):
        order.append('hash')
        assert tensor_hash(step.args[0])==expected
        source.add_(100)  # A changed original cannot race the private snapshot.
        return original(self,step)
    monkeypatch.setattr(PairedControls,'step',observe)
    def steps(config,manifest,output):
        class Loss(torch.nn.Module):
            def __init__(self):super().__init__();self.p=torch.nn.Parameter(torch.tensor(.5))
            def forward(self,x):
                order.append('learn');received.append(tensor_hash(x));return (self.p*x).square().mean()
        loss=Loss();opt=torch.optim.SGD(loss.parameters(),lr=.01)
        yield TrainingLoopStart(loss)
        yield TrainingStep(loss,opt,(source,),source_exposures=4,input_transfer=CPU_INPUT_VERSION)
        return {}
    run_training_phases(SimpleNamespace(training_steps=steps),
        {'device':'cpu','training_completion_policy':LOOP_VERSION,'paired_control_requirements':['input:0']},
        tmp_path,tmp_path/'checkpoint',preflight_steps=1)
    assert order==['hash','learn'] and received==[expected]
    assert (tmp_path/'paired_input_0.sha256').read_bytes()==expected


def test_cpu_delivery_does_not_relax_preparation_model_buffer_integrity(tmp_path):
    def steps(config,manifest,output):
        class Loss(torch.nn.Module):
            def __init__(self):
                super().__init__();self.p=torch.nn.Parameter(torch.tensor(.5));self.register_buffer('running_mean',torch.zeros(1))
            def forward(self,x):return (self.p*x).square().mean()
        loss=Loss();opt=torch.optim.SGD(loss.parameters(),lr=.01)
        yield TrainingLoopStart(loss)
        loss.running_mean.add_(1)
        yield TrainingStep(loss,opt,(torch.ones(4),),source_exposures=4,input_transfer=CPU_INPUT_VERSION)
    with pytest.raises(TrainingTimeUnverifiable,match='parameters/buffers changed'):
        run_training_phases(SimpleNamespace(training_steps=steps),
            {'device':'cpu','training_completion_policy':LOOP_VERSION},tmp_path,tmp_path/'checkpoint',preflight_steps=1)


def test_legacy_schedules_cannot_silently_enable_cpu_delivery(tmp_path):
    def steps(config,manifest,output):
        model=torch.nn.Linear(2,1);opt=torch.optim.SGD(model.parameters(),lr=.01)
        yield TrainingStep(model,opt,(torch.ones(2),),input_transfer=CPU_INPUT_VERSION)
    with pytest.raises(TrainingTimeUnverifiable,match='explicit elapsed'):
        run_training_phases(SimpleNamespace(training_steps=steps),{'device':'cpu'},tmp_path,tmp_path/'checkpoint',preflight_steps=1)


@pytest.mark.parametrize('finite',[False,True])
def test_owned_snapshot_and_transfer_stay_inside_loop_clock(tmp_path,monkeypatch,finite):
    import time
    import scripts.tensor_bytes as byte_ops
    from test_training_loop import timed_module
    from scripts.training_phase import TrainingTargetIncomplete
    now=[0.];monkeypatch.setattr(time,'perf_counter',lambda:now[0])
    base=timed_module(now,finite=finite)
    original_snapshot=byte_ops.snapshot_cpu_inputs;original_transfer=byte_ops.transfer_cpu_inputs
    def capture(*a,**kw):now[0]+=.05;return original_snapshot(*a,**kw)
    def deliver(*a,**kw):now[0]+=.05;return original_transfer(*a,**kw)
    monkeypatch.setattr(byte_ops,'snapshot_cpu_inputs',capture)
    monkeypatch.setattr(byte_ops,'transfer_cpu_inputs',deliver)
    def steps(*a):
        gen=base.training_steps(*a);feedback=None
        while True:
            try:step=next(gen) if feedback is None else gen.send(feedback)
            except StopIteration as stop:return stop.value
            feedback=yield replace(step,input_transfer=CPU_INPUT_VERSION) if isinstance(step,TrainingStep) else step
    def run():return run_training_phases(SimpleNamespace(training_steps=steps),
        {'device':'cpu','training_completion_policy':LOOP_VERSION},tmp_path,tmp_path/'checkpoint',budget=.9)
    if finite:
        with pytest.raises(TrainingTargetIncomplete):run()
    else:
        _,elapsed=run();assert elapsed==pytest.approx(1.2)
        audit=json.loads((tmp_path/'training_timing.json').read_text())
        assert audit['learning_seconds']==pytest.approx(.2) and audit['completed_steps']==2
        assert audit['execution_profile']['costs']['trusted_cpu_snapshot_seconds']==pytest.approx(.1)
        assert audit['execution_profile']['costs']['trusted_cpu_transfer_seconds']==pytest.approx(.1)
