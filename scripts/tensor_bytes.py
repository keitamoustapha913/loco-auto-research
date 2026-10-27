"""Exact tensor byte views for integrity hashing, without a redundant bytes copy.

No cached digests: every observation reads the current tensor, including buffers.
The view owns its NumPy/CPU tensor storage until the synchronous hash completes.
"""
from dataclasses import dataclass


def tensor_byte_view(tensor):
    import torch
    return memoryview(tensor.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy())


def named_tensor_digest(tensors):
    """Name + raw bytes digest used by candidate traces; no RNG or state writes."""
    import hashlib
    digest=hashlib.sha256()
    for name,tensor in tensors:
        digest.update(name.encode())
        digest.update(tensor_byte_view(tensor))
    return digest.hexdigest()


@dataclass(frozen=True)
class _CPUInput:
    """Trusted-owned bytes, never a candidate's assertion about CUDA storage."""
    dtype: object
    shape: tuple
    stride: tuple
    raw: bytes


def _canonical_stride(shape):
    result=[];stride=1
    for size in reversed(shape):result.append(stride);stride*=max(1,size)
    return tuple(reversed(result))


def snapshot_cpu_inputs(args, kwargs, protected_tensors=()):
    """Capture data-only inputs for an explicit trusted copy, not CPU shadows.

    Reject cases where independent contiguous copies could change computation.
    As elsewhere in this shared-Python runner, this is not OS isolation against
    hostile code modifying the interpreter or PyTorch itself.
    """
    import torch
    memo={};storage={};containers=set()
    protected={t.untyped_storage().data_ptr() for t in protected_tensors if t.device.type=='cpu' and t.numel()}
    def visit(value):
        if isinstance(value,torch.Tensor):
            if id(value) in memo:return memo[id(value)]
            if (type(value) is not torch.Tensor or value.device.type!='cpu' or
                value.layout!=torch.strided or value.is_quantized or
                not value.is_contiguous() or value.is_conj() or value.is_neg() or
                value.storage_offset()!=0 or value.stride()!=_canonical_stride(value.shape) or
                value.requires_grad or value.grad_fn is not None):
                raise ValueError('trusted CPU inputs require detached contiguous CPU data tensors; use the original device-input path for views, gradients or GPU preprocessing')
            if value.dtype not in (torch.float16,torch.bfloat16,torch.float32,torch.float64,
                torch.int8,torch.uint8,torch.int16,torch.int32,torch.int64,torch.bool,
                torch.complex64,torch.complex128):
                raise ValueError('unsupported trusted CPU input dtype')
            if value.numel():
                key=value.untyped_storage().data_ptr()
                if key in protected:raise ValueError('CPU input aliases objective state; use the original device-input path')
                if key in storage:raise ValueError('distinct CPU input tensors share storage; preserve aliases with the original device-input path')
                storage[key]=value
            frozen=_CPUInput(value.dtype,tuple(value.shape),value.stride(),bytes(tensor_byte_view(value)))
            memo[id(value)]=frozen
            return frozen
        if isinstance(value,(tuple,list,dict)):
            if type(value) not in (tuple,list,dict):raise ValueError('input container subclasses require the original device-input path')
            if id(value) in containers:raise ValueError('shared or cyclic input containers require the original device-input path')
            containers.add(id(value))
            if isinstance(value,tuple):return tuple(visit(x) for x in value)
            if isinstance(value,list):return [visit(x) for x in value]
            return {key:visit(x) for key,x in value.items()}
        if value is None or type(value) in (int,float,bool):return value
        raise ValueError('unsupported trusted CPU input')
    return visit(args),visit(kwargs)


def transfer_cpu_inputs(args, kwargs, device):
    """Blocking same-dtype copies of the exact hashed bytes; no candidate aliases.

    Read-only buffer views exist only on this trusted stack, for copying. They
    are never delivered to candidate code: even CPU delivery makes a fresh copy.
    CUDA preprocessing, casts and nonblocking source-lifetime assumptions are
    deliberately unsupported. The normal setup synchronization still follows.
    """
    import torch
    import warnings
    device=torch.device(device);memo={}
    if device.type not in {'cpu','cuda'}:raise ValueError('trusted CPU delivery supports CPU and CUDA only')
    def visit(value):
        if isinstance(value,_CPUInput):
            if id(value) in memo:return memo[id(value)]
            if not value.raw:result=torch.empty(value.shape,dtype=value.dtype,device=device)
            else:
                with warnings.catch_warnings():
                    # PyTorch warns because its API can write immutable buffers.
                    # This private view is only read by the blocking copy below.
                    warnings.filterwarnings('ignore',message='The given buffer is not writable.*',category=UserWarning)
                    source=torch.frombuffer(value.raw,dtype=value.dtype).reshape(value.shape)
                result=source.to(device=device,dtype=value.dtype,copy=True,non_blocking=False)
            if (result.dtype!=value.dtype or tuple(result.shape)!=value.shape or
                result.stride()!=value.stride or
                not result.is_contiguous() or result.device.type!=device.type or
                (device.index is not None and result.device.index!=device.index)):
                raise ValueError('trusted input copy changed dtype, shape, layout or device')
            memo[id(value)]=result
            return result
        if isinstance(value,tuple):return tuple(visit(x) for x in value)
        if isinstance(value,list):return [visit(x) for x in value]
        if isinstance(value,dict):return {k:visit(x) for k,x in value.items()}
        return value
    return visit(args),visit(kwargs)
