"""Exact tensor byte views for integrity hashing, without a redundant bytes copy.

No cached digests: every observation reads the current tensor, including buffers.
The view owns its NumPy/CPU tensor storage until the synchronous hash completes.
"""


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
