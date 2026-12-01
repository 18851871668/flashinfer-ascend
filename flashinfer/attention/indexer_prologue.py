"""Rich IndexerPrologue entry points that are not schema-generated.

The weight preparation helper is a plain, explicit TorchNPU call. It owns no
cache and is never consulted by a forward; callers decide when to run it.
"""

DIM_Q = 32 * 128
DIM_QR = 1280


K_CACHE_LAST_DIM = 128
K_ROPE_DIM = 64


def _dtype_name(tensor):
    return str(tensor.dtype).removeprefix("torch.")


def _validate_cache(torch, tensor, name, dtype, last_dim):
    if _dtype_name(tensor) != dtype:
        raise ValueError("%s must be %s" % (name, dtype))
    if len(tensor.shape) != 4 or int(tensor.shape[2]) != 1 or int(tensor.shape[3]) != last_dim:
        raise ValueError("%s must have shape [NB,NS,1,%d]" % (name, last_dim))
    strides = tuple(int(value) for value in tensor.stride())
    if strides[-1] != 1:
        raise ValueError("%s requires a contiguous last axis" % name)
    if any(value < 0 for value in strides):
        raise ValueError("%s strides must be nonnegative" % name)
    for size, stride in zip(tensor.shape, strides):
        if int(size) > 1 and stride <= 0:
            raise ValueError(
                "%s requires positive strides on non-singleton dimensions" % name)
    blocks, slots = int(tensor.shape[0]), int(tensor.shape[1])
    if blocks * slots > 1:
        block_stride, slot_stride = strides[0], strides[1]
        slot_span = int(tensor.shape[3])
        # Positive strides do not imply disjoint slots. Accept the two
        # block-major/column-major families whose slot intervals are provably
        # disjoint; reject interleaved geometries that would race across AIVs.
        block_major = ((slots == 1 or slot_stride >= slot_span) and
                       (blocks == 1 or block_stride >= (slots - 1) * slot_stride + slot_span))
        slot_major = ((blocks == 1 or block_stride >= slot_span) and
                      (slots == 1 or slot_stride >= (blocks - 1) * block_stride + slot_span))
        if not (block_major or slot_major):
            raise ValueError(
                "%s block/slot strides overlap distinct physical slots" % name)
    span = int(tensor.storage_offset())
    for size, stride in zip(tensor.shape, strides):
        if int(size) > 1:
            span += (int(size) - 1) * stride
    if span >= int(tensor.untyped_storage().nbytes()) // tensor.element_size():
        raise ValueError("%s exceeds its storage span" % name)
    return int(tensor.shape[0]), int(tensor.shape[1])


def _ensure_nd(tensor, name):
    """Relabel an already-ND physical Tensor as ND without copying storage."""
    import torch_npu

    if torch_npu.get_npu_format(tensor) == 2:
        return tensor
    if not tensor.is_contiguous():
        raise ValueError("%s must be physical ND (no relabel without a copy)" % name)
    converted = torch_npu.npu_format_cast(tensor, 2)
    if (torch_npu.get_npu_format(converted) != 2
            or converted.data_ptr() != tensor.data_ptr()
            or converted.untyped_storage().data_ptr()
            != tensor.untyped_storage().data_ptr()):
        raise ValueError("%s format relabel would copy storage" % name)
    return converted


def validate_indexer_prologue_k_static(
        latent, w_k, norm_weight_k, rope_sin, rope_cos, cache_index, kv_cache,
        kv_scale_cache, norm_eps, *, check_device=True):
    """Static shape/dtype/stride contract; never reads slot values."""
    import math
    import torch

    tensors = (latent, w_k, norm_weight_k, rope_cos, rope_sin, cache_index,
               kv_cache, kv_scale_cache)
    if any(not isinstance(tensor, torch.Tensor) for tensor in tensors):
        raise TypeError("IndexerPrologueK requires torch.Tensor arguments")
    if check_device:
        backend = torch._C._get_privateuse1_backend_name()
        if any(tensor.device.type != backend for tensor in tensors):
            raise ValueError("IndexerPrologueK requires NPU Tensors")
        if any(tensor.device != latent.device for tensor in tensors):
            raise ValueError("IndexerPrologueK Tensors must share one device")
    if len(latent.shape) != 2 or int(latent.shape[1]) != 512:
        raise ValueError("latent must be [T,512]")
    tokens = int(latent.shape[0])
    if _dtype_name(latent) != "bfloat16" or _dtype_name(w_k) != "bfloat16":
        raise ValueError("latent and w_k must be bfloat16")
    if tuple(w_k.shape) != (128, 512):
        raise ValueError("w_k must be [128,512]")
    if _dtype_name(norm_weight_k) not in ("bfloat16", "float32"):
        raise ValueError("norm_weight_k must be bfloat16 or float32")
    if tuple(norm_weight_k.shape) != (128,):
        raise ValueError("norm_weight_k must contain 128 elements")
    if _dtype_name(rope_sin) != "float32" or _dtype_name(rope_cos) != "float32":
        raise ValueError("rope_sin and rope_cos must be float32")
    if tuple(rope_sin.shape) != (tokens, 1, 1, K_ROPE_DIM):
        raise ValueError("rope_sin must be [T,1,1,64]")
    if tuple(rope_cos.shape) != (tokens, 1, 1, K_ROPE_DIM):
        raise ValueError("rope_cos must be [T,1,1,64]")
    if _dtype_name(cache_index) != "int32" or tuple(cache_index.shape) != (tokens, 2):
        raise ValueError("cache_index must be int32 [T,2]")
    blocks, slots = _validate_cache(torch, kv_cache, "kv_cache", "int8", K_CACHE_LAST_DIM)
    scale_blocks, scale_slots = _validate_cache(
        torch, kv_scale_cache, "kv_scale_cache", "float16", 1)
    if (blocks, slots) != (scale_blocks, scale_slots):
        raise ValueError("kv_cache and kv_scale_cache must share [NB,NS]")
    if isinstance(norm_eps, bool) or not isinstance(norm_eps, (int, float)):
        raise ValueError("norm_eps must be a finite positive float")
    import struct
    value = float(norm_eps)
    narrowed = struct.unpack("<f", struct.pack("<f", value))[0]
    if not math.isfinite(value) or value <= 0 or not math.isfinite(narrowed) or narrowed <= 0:
        raise ValueError(
            "norm_eps must remain finite and positive after binary32 narrowing")
    return tokens, blocks, slots


def _validate_slots(cache_index, blocks, slots):
    values = cache_index.detach().cpu().tolist()
    for row, pair in enumerate(values):
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError("cache_index row %d must contain [block_id,block_offset]" % row)
        block, slot = int(pair[0]), int(pair[1])
        if block == -1 and slot == -1:
            continue
        if block < 0 or slot < 0:
            raise ValueError("cache_index row %d has an unsupported negative address" % row)
        if block >= blocks or slot >= slots:
            raise ValueError("cache_index row %d is outside [NB,NS]" % row)


def validate_indexer_prologue_k_call(
        latent, w_k, norm_weight_k, rope_sin, rope_cos, cache_index, kv_cache,
        kv_scale_cache, norm_eps):
    """Shared eager/meta/direct contract for the rich K entry.

    Returns None for T=0 after static checks; otherwise validates the slot
    values before any AOT load or native dispatch.
    """
    tokens, blocks, slots = validate_indexer_prologue_k_static(
        latent, w_k, norm_weight_k, rope_sin, rope_cos, cache_index, kv_cache,
        kv_scale_cache, norm_eps)
    if tokens == 0:
        return None
    import torch_npu
    if torch_npu.npu.is_current_stream_capturing():
        # Capture cannot read slot values on the host. The kernel already
        # treats (-1,-1) as padding; invalid addresses remain outside the
        # supported input domain.
        return tokens
    _validate_slots(cache_index, blocks, slots)
    return tokens


def indexer_prologue_k(
        latent, w_k, norm_weight_k, rope_sin, rope_cos, cache_index, kv_cache,
        kv_scale_cache, norm_eps=1e-6, kernel_id=None, backend=None):
    """Mutate caller-owned K/scale caches in place; return None.

    ``T=0`` performs only static checks and returns without touching the AOT
    package or reading slot values. Padding is exactly ``[-1,-1]``. Independent
    block/slot strides and exact cache aliases are preserved; duplicate valid
    slots are outside the supported input domain and are not checked here.
    """
    import torch

    # Generic harnesses pass routing hints to every public facade. This rich
    # mutation facade owns its dispatch (the registered Torch schema), so the
    # hints are accepted for ABI compatibility and intentionally unused.
    del kernel_id, backend
    tokens = validate_indexer_prologue_k_static(
        latent, w_k, norm_weight_k, rope_sin, rope_cos, cache_index, kv_cache,
        kv_scale_cache, norm_eps)[0]
    if tokens == 0:
        return None
    from flashinfer.aclnn._ops import ensure_registered
    ensure_registered()
    # The direct dispatch repeats the static/T0/graph/slot contract and owns
    # the no-copy ND relabel, so both entry paths cannot drift.
    torch.ops.flashinfer.indexer_prologue_k(
        latent, w_k, norm_weight_k, rope_sin, rope_cos, cache_index,
        kv_cache, kv_scale_cache, float(norm_eps))
    return None
