"""Native CATLASS MXFP8 LTP entry points for packed PA128 cache pages."""

from __future__ import annotations

import operator

import torch

if __package__:
    from .quant_lightning_indexer_ltp import _PreparedLtp
else:
    from quant_lightning_indexer_ltp import _PreparedLtp


def _pack_mxfp8_inputs(query, kv_cache, weights):
    q, sf = query
    t = q.shape[0] if q.ndim == 4 else 0
    if not t or q.shape != (t, 1, 32, 128) or q.dtype != torch.float8_e4m3fn or not q.is_contiguous():
        raise ValueError("query data must be contiguous E4M3FN [T,1,32,128]")
    if sf.dtype != torch.int16 or sf.shape not in ((t, 1, 32, 2), (t * 32, 2)):
        raise ValueError("query scales must be packed UE8M0 int16 [T,1,32,2] or [T*32,2]")
    if (
        kv_cache.ndim != 4 or kv_cache.shape[0] == 0 or kv_cache.shape[1] != 128
        or kv_cache.shape[2:] != (1, 132) or kv_cache.dtype != torch.uint8
        or kv_cache.stride(1) != 132 or kv_cache.stride(3) != 1
        or kv_cache.stride(0) < kv_cache.shape[1] * 132 or kv_cache.stride(0) % 4
    ):
        raise ValueError("KV must use paged MXFP8 uint8 [P,128,1,132] with page-local data and scales")
    if weights.shape != (t, 32) or weights.dtype != torch.bfloat16 or weights.stride(1) != 1:
        raise ValueError("weights must be BF16 [T,32] with contiguous head rows")
    tensors = (sf, kv_cache, weights)
    if q.device.type != "npu" or any(x.device != q.device for x in tensors):
        raise ValueError("all inputs must be on the same NPU")

    pitch = kv_cache.stride(0)
    p = kv_cache.shape[0]
    k = kv_cache.as_strided(((p - 1) * pitch + 128 * 128,), (1,))
    sk = kv_cache.as_strided(
        ((p - 1) * pitch + 128 * 4,), (1,), kv_cache.storage_offset() + 128 * 128,
    )
    sq = sf.contiguous().view(torch.uint8).reshape(t * 32, 4)
    return q.reshape(t, 32, 128), k, weights.contiguous(), sq, sk, pitch


def prepare_quant_lightning_indexer_ltp_mxfp8(
    query, kv_cache, weights, context_lens, block_table, indices, *,
    max_context_len, topk_mode="auto", reuse_k_8q=False,
):
    """Bind CATLASS Cube MXFP8 score and LTP's exact TopK selector.

    Query is E4M3FN [T,1,32,128] and packed UE8M0 int16 scales
    [T,1,32,2] or [T*32,2]. KV is uint8 [P,128,1,132] with
    [K bytes | scale bytes] per physical page. Context lengths are
    int32 [T,1]. Consecutive rows with the same request ID and
    unit-stride context lengths share their request's page mapping.
    Re-prepare when context lengths, request IDs or block tables change.
    Visible lengths and physical page IDs must fit the supplied bounds.
    """
    max_context_len = operator.index(max_context_len)
    q, k, weights, sq, sk, pitch = _pack_mxfp8_inputs(query, kv_cache, weights)
    t = q.shape[0]
    if context_lens.shape != (t, 1) or context_lens.dtype != torch.int32 or not context_lens.is_contiguous():
        raise ValueError("context_lens must be contiguous int32 [T,1]")
    if block_table.ndim != 2 or block_table.shape[0] != t or block_table.dtype != torch.int32 or block_table.stride(1) != 1:
        raise ValueError("block_table must have T int32 rows with contiguous pages")
    if indices.shape != (t,) or indices.dtype != torch.int32 or not indices.is_contiguous():
        raise ValueError("indices must be contiguous int32 request IDs [T]")
    if not 0 < max_context_len <= block_table.shape[1] * kv_cache.shape[1]:
        raise ValueError("max_context_len must be positive and fit the page table")
    tensors = (context_lens, block_table, indices)
    if q.device.type != "npu" or any(x.device != q.device for x in tensors):
        raise ValueError("all inputs must be on the same NPU")

    with torch.npu.device(q.device):
        # Compact causal runs into the existing LTP qend/klen ABI.
        end = context_lens[:, 0]
        boundary = (indices[:-1] != indices[1:]) | (end[:-1] + 1 != end[1:])
        last = torch.cat((boundary, torch.ones(1, dtype=torch.bool, device=q.device)))
        last = last.nonzero().flatten()
        qend = (last + 1).to(torch.int32)
        klen = end.index_select(0, last)
        table = block_table.index_select(0, last)
        capacity = (max_context_len + 127) // 128 * 128

        packed = (q, k, weights, sq, sk, qend, klen, table)
        return _PreparedLtp(
            packed, qend.numel(), t, capacity, topk_mode=topk_mode,
            reuse_k_8q=reuse_k_8q, mx_page_stride=pitch,
        )


def quant_lightning_indexer_ltp_mxfp8(
    query, kv_cache, weights, context_lens, block_table, indices, *,
    max_context_len, topk_mode="auto", reuse_k_8q=False,
):
    """Return logical int32 indices [T,1,2048] with -1 padding."""
    return prepare_quant_lightning_indexer_ltp_mxfp8(
        query, kv_cache, weights, context_lens, block_table, indices,
        max_context_len=max_context_len, topk_mode=topk_mode, reuse_k_8q=reuse_k_8q,
    )()
