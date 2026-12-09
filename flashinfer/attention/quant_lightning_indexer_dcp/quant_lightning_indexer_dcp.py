"""Device-side causal selection for TND queries and a local PA128 cache."""

import operator
from threading import Lock

import catlass.tla as tla
import torch

from ..quant_lightning_indexer_ltp.quant_lightning_indexer_ltp import (
    _validate_page_layout,
    _view,
)
from .kernel import DIM, HEADS, PAGE, qli_dcp_score
from .topk import TOPK, qli_dcp_topk

_WORKERS = 32
_ARTIFACTS = {}
_COMPILE_LOCK = Lock()


class _PreparedDcp:
    def __init__(self, inputs, capacity, geometry, fixpipe_bf16):
        q, k, weights, sq, sk, cu_q, lengths, table, upper = inputs
        rows, batches = q.shape[0], table.shape[0]
        self.device = q.device
        self.rows = rows
        self.inputs = inputs
        key_stride = k.stride(0)
        scale_stride = sk.stride(0)
        with torch.npu.device(self.device):
            self.keys = torch.empty(
                (rows, capacity), dtype=torch.uint16, device=self.device
            )
            self.output = (
                torch.empty((rows, 1, TOPK), dtype=torch.int32, device=self.device),
                torch.empty((rows, 1, TOPK), dtype=torch.bfloat16, device=self.device),
            )
            ends, local, global_end, keys = map(
                _view, (cu_q[1:], lengths, upper, self.keys)
            )
            self.score_args = (
                _view(q.view(-1, DIM), tla.Float8E4M3FN),
                _view(k.view(-1, PAGE * DIM), tla.Float8E4M3FN, paged=True),
                _view(weights),
                _view(sq),
                _view(sk.view(-1, PAGE), paged=True),
                ends,
                local,
                global_end,
                _view(table),
                keys,
            )
            indices, scores = self.output
            self.topk_args = (
                keys,
                ends,
                local,
                global_end,
                _view(indices.view(rows, TOPK)),
                _view(scores.view(torch.uint16).view(rows, TOPK)),
            )
            cache_key = (
                self.device,
                batches,
                rows,
                k.shape[0],
                table.shape[1],
                capacity,
                geometry,
                fixpipe_bf16,
                key_stride,
                scale_stride,
            )
            with _COMPILE_LOCK:
                artifacts = _ARTIFACTS.get(cache_key)
                if artifacts is None:
                    options = "--npu-arch 3510"
                    artifacts = (
                        tla.compile(
                            qli_dcp_score,
                            *self.score_args,
                            batches,
                            rows,
                            capacity,
                            _WORKERS,
                            *geometry,
                            fixpipe_bf16,
                            key_stride,
                            scale_stride,
                            options=options,
                        ),
                        tla.compile(
                            qli_dcp_topk,
                            *self.topk_args,
                            batches,
                            rows,
                            capacity,
                            *geometry,
                            options=options,
                        ),
                    )
                    _ARTIFACTS[cache_key] = artifacts
            self.score, self.topk = artifacts

    def __call__(self, *, stream=None):
        with torch.npu.device(self.device):
            stream = torch.npu.current_stream(self.device) if stream is None else stream
            if stream.device != self.device:
                raise ValueError("stream must be on the input device")
            for tensor in (*self.inputs, self.keys, *self.output):
                tensor.record_stream(stream)
            self.score(*self.score_args, block_num=_WORKERS, stream=stream.npu_stream)
            self.topk(
                *self.topk_args, block_num=min(self.rows, 64), stream=stream.npu_stream
            )
            return self.output


def prepare_quant_lightning_indexer_dcp(
    query,
    key,
    weights,
    query_dequant_scale,
    key_dequant_scale,
    cu_seqlens_q,
    seqused_k,
    block_table,
    causal_seqlens_kv_global,
    *,
    cp_world,
    cp_rank,
    cp_kv_cache_interleave_size,
    topk=TOPK,
    max_kv_len=None,
    fixpipe_bf16=False,
):
    """Compile and bind reusable output and workspace for one stream.

    All tensors are on one NPU. Key and key-scale pages may have independent
    leading strides that stay fixed across replays. Each page is internally
    contiguous, and all other tensors are contiguous. Prefix sums start at zero,
    end at T, and can repeat for empty requests. Device metadata must contain
    nonnegative lengths and in-range physical pages for all live entries. max_kv_len, when
    provided, must bound every local length. Update metadata in place between
    calls. Copy outputs before calling again when their contents must survive.

    fixpipe_bf16 rounds post-ReLU QK to BF16 before FP32 reduction. It can
    change scores and selected indices near the cutoff.
    """
    if query.ndim != 3 or query.shape[1:] != (HEADS, DIM):
        raise ValueError("query must have shape [T,32,128]")
    if key.ndim != 4 or key.shape[1:] != (PAGE, 1, DIM) or not key.shape[0]:
        raise ValueError("key must have shape [P,128,1,128] with P > 0")
    if block_table.ndim != 2 or not 1 <= block_table.shape[1] <= 8256:
        raise ValueError(
            "block_table must have shape [B,pages] with 1 <= pages <= 8256"
        )
    rows, batches = query.shape[0], block_table.shape[0]
    if not 1 <= rows <= 256 or not 1 <= batches <= 64:
        raise ValueError("DCP supports 1 <= T <= 256 and 1 <= B <= 64")
    if query.device.type != "npu":
        raise ValueError("DCP requires an Ascend 950 NPU")
    if operator.index(topk) != TOPK:
        raise ValueError("DCP supports topk=2048")
    world, rank, interleave = map(
        operator.index, (cp_world, cp_rank, cp_kv_cache_interleave_size)
    )
    if not 0 <= rank < world or not 1 <= interleave or world * interleave > 2**31 - 1:
        raise ValueError(
            "DCP requires 0 <= cp_rank < cp_world and a positive int32 interleave period"
        )
    specs = (
        ("query", query, query.shape, torch.float8_e4m3fn),
        ("key", key, key.shape, torch.float8_e4m3fn),
        ("weights", weights, (rows, HEADS), torch.float32),
        ("query_dequant_scale", query_dequant_scale, (rows, HEADS), torch.float32),
        (
            "key_dequant_scale",
            key_dequant_scale,
            (key.shape[0], PAGE, 1),
            torch.float32,
        ),
        ("cu_seqlens_q", cu_seqlens_q, (batches + 1,), torch.int32),
        ("seqused_k", seqused_k, (batches,), torch.int32),
        ("block_table", block_table, block_table.shape, torch.int32),
        ("causal_seqlens_kv_global", causal_seqlens_kv_global, (batches,), torch.int32),
    )
    for name, tensor, shape, dtype in specs:
        if tensor.shape != shape or tensor.dtype != dtype:
            raise ValueError(f"{name} must have shape {tuple(shape)} and dtype {dtype}")
        if tensor.device != query.device:
            raise ValueError(f"{name} must be on {query.device}")
        if name in ("key", "key_dequant_scale"):
            _validate_page_layout(name, tensor)
        elif not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous on {query.device}")

    capacity = block_table.shape[1] * PAGE
    if max_kv_len is not None:
        bound = operator.index(max_kv_len)
        if not 0 <= bound <= capacity:
            raise ValueError(
                "max_kv_len must be between zero and the page table capacity"
            )
        capacity = max(PAGE, (bound + PAGE - 1) // PAGE * PAGE)
    inputs = tuple(spec[1] for spec in specs)
    return _PreparedDcp(
        inputs,
        capacity,
        (world * interleave, rank * interleave, interleave),
        bool(fixpipe_bf16),
    )


def quant_lightning_indexer_dcp(
    query,
    key,
    weights,
    query_dequant_scale,
    key_dequant_scale,
    cu_seqlens_q,
    seqused_k,
    block_table,
    causal_seqlens_kv_global,
    *,
    cp_world,
    cp_rank,
    cp_kv_cache_interleave_size,
    topk=TOPK,
    max_kv_len=None,
    fixpipe_bf16=False,
    stream=None,
):
    """Return unsorted local INT32 indices and BF16 scores, both [T,1,2048].

    Key and key-scale pages may have independent leading strides.
    """
    prepared = prepare_quant_lightning_indexer_dcp(
        query,
        key,
        weights,
        query_dequant_scale,
        key_dequant_scale,
        cu_seqlens_q,
        seqused_k,
        block_table,
        causal_seqlens_kv_global,
        cp_world=cp_world,
        cp_rank=cp_rank,
        cp_kv_cache_interleave_size=cp_kv_cache_interleave_size,
        topk=topk,
        max_kv_len=max_kv_len,
        fixpipe_bf16=fixpipe_bf16,
    )
    return prepared(stream=stream)
