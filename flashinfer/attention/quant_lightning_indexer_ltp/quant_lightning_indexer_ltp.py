# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# See the License for the specific language governing permissions and limitations under the License.

"""LTP: per-token FP8 lightning indexer for packed Q and PA128 K."""

import operator
from threading import Lock

import catlass.tla as tla
import torch

PAGE = 128
HEADS = 32
DIM = 128
TOPK = 2048
CUBE_WORKERS = 32

_ARTIFACT_CACHE = {}
_COMPILE_LOCK = Lock()


def _view(tensor, dtype=None, *, paged=False):
    storage = tensor if dtype is None else tensor.view(torch.int8)
    # Paged kernels use the DLPack base pointer and address each page explicitly.
    view = tla.from_dlpack(
        storage, layout_tag=tla.arch.RowMajor, element_type=dtype,
        origin_shape=tuple(storage.shape) if paged else None,
    )
    view._torch_storage = storage
    return view


def _validate_page_layout(name, tensor):
    # Both PA128 layouts have a single KV head. Ignore its singleton stride.
    if (
        tensor.stride(1) != tensor.shape[-1]
        or (tensor.shape[-1] > 1 and tensor.stride(-1) != 1)
        or (tensor.shape[0] > 1 and tensor.stride(0) <= 0)
    ):
        raise ValueError(
            f"{name} pages must be internally contiguous with a positive page stride"
        )


def _dimensions(q, k, weights, q_scale, k_scale, qend, klen, block_table, max_kv_len):
    if q.ndim != 3 or tuple(q.shape[1:]) != (HEADS, DIM):
        raise ValueError("query must have shape [T,32,128]")
    if k.ndim != 4 or tuple(k.shape[1:]) != (PAGE, 1, DIM) or k.shape[0] < 1:
        raise ValueError("key must have shape [P,128,1,128] with P > 0")
    if block_table.ndim != 2 or not 1 <= block_table.shape[1] <= 8256:
        raise ValueError("block_table must have shape [B, pages], 1 <= pages <= 8256")
    t, b = int(q.shape[0]), int(block_table.shape[0])
    if not 1 <= t <= 256 or not 1 <= b <= 64:
        raise ValueError("LTP supports 1 <= T <= 256 and 1 <= B <= 64")
    if q.device.type != "npu":
        raise ValueError("LTP requires an Ascend 950 NPU")
    for name, tensor, shape, dtype in (
        ("query", q, (t, HEADS, DIM), torch.float8_e4m3fn),
        ("key", k, k.shape, torch.float8_e4m3fn),
        ("weights", weights, (t, HEADS), torch.bfloat16),
        ("q_scale", q_scale, (t, HEADS), torch.float32),
        ("k_scale", k_scale, (k.shape[0], PAGE, 1), torch.float32),
        ("actual_seq_lengths_query", qend, (b,), torch.int32),
        ("actual_seq_lengths_key", klen, (b,), torch.int32),
        ("block_table", block_table, block_table.shape, torch.int32),
    ):
        if tensor.shape != shape or tensor.dtype != dtype:
            raise ValueError(f"{name} must have shape {tuple(shape)} and dtype {dtype}")
        if tensor.device != q.device:
            raise ValueError(f"{name} must be on {q.device}")
        if name in ("key", "k_scale"):
            _validate_page_layout(name, tensor)
        elif not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous on {q.device}")

    capacity = int(block_table.shape[1]) * PAGE
    if max_kv_len is not None:
        bound = operator.index(max_kv_len)
        if not 0 <= bound <= capacity:
            raise ValueError("max_kv_len must be between zero and the page table capacity")
        capacity = max(PAGE, (bound + PAGE - 1) // PAGE * PAGE)
    return b, t, capacity


def _kernels():
    if __package__:
        from .kernel import qli_ltp_score
        from .stream_topk import qli_stream
        from .topk import compile_qli_ltp_topk, qli_ltp_topk_merge, qli_ltp_topk_split
    else:
        from kernel import qli_ltp_score
        from stream_topk import qli_stream
        from topk import compile_qli_ltp_topk, qli_ltp_topk_merge, qli_ltp_topk_split
    return (qli_ltp_score, compile_qli_ltp_topk, qli_ltp_topk_split,
            qli_ltp_topk_merge, qli_stream)


def _topk_splits(rows, capacity):
    # Tune for the model's 128K cache extent. For smaller extents the merge
    # costs more than it saves, and for larger row counts AIVs are already busy.
    if capacity != 131072 or rows > 32:
        return 1
    if rows <= 8:
        return 8
    if rows <= 16:
        return 4
    return 2


_STREAM_EXPECTED = 3200
_STREAM_SAMPLE = 4096


def _split_capacity(b, capacity):
    # B=1..2 have only 4/8 query rows. An 8-way partial TopK beats one
    # full 128K scan there, so keep the heuristic in split/merge mode.
    if b < 3 and 131072 <= capacity <= 131200:
        return 131072
    return capacity


def _stream_plan(b, rows, capacity):
    # A partial plus merge in one launch uses the idle AIVs at small batch.
    # A vLLM tail page can round the 128K cache bound up to 131200.
    if not 131072 <= capacity <= 131200:
        return None
    if b <= 2:
        return (8, 16384, 16384) if rows == 4 * b else None

    splits = _topk_splits(rows, 131072)
    if splits > 4:
        # Preserve dispatch for ragged batches with very few query rows.
        if capacity == 131072:
            return None
        splits = 1
    if b <= 4:
        return splits, 32768, 8960
    return splits, 28672, 10752


class _PreparedLtp:
    def __init__(self, inputs, b, t, capacity, topk_mode="auto", *, reuse_k_8q=False, mx_page_stride=None):
        q, k, weights, q_scale, k_scale, qend, klen, block_table = inputs
        self.device = q.device
        self.inputs = inputs
        self.rows = t
        key_stride = k.stride(0)
        scale_stride = k_scale.stride(0)
        if topk_mode not in ("auto", "split_merge", "stream"):
            raise ValueError("topk_mode must be 'auto', 'split_merge' or 'stream'")
        self.stream_plan = _stream_plan(b, t, capacity) if topk_mode != "split_merge" else None
        if topk_mode == "stream" and self.stream_plan is None:
            raise ValueError("no stream TopK plan for this query shape and KV capacity")
        self.splits = (self.stream_plan[0] if self.stream_plan is not None
                       else _topk_splits(t, _split_capacity(b, capacity)))
        self.topk_mode = "stream" if self.stream_plan is not None else "split_merge"
        with torch.npu.device(q.device):
            self.keys = torch.empty((t, capacity), device=q.device, dtype=torch.uint16)
            self.output = torch.empty((t, 1, TOPK), device=q.device, dtype=torch.int32)
            qend_view, klen_view, keys_view = map(_view, (qend, klen, self.keys))
            if mx_page_stride is None:
                self.score_args = (
                    _view(q.view(t * HEADS, DIM), tla.Float8E4M3FN),
                    _view(k.view(k.shape[0], PAGE * DIM), tla.Float8E4M3FN, paged=True),
                    _view(weights), _view(q_scale), _view(k_scale.view(k.shape[0], PAGE), paged=True),
                    qend_view, klen_view, _view(block_table), keys_view,
                )
            else:
                self.score_args = (
                    _view(q.view(t * HEADS, DIM), tla.Float8E4M3FN),
                    _view(k, tla.Float8E4M3FN),
                    _view(weights),
                    _view(q_scale, tla.Float8E8M0),
                    _view(k_scale, tla.Float8E8M0),
                    qend_view, klen_view, _view(block_table), keys_view,
                )
            self.topk_args = keys_view, qend_view, klen_view, _view(self.output.view(t, TOPK))
            self.partial = ()
            if self.topk_mode == "stream":
                shape = (t * self.splits, TOPK)
                self.partial = (
                    torch.empty(shape, device=q.device, dtype=torch.uint16),
                    torch.empty(shape, device=q.device, dtype=torch.int32),
                    torch.empty((t * self.splits, 8), device=q.device, dtype=torch.int32),
                )
                self.partial_args = tuple(map(_view, self.partial))
                self.stream_args = (*self.topk_args, *self.partial_args)
            elif self.splits > 1:
                shape = (t * self.splits, TOPK)
                self.partial = (
                    torch.empty(shape, device=q.device, dtype=torch.uint16),
                    torch.empty(shape, device=q.device, dtype=torch.int32),
                )
                self.partial_args = tuple(map(_view, self.partial))
                self.stream_args = ()
            cache_key = (q.device, b, t, int(k.shape[0]), int(block_table.shape[1]),
                         capacity, self.topk_mode, self.stream_plan, key_stride, scale_stride, mx_page_stride, reuse_k_8q)
            with _COMPILE_LOCK:
                artifacts = _ARTIFACT_CACHE.get(cache_key)
                if artifacts is None:
                    score, compile_topk, split, merge, stream_kernel = _kernels()
                    options = "--npu-arch 3510"
                    score_artifact = None
                    if capacity > TOPK:
                        score_config = (key_stride, scale_stride)
                        if mx_page_stride is not None:
                            from .kernel_mxfp8 import qli_ltp_score_mxfp8 as score

                            score_config = (reuse_k_8q, mx_page_stride)
                        score_artifact = tla.compile(
                            score, *self.score_args, b, t, capacity, CUBE_WORKERS,
                            *score_config,
                            options=options,
                        )
                    split_artifact = None
                    if self.topk_mode == "stream":
                        splits, tile, limit = self.stream_plan
                        mode = 5 if splits > 1 else 1
                        topk_artifact = tla.compile(
                            stream_kernel, *self.stream_args,
                            b, t, capacity, splits, tile, limit, mode,
                            _STREAM_EXPECTED, _STREAM_SAMPLE, options=options,
                        )
                    elif self.splits > 1:
                        split_artifact = tla.compile(
                            split, *self.topk_args[:3], *self.partial_args,
                            b, t, capacity, self.splits, options=options,
                        )
                        topk_artifact = tla.compile(
                            merge, *self.topk_args[1:3], *self.partial_args, self.topk_args[3],
                            b, t, capacity, self.splits, options=options,
                        )
                    else:
                        topk_artifact = compile_topk(*self.topk_args, b, t, capacity)
                    artifacts = score_artifact, split_artifact, topk_artifact
                    _ARTIFACT_CACHE[cache_key] = artifacts
            self.score, self.topk_split, self.topk = artifacts

    def __call__(self, *, stream=None):
        with torch.npu.device(self.device):
            stream = torch.npu.current_stream(self.device) if stream is None else stream
            if stream.device != self.device:
                raise ValueError("stream must be on the input device")
            # TLA launches use raw pointers; let the allocator track their async use.
            for tensor in (*self.inputs, self.keys, self.output, *self.partial):
                tensor.record_stream(stream)
            if self.score is not None:
                self.score(*self.score_args, block_num=CUBE_WORKERS, stream=stream.npu_stream)
            block_num = min(self.rows, 64)
            if self.topk_mode == "stream":
                self.topk(*self.stream_args, block_num=min(self.rows * self.splits, 64),
                          stream=stream.npu_stream)
            elif self.topk_split is not None:
                self.topk_split(*self.topk_args[:3], *self.partial_args,
                                block_num=min(self.rows * self.splits, 64), stream=stream.npu_stream)
                self.topk(*self.topk_args[1:3], *self.partial_args, self.topk_args[3],
                          block_num=block_num, stream=stream.npu_stream)
            else:
                self.topk(*self.topk_args, block_num=block_num, stream=stream.npu_stream)
            return self.output


def prepare_quant_lightning_indexer_ltp(
    q, k, weights, q_scale, k_scale, actual_seq_lengths_query,
    actual_seq_lengths_key, block_table, *, max_kv_len=None, topk_mode="auto",
):
    """Bind buffers and compile once for repeated launches on a single stream.

    The returned callable reuses its workspace and output. Do not overlap calls
    on different streams or keep the output across another call without copying.
    Update metadata in place before launching; no sequence values are cached.
    Key and key-scale pages may have independent leading strides. Each page
    must be internally contiguous, and the strides stay fixed across replays.
    """
    inputs = (q, k, weights, q_scale, k_scale, actual_seq_lengths_query,
              actual_seq_lengths_key, block_table)
    b, t, capacity = _dimensions(*inputs, max_kv_len)
    return _PreparedLtp(inputs, b, t, capacity, topk_mode=topk_mode)


def quant_lightning_indexer_ltp(
    q, k, weights, q_scale, k_scale, actual_seq_lengths_query,
    actual_seq_lengths_key, block_table, *, max_kv_len=None, stream=None,
    topk_mode="auto",
):
    """Return unsorted int32 [T,1,2048] logical indices, padded with -1.

    The query lengths are nondecreasing cumulative ends, ending at T. The
    per-batch key lengths are actual token counts; live page table entries must
    index the physical page pool. These are device-side input preconditions.
    Key and key-scale pages may have independent leading strides.
    `max_kv_len` is an optional known upper bound for every actual K length. It
    limits workspace after rounding to 128 tokens; it does not mask or truncate K.
    """
    prepared = prepare_quant_lightning_indexer_ltp(
        q, k, weights, q_scale, k_scale, actual_seq_lengths_query,
        actual_seq_lengths_key, block_table, max_kv_len=max_kv_len,
        topk_mode=topk_mode,
    )
    return prepared(stream=stream)


__all__ = ["prepare_quant_lightning_indexer_ltp", "quant_lightning_indexer_ltp"]
