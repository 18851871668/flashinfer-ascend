"""Exact local selection and BF16 score output."""

from __future__ import annotations

import catlass.tla as tla

from ..quant_lightning_indexer_ltp.stream_topk import _sampled, _stream
from ..quant_lightning_indexer_ltp.topk import TOPK, _LANES, _SIMT_THREADS, _flat

from .kernel import GROUP, PAGE, _visible


@tla.kernel
def qli_dcp_topk(
    keys: tla.Tensor,
    qend: tla.Tensor,
    klen: tla.Tensor,
    global_end: tla.Tensor,
    indices: tla.Tensor,
    scores: tla.Tensor,
    B: tla.Constexpr[int],
    T: tla.Constexpr[int],
    CAP: tla.Constexpr[int],
    PERIOD: tla.Constexpr[int],
    RANK_OFFSET: tla.Constexpr[int],
    INTERLEAVE: tla.Constexpr[int],
):
    # The sampled threshold drives compaction only. The shared helper
    # performs an exact streaming pass when it cannot certify the sample.
    # A 32K row fits in one scan when the candidate buffers reserve 8K
    # entries. Use the larger candidate workspace for other capacities.
    USE_32K_TILE = (
        T == GROUP * B
        and 256 * PAGE <= CAP <= 264 * PAGE
        and PERIOD == 4 * PAGE
        and INTERLEAVE == PAGE
    )
    TILE = 32768 if USE_32K_TILE else 28672
    LIMIT = 8192 if USE_32K_TILE else 10752
    SAMPLE = 1024 if USE_32K_TILE else 4096
    ingress = _flat(tla.allocate(TILE, tla.UInt16, tla.AddressSpace.ub, 256), TILE)
    offsets = _flat(tla.allocate(TILE, tla.UInt16, tla.AddressSpace.ub, 256), TILE)
    values = _flat(tla.allocate(LIMIT, tla.UInt16, tla.AddressSpace.ub, 256), LIMIT)
    members = _flat(tla.allocate(LIMIT, tla.Int32, tla.AddressSpace.ub, 256), LIMIT)
    positions = _flat(tla.allocate(LIMIT, tla.Int16, tla.AddressSpace.ub, 256), LIMIT)
    cdf = _flat(tla.allocate(256, tla.Int16, tla.AddressSpace.ub, 256), 256)
    pivot = _flat(tla.allocate(_LANES, tla.UInt16, tla.AddressSpace.ub, 256), _LANES)
    history_key = _flat(tla.allocate(TOPK, tla.UInt16, tla.AddressSpace.ub, 256), TOPK)
    history_idx = _flat(tla.allocate(TOPK, tla.Int32, tla.AddressSpace.ub, 256), TOPK)
    result_score = _flat(tla.allocate(TOPK, tla.UInt16, tla.AddressSpace.ub, 256), TOPK)

    with tla.vector():
        for row in tla.range(tla.arch.block_idx(), T, tla.arch.block_num()):
            lo = tla.Int32(0)
            hi = tla.Int32(B)
            while lo < hi:
                mid = (lo + hi) // 2
                if qend[mid] <= row:
                    lo = mid + 1
                else:
                    hi = mid
            visible = tla.Int32(0)
            if lo < B:
                actual = klen[lo]
                if actual > 0 and actual <= CAP:
                    upper = global_end[lo] - (qend[lo] - 1 - row)
                    visible = _visible(upper, actual, PERIOD, RANK_OFFSET, INTERLEAVE)
            key_base = row.to(tla.Int64) * tla.Int64(CAP)
            if visible > TOPK:
                if visible > LIMIT:
                    _sampled(
                        keys,
                        key_base,
                        tla.Int32(0),
                        visible,
                        ingress,
                        offsets,
                        values,
                        members,
                        positions,
                        cdf,
                        pivot,
                        history_key,
                        history_idx,
                        TILE,
                        LIMIT,
                        False,
                        offsets,
                        3200,
                        SAMPLE,
                    )
                else:
                    _stream(
                        keys,
                        key_base,
                        tla.Int32(0),
                        visible,
                        ingress,
                        offsets,
                        values,
                        members,
                        positions,
                        cdf,
                        pivot,
                        history_key,
                        history_idx,
                        LIMIT - TOPK,
                        LIMIT,
                    )
            elif visible > 0:
                width = (visible + 15) // 16 * 16
                tla.copy(
                    _flat(history_key.ptr, width), _flat(keys.ptr + key_base, width)
                )
            tla.pipe_barrier(tla.pipes.ALL)
            if visible > TOPK:
                with tla.vec.func(mode="simd"):
                    mask = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.UInt16)
                    sign = tla.full(0x8000, tla.UInt16)
                    inverted = tla.full(0xFFFF, tla.UInt16)
                    for chunk in tla.range(TOPK // _LANES):
                        key = tla.tile_view(
                            history_key, tla.make_shape(_LANES), tla.make_coord(chunk)
                        ).load()
                        flip = tla.where(
                            tla.cmp(key, sign, "ge", mask=mask), sign, inverted
                        )
                        dst = tla.tile_view(
                            result_score, tla.make_shape(_LANES), tla.make_coord(chunk)
                        )
                        dst.store(tla.bitwise_xor(key, flip, mask=mask), mask=mask)
            else:
                with tla.vec.func(mode="simt", thread_block_dim=_SIMT_THREADS):
                    tid, _, _ = tla.arch.thread_idx()
                    for j in tla.range(tid, TOPK, _SIMT_THREADS):
                        idx = tla.Int32(-1)
                        bits = tla.UInt16(0xFF80)
                        if j < visible:
                            idx = j.to(tla.Int32)
                            key = history_key[j]
                            flip = (
                                tla.UInt16(0x8000)
                                if key >= tla.UInt16(0x8000)
                                else tla.UInt16(0xFFFF)
                            )
                            bits = key ^ flip
                        history_idx[j] = idx
                        result_score[j] = bits
            tla.pipe_barrier(tla.pipes.ALL)
            base = row.to(tla.Int64) * tla.Int64(TOPK)
            tla.copy(_flat(indices.ptr + base, TOPK), history_idx)
            tla.copy(_flat(scores.ptr + base, TOPK), result_score)
            tla.pipe_barrier(tla.pipes.ALL)
