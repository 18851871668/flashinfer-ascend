# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# See the License for the specific language governing permissions and limitations under the License.

"""Exact radix cutoff shared by the streaming LTP selector."""

from __future__ import annotations

import catlass.tla as tla

if __package__:
    from .topk import TOPK, _LANES, _cdf, _rank_bin
else:
    from topk import TOPK, _LANES, _cdf, _rank_bin

@tla.jit
def _radix_cutoff(merge, cdf, positions, length, pivot, target_k, EMIT: tla.Constexpr[bool]):
    """Emit > cutoff, then == cutoff in candidate order; consume only TOPK."""
    with tla.vec.func(mode="simd"):
        hi0, hi1 = _cdf(merge, length, None, False)
        mask, _ = tla.update_mask(_LANES, tla.Int16)
        lane = tla.arange(0, order="increase", dtype=tla.Int16)
        upper = tla.add(lane, tla.full(_LANES, tla.Int16), mask=mask)
        rank = tla.full((length - target_k + 1).to(tla.Int16), tla.Int16)
        high = tla.full(_rank_bin(hi0, hi1, rank, lane, upper, mask), tla.Int16)
        prev_bin = tla.sub(high, tla.full(1, tla.Int16), mask=mask)
        zero = tla.full(0, tla.Int16)
        prev0 = tla.where(tla.cmp(lane, prev_bin, "eq"), hi0, zero).reduce(
            tla.ReductionOp.ADD, mask=mask
        )
        prev1 = tla.where(tla.cmp(upper, prev_bin, "eq"), hi1, zero).reduce(
            tla.ReductionOp.ADD, mask=mask
        )
        low_rank = tla.sub(rank, tla.full(tla.add(prev0, prev1), tla.Int16), mask=mask)
        target = tla.bitwise_or(high, tla.shift_left(high, 8)).bitcast(tla.UInt8)
        lo0, lo1 = _cdf(merge, length, target, True)
        low = tla.full(_rank_bin(lo0, lo1, low_rank, lane, upper, mask), tla.Int16)
        cutoff = tla.bitwise_or(tla.shift_left(high, 8), low).bitcast(tla.UInt16)

        pivot.store(cutoff)

        if tla.const_expr(EMIT):
            # The cursor is shared by both passes. `positions` has room for every
            # candidate, including the all-tied case; only the first TOPK are read.
            dst = tla.tile_view(positions, tla.make_shape(_LANES), tla.make_coord(0))
            store = tla.params.UnalignStoreParams(
                post_mode=tla.params.PostMode.POST_MODE_UPDATE_NBYTES
            )
            tla.arch.clear_ar()
            for match in tla.range_constexpr(2):
                for chunk in tla.range(0, (length + _LANES - 1) // _LANES, 1):
                    keys = tla.tile_view(merge, tla.make_shape(_LANES), tla.make_coord(chunk)).load()
                    start = chunk * _LANES
                    ids = tla.arange(start, order="increase", dtype=tla.Int16)
                    width = length - start
                    if width > _LANES:
                        width = tla.Int32(_LANES)
                    valid, _ = tla.update_mask(width, tla.Int16)
                    if tla.const_expr(match == 0):
                        keep = tla.cmp(keys, cutoff, "gt")
                    else:
                        keep = tla.cmp(keys, cutoff, "eq")
                    packed = tla.squeeze(ids, tla.bitwise_and(keep, valid), record_nbytes=True)
                    dst.store(packed, store)
            tla.local_mem_bar(tla.params.MemType.VEC_ALL, tla.params.MemType.VEC_ALL)
    tla.pipe_barrier(tla.pipes.ALL)
