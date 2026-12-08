# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# See the License for the specific language governing permissions and limitations under the License.

"""Exact streaming selector for the LTP BF16 rank keys."""

from __future__ import annotations

import catlass.tla as tla

if __package__:
    from .radix_cutoff import _radix_cutoff
    from .topk import (
        TOPK,
        _LANES,
        _SIMT_THREADS,
        _copy_short_piece,
        _flat,
        _piece_count,
        _piece_span,
        _radix_select,
        _row_visible,
        _short_row,
    )
else:
    from radix_cutoff import _radix_cutoff
    from topk import (
        TOPK,
        _LANES,
        _SIMT_THREADS,
        _copy_short_piece,
        _flat,
        _piece_count,
        _piece_span,
        _radix_select,
        _row_visible,
        _short_row,
    )


@tla.jit
def _scan(ingress, positions, pivot, count):
    with tla.vec.func(mode="simd"):
        cutoff = tla.tile_view(pivot, tla.make_shape(_LANES), tla.make_coord(0)).load()
        dst = tla.tile_view(positions, tla.make_shape(_LANES), tla.make_coord(0))
        store = tla.params.UnalignStoreParams(post_mode=tla.params.PostMode.POST_MODE_UPDATE_NBYTES)
        tla.arch.clear_ar()
        groups = count // (4 * _LANES)
        for group in tla.range(groups):
            for lane in tla.range_constexpr(4):
                tile = group * 4 + lane
                keys = tla.tile_view(ingress, tla.make_shape(_LANES), tla.make_coord(tile)).load()
                keep = tla.cmp(keys, cutoff, "gt")
                offsets = tla.arange(tile * _LANES, order="increase", dtype=tla.Int16).bitcast(tla.UInt16)
                dst.store(tla.squeeze(offsets, keep, record_nbytes=True), store)
        for tail in tla.range(groups * 4, (count + _LANES - 1) // _LANES, 1):
            first = tail * _LANES
            tail_keys = tla.tile_view(ingress, tla.make_shape(_LANES), tla.make_coord(tail)).load()
            width = count - first
            if width > _LANES:
                width = tla.Int32(_LANES)
            valid, _ = tla.update_mask(width, tla.UInt16)
            tail_keep = tla.bitwise_and(tla.cmp(tail_keys, cutoff, "gt"), valid)
            tail_offsets = tla.arange(first, order="increase", dtype=tla.Int16).bitcast(tla.UInt16)
            dst.store(tla.squeeze(tail_offsets, tail_keep, record_nbytes=True), store)
        tla.local_mem_bar(tla.params.MemType.VEC_ALL, tla.params.MemType.VEC_ALL)
    tla.pipe_barrier(tla.pipes.ALL)
    return (tla.arch.get_ar() // tla.Int64(2)).to(tla.Int32)


@tla.jit
def _scan_packed(ingress, positions, pivot, count):
    with tla.vec.func(mode="simd"):
        unpack = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_UNPACK_B16)
        cutoff = tla.tile_view(pivot, tla.make_shape(64), tla.make_coord(0)).load(unpack).bitcast(tla.UInt32)
        mask16 = tla.full(65535, tla.UInt32)
        cutoff = tla.bitwise_and(cutoff, mask16)
        dst = tla.tile_view(positions, tla.make_shape(64), tla.make_coord(0))
        store = tla.params.UnalignStoreParams(post_mode=tla.params.PostMode.POST_MODE_UPDATE_NBYTES)
        tla.arch.clear_ar()
        groups = count // 256
        for group in tla.range(groups):
            for lane in tla.range_constexpr(4):
                tile = group * 4 + lane
                vals = tla.tile_view(ingress, tla.make_shape(64), tla.make_coord(tile)).load(unpack).bitcast(tla.UInt32)
                vals = tla.bitwise_and(vals, mask16)
                keep = tla.cmp(vals, cutoff, "gt")
                offsets = tla.arange(tile * 64, order="increase", dtype=tla.Int32).bitcast(tla.UInt32)
                packed = tla.bitwise_or(tla.shift_left(offsets, 16), vals)
                dst.store(tla.squeeze(packed, keep, record_nbytes=True), store)
        for tail in tla.range(groups * 4, (count + 63) // 64, 1):
            tail_vals = tla.tile_view(ingress, tla.make_shape(64), tla.make_coord(tail)).load(unpack).bitcast(tla.UInt32)
            tail_vals = tla.bitwise_and(tail_vals, mask16)
            width = count - tail * 64
            if width > 64:
                width = tla.Int32(64)
            valid, _ = tla.update_mask(width, tla.UInt32)
            tail_keep = tla.bitwise_and(tla.cmp(tail_vals, cutoff, "gt"), valid)
            tail_offsets = tla.arange(tail * 64, order="increase", dtype=tla.Int32).bitcast(tla.UInt32)
            tail_packed = tla.bitwise_or(tla.shift_left(tail_offsets, 16), tail_vals)
            dst.store(tla.squeeze(tail_packed, tail_keep, record_nbytes=True), store)
        tla.local_mem_bar(tla.params.MemType.VEC_ALL, tla.params.MemType.VEC_ALL)
    tla.pipe_barrier(tla.pipes.ALL)
    return (tla.arch.get_ar() // tla.Int64(4)).to(tla.Int32)


@tla.jit
def _drain(values, members, positions, cdf, pivot, kept_keys, kept_ids, count, seed_base, seeded):
    _radix_cutoff(values, cdf, positions, count, pivot, TOPK, True)
    with tla.vec.func(mode="simt", thread_block_dim=_SIMT_THREADS):
        tid, _, _ = tla.arch.thread_idx()
        for j in tla.range(tid, TOPK, _SIMT_THREADS):
            pos = positions[j].to(tla.Int32)
            kept_keys[j] = values[pos]
            idx = seed_base + pos
            if seeded:
                idx = members[pos]
            kept_ids[j] = idx
    tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def _retain(values, members, kept_keys, kept_ids):
    tla.copy(_flat(values.ptr, TOPK), kept_keys)
    tla.copy(_flat(members.ptr, TOPK), kept_ids)
    tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def _stream(keys, base, logical, length, ingress, offsets, values, members,
            positions, cdf, pivot, kept_keys, kept_ids,
            TILE: tla.Constexpr[int], LIMIT: tla.Constexpr[int]):
    seed = length
    if seed > LIMIT:
        seed = tla.Int32(LIMIT)
    width = (seed + 15) // 16 * 16
    tla.copy(_flat(values.ptr, width), _flat(keys.ptr + base, width))
    tla.pipe_barrier(tla.pipes.ALL)
    _drain(values, members, positions, cdf, pivot, kept_keys, kept_ids, seed, logical, False)
    if seed < length:
        _retain(values, members, kept_keys, kept_ids)
        occupied = tla.Int32(TOPK)
        for begin in tla.range(seed, length, TILE):
            count = length - begin
            if count > TILE:
                count = tla.Int32(TILE)
            dma = (count + 15) // 16 * 16
            tla.copy(_flat(ingress.ptr, dma), _flat(keys.ptr + base + begin.to(tla.Int64), dma))
            tla.pipe_barrier(tla.pipes.ALL)
            added = _scan(ingress, offsets, pivot, count)
            if occupied + added > LIMIT:
                # Keep the current tile's offsets (separate scratch) and append
                # safely. A raised cutoff may leave some redundant candidates.
                _drain(values, members, positions, cdf, pivot, kept_keys, kept_ids, occupied, logical, True)
                _retain(values, members, kept_keys, kept_ids)
                occupied = tla.Int32(TOPK)
            if added > 0:
                with tla.vec.func(mode="simt", thread_block_dim=_SIMT_THREADS):
                    tid, _, _ = tla.arch.thread_idx()
                    for j in tla.range(tid, added, _SIMT_THREADS):
                        pos = offsets[j].to(tla.Int32)
                        values[occupied + j] = ingress[pos]
                        members[occupied + j] = logical + begin + pos
                tla.pipe_barrier(tla.pipes.ALL)
                occupied = occupied + added
        if occupied > TOPK:
            _drain(values, members, positions, cdf, pivot, kept_keys, kept_ids, occupied, logical, True)


@tla.jit
def _sampled(keys, base, logical, length, ingress, offsets, values, members,
             positions, cdf, pivot, kept_keys, kept_ids,
             TILE: tla.Constexpr[int], LIMIT: tla.Constexpr[int], PACKED: tla.Constexpr[bool], packed, EXPECTED: tla.Constexpr[int], SAMPLE: tla.Constexpr[int]):
    sample = tla.Int32(SAMPLE)
    for sample_id in (0, 1, 2, 3):
        start = (length // 64) * 16 * sample_id
        tla.copy(_flat(values.ptr + sample_id * (SAMPLE // 4), SAMPLE // 4),
                 _flat(keys.ptr + base + start.to(tla.Int64), SAMPLE // 4))
    tla.pipe_barrier(tla.pipes.ALL)
    # Threshold is a hint. Only the exact survivor count certifies the result.
    tail_rank = (sample * EXPECTED) // length
    if tail_rank < 1:
        tail_rank = tla.Int32(1)
    _radix_cutoff(values, cdf, positions, sample, pivot, tail_rank, False)
    used = tla.Int32(0)
    for begin in tla.range(0, length, TILE):
        if used <= LIMIT:
            count = length - begin
            if count > TILE:
                count = tla.Int32(TILE)
            width = (count + 15) // 16 * 16
            tla.copy(_flat(ingress.ptr, width), _flat(keys.ptr + base + begin.to(tla.Int64), width))
            tla.pipe_barrier(tla.pipes.ALL)
            added = tla.Int32(0)
            if tla.const_expr(PACKED):
                added = _scan_packed(ingress, packed, pivot, count)
            else:
                added = _scan(ingress, offsets, pivot, count)
            if added > 0 and used + added <= LIMIT:
                with tla.vec.func(mode="simt", thread_block_dim=_SIMT_THREADS):
                    tid, _, _ = tla.arch.thread_idx()
                    for j in tla.range(tid, added, _SIMT_THREADS):
                        if tla.const_expr(PACKED):
                            pair = packed[j]
                            values[used + j] = pair.to(tla.UInt16)
                            members[used + j] = logical + begin + (pair >> tla.UInt32(16)).to(tla.Int32)
                        else:
                            pos = offsets[j].to(tla.Int32)
                            values[used + j] = ingress[pos]
                            members[used + j] = logical + begin + pos
                tla.pipe_barrier(tla.pipes.ALL)
            used = used + added
    if used >= TOPK and used <= LIMIT:
        _drain(values, members, positions, cdf, pivot, kept_keys, kept_ids, used, logical, True)
    else:
        _stream(keys, base, logical, length, ingress, offsets, values, members,
                positions, cdf, pivot, kept_keys, kept_ids, min(TILE, LIMIT - TOPK), LIMIT)


@tla.jit
def _global_sample(keys, base, logical, length, row_base, visible, ingress, offsets,
                   values, members, positions, cdf, pivot, kept_keys, kept_ids,
                   TILE: tla.Constexpr[int], LIMIT: tla.Constexpr[int], EXPECTED: tla.Constexpr[int], SAMPLE: tla.Constexpr[int],
                   pk, pi, count_gm, count_ub, task, DIRECT: tla.Constexpr[bool]):
    for sample_id in (0, 1, 2, 3):
        start = (visible // 64) * 16 * sample_id
        tla.copy(_flat(values.ptr + sample_id * (SAMPLE // 4), SAMPLE // 4),
                 _flat(keys.ptr + row_base + start.to(tla.Int64), SAMPLE // 4))
    tla.pipe_barrier(tla.pipes.ALL)
    rank = SAMPLE * EXPECTED // visible
    if rank < 1:
        rank = tla.Int32(1)
    _radix_cutoff(values, cdf, positions, tla.Int32(SAMPLE), pivot, rank, False)
    used = tla.Int32(0)
    for begin in tla.range(0, length, TILE):
        if used <= LIMIT:
            width = length - begin
            if width > TILE:
                width = tla.Int32(TILE)
            dma = (width + 15) // 16 * 16
            tla.copy(_flat(ingress.ptr, dma), _flat(keys.ptr + base + begin.to(tla.Int64), dma))
            tla.pipe_barrier(tla.pipes.ALL)
            added = _scan(ingress, offsets, pivot, width)
            if added > 0 and used + added <= LIMIT:
                with tla.vec.func(mode="simt", thread_block_dim=_SIMT_THREADS):
                    tid, _, _ = tla.arch.thread_idx()
                    for j in tla.range(tid, added, _SIMT_THREADS):
                        idx = offsets[j].to(tla.Int32)
                        values[used + j] = ingress[idx]
                        members[used + j] = logical + begin + idx
                tla.pipe_barrier(tla.pipes.ALL)
            used = used + added
    returned = used
    if used > LIMIT:
        _stream(keys, base, logical, length, ingress, offsets, values, members,
                positions, cdf, pivot, kept_keys, kept_ids, min(TILE, LIMIT - TOPK), LIMIT)
        returned = tla.Int32(TOPK)
    elif used > TOPK:
        _drain(values, members, positions, cdf, pivot, kept_keys, kept_ids, used, logical, True)
        returned = tla.Int32(TOPK)
    elif used > 0 and not DIRECT:
        padded = (used + 15) // 16 * 16
        tla.copy(_flat(kept_keys.ptr, padded), _flat(values.ptr, padded))
        tla.copy(_flat(kept_ids.ptr, padded), _flat(members.ptr, padded))
        tla.pipe_barrier(tla.pipes.ALL)
    if tla.const_expr(DIRECT):
        dma_out = (returned + 15) // 16 * 16
        part_base = task.to(tla.Int64) * tla.Int64(TOPK)
        if used > TOPK:
            tla.copy(_flat(pk.ptr + part_base, TOPK), kept_keys)
            tla.copy(_flat(pi.ptr + part_base, TOPK), kept_ids)
        elif returned > 0:
            if dma_out > returned:
                with tla.vec.func(mode="simt", thread_block_dim=32):
                    zero_tid, _, _ = tla.arch.thread_idx()
                    if returned + zero_tid < dma_out:
                        values[returned + zero_tid] = tla.UInt16(0)
                tla.pipe_barrier(tla.pipes.ALL)
            tla.copy(_flat(pk.ptr + part_base, dma_out), _flat(values.ptr, dma_out))
            tla.copy(_flat(pi.ptr + part_base, dma_out), _flat(members.ptr, dma_out))
        with tla.vec.func(mode="simd"):
            valid_out, _ = tla.update_mask(8, tla.Int32)
            count_ub.store(tla.full(returned, tla.Int32), mask=valid_out)
        tla.pipe_barrier(tla.pipes.ALL)
        tla.copy(_flat(count_gm.ptr + task.to(tla.Int64) * tla.Int64(8), 8), count_ub)
        tla.pipe_barrier(tla.pipes.ALL)
    return returned


@tla.jit
def _merge_inline(keys, qend, klen, out, partial_keys, partial_ids, counts,
                  ingress, offsets, values, members, pos, cdf, pivot, kept_keys, kept_ids,
                  lens, B: tla.Constexpr[int], T: tla.Constexpr[int], CAP: tla.Constexpr[int],
                  SPLITS: tla.Constexpr[int], TILE: tla.Constexpr[int], LIMIT: tla.Constexpr[int]):
    for row in tla.range(tla.arch.block_idx(), T, tla.arch.block_num()):
        visible = _row_visible(qend, klen, row, B, CAP)
        if visible <= TOPK:
            _short_row(kept_ids, visible)
        elif visible <= 32768:
            short_base = row.to(tla.Int64) * tla.Int64(CAP)
            _stream(keys, short_base, tla.Int32(0), visible, ingress, offsets, values, members,
                    pos, cdf, pivot, kept_keys, kept_ids, min(TILE, LIMIT - TOPK), LIMIT)
        else:
            task = row.to(tla.Int64) * tla.Int64(SPLITS)
            tla.copy(lens, _flat(counts.ptr + task * tla.Int64(8), SPLITS * 8))
            tla.pipe_barrier(tla.pipes.ALL)
            length = tla.Int32(0)
            real = tla.Int32(0)
            for part in tla.range(SPLITS):
                n = lens[part * 8]
                if n > 0:
                    dma = (n + 15) // 16 * 16
                    off = (task + part.to(tla.Int64)) * tla.Int64(TOPK)
                    tla.copy(_flat(values.ptr + length, dma), _flat(partial_keys.ptr + off, dma))
                    tla.copy(_flat(members.ptr + length, dma), _flat(partial_ids.ptr + off, dma))
                    length = length + dma
                    real = real + n
            tla.pipe_barrier(tla.pipes.ALL)
            if real >= TOPK:
                _radix_select(values, cdf, pos, length)
                with tla.vec.func(mode="simt", thread_block_dim=_SIMT_THREADS):
                    tid, _, _ = tla.arch.thread_idx()
                    for j in tla.range(tid, TOPK, _SIMT_THREADS):
                        kept_ids[j] = members[pos[j].to(tla.Int32)]
                tla.pipe_barrier(tla.pipes.ALL)
            else:
                base = row.to(tla.Int64) * tla.Int64(CAP)
                _stream(keys, base, tla.Int32(0), visible, ingress, offsets, values, members,
                        pos, cdf, pivot, kept_keys, kept_ids, min(TILE, LIMIT - TOPK), LIMIT)
        tla.copy(_flat(out.ptr + row.to(tla.Int64) * tla.Int64(TOPK), TOPK), kept_ids)
        tla.pipe_barrier(tla.pipes.ALL)


@tla.kernel
def qli_stream(keys: tla.Tensor, qend: tla.Tensor, klen: tla.Tensor, out: tla.Tensor,
               partial_keys: tla.Tensor, partial_ids: tla.Tensor, counts: tla.Tensor,
               B: tla.Constexpr[int], T: tla.Constexpr[int], CAP: tla.Constexpr[int],
               SPLITS: tla.Constexpr[int], TILE: tla.Constexpr[int], LIMIT: tla.Constexpr[int], MODE: tla.Constexpr[int], EXPECTED: tla.Constexpr[int], SAMPLE: tla.Constexpr[int] = 4096):
    assert TOPK < LIMIT < 32768 and 0 < TILE < 65536
    if tla.const_expr(MODE >= 5):
        assert SPLITS > 1 and SPLITS * TOPK <= LIMIT and 131072 <= CAP <= 131200
    FALLBACK_TILE = min(TILE, LIMIT - TOPK)
    # The inline merge selects these rows directly from the original keys.
    PARTIAL_THRESHOLD = 32768 if MODE >= 5 else TOPK
    assert TILE % 256 == 0 and LIMIT % 256 == 0
    ingress = _flat(tla.allocate(TILE, tla.UInt16, tla.AddressSpace.ub, 256), TILE)
    offsets = _flat(tla.allocate(TILE, tla.UInt16, tla.AddressSpace.ub, 256), TILE)
    values = _flat(tla.allocate(LIMIT, tla.UInt16, tla.AddressSpace.ub, 256), LIMIT)
    members = _flat(tla.allocate(LIMIT, tla.Int32, tla.AddressSpace.ub, 256), LIMIT)
    pos = _flat(tla.allocate(LIMIT, tla.Int16, tla.AddressSpace.ub, 256), LIMIT)
    cdf = _flat(tla.allocate(256, tla.Int16, tla.AddressSpace.ub, 256), 256)
    pivot = _flat(tla.allocate(_LANES, tla.UInt16, tla.AddressSpace.ub, 256), _LANES)
    kept_keys = _flat(tla.allocate(TOPK, tla.UInt16, tla.AddressSpace.ub, 256), TOPK)
    kept_ids = _flat(tla.allocate(TOPK, tla.Int32, tla.AddressSpace.ub, 256), TOPK)
    packed = _flat(tla.allocate(TILE if MODE == 2 else 64, tla.UInt32, tla.AddressSpace.ub, 256), TILE if MODE == 2 else 64)
    lens = _flat(tla.allocate(SPLITS * 8, tla.Int32, tla.AddressSpace.ub, 256), SPLITS * 8)
    count_ub = _flat(tla.allocate(8, tla.Int32, tla.AddressSpace.ub, 256), 8)
    with tla.vector():
        for task in tla.range(tla.arch.block_idx(), T * SPLITS, tla.arch.block_num()):
            row = task // SPLITS
            part = task % SPLITS
            visible = _row_visible(qend, klen, row, B, CAP)
            if visible <= PARTIAL_THRESHOLD:
                if tla.const_expr(SPLITS == 1):
                    _short_row(kept_ids, visible)
            else:
                logical = tla.Int32(0)
                count = visible
                if tla.const_expr(SPLITS > 1):
                    span = _piece_span(visible, SPLITS)
                    if tla.const_expr(MODE >= 5):
                        span = (visible + 16 * SPLITS - 1) // (16 * SPLITS) * 16
                    logical = part * span
                    count = _piece_count(visible, span, part, SPLITS)
                base = row.to(tla.Int64) * tla.Int64(CAP) + logical.to(tla.Int64)
                selected = count
                if count > TOPK:
                    selected = tla.Int32(TOPK)
                    if tla.const_expr(MODE >= 3 and SPLITS > 1):
                        if visible > 32768:
                            selected = _global_sample(keys, base, logical, count,
                                                      row.to(tla.Int64) * tla.Int64(CAP), visible,
                                                      ingress, offsets, values, members, pos, cdf, pivot,
                                                      kept_keys, kept_ids, TILE, LIMIT, EXPECTED, SAMPLE,
                                                      partial_keys, partial_ids, counts, count_ub, task, MODE == 6)
                        else:
                            _stream(keys, base, logical, count, ingress, offsets, values, members,
                                    pos, cdf, pivot, kept_keys, kept_ids, FALLBACK_TILE, LIMIT)
                    elif tla.const_expr(MODE > 0):
                        if count > LIMIT:
                            _sampled(keys, base, logical, count, ingress, offsets, values, members,
                                     pos, cdf, pivot, kept_keys, kept_ids, TILE, LIMIT, MODE == 2, packed, EXPECTED, SAMPLE)
                        else:
                            _stream(keys, base, logical, count, ingress, offsets, values, members,
                                    pos, cdf, pivot, kept_keys, kept_ids, FALLBACK_TILE, LIMIT)
                    else:
                        _stream(keys, base, logical, count, ingress, offsets, values, members,
                                pos, cdf, pivot, kept_keys, kept_ids, FALLBACK_TILE, LIMIT)
                else:
                    if tla.const_expr(SPLITS > 1):
                        short_dma = (count + 15) // 16 * 16
                        _copy_short_piece(keys, base, logical, count, short_dma, kept_keys, kept_ids)
                if tla.const_expr(SPLITS > 1 and MODE != 6):
                    dma = (selected + 15) // 16 * 16
                    off = task.to(tla.Int64) * tla.Int64(TOPK)
                    if selected > 0:
                        if tla.const_expr(MODE >= 4):
                            with tla.vec.func(mode="simt", thread_block_dim=16):
                                pad_tid, _, _ = tla.arch.thread_idx()
                                if selected + pad_tid < dma:
                                    kept_keys[selected + pad_tid] = tla.UInt16(0)
                            tla.pipe_barrier(tla.pipes.ALL)
                        tla.copy(_flat(partial_keys.ptr + off, dma), _flat(kept_keys.ptr, dma))
                        tla.copy(_flat(partial_ids.ptr + off, dma), _flat(kept_ids.ptr, dma))
                    if tla.const_expr(MODE >= 3):
                        with tla.vec.func(mode="simd"):
                            mask, _ = tla.update_mask(8, tla.Int32)
                            count_ub.store(tla.full(selected, tla.Int32), mask=mask)
                        tla.pipe_barrier(tla.pipes.ALL)
                        tla.copy(_flat(counts.ptr + task.to(tla.Int64) * tla.Int64(8), 8), count_ub)
                    tla.pipe_barrier(tla.pipes.ALL)
            if tla.const_expr(SPLITS == 1):
                tla.copy(_flat(out.ptr + row.to(tla.Int64) * tla.Int64(TOPK), TOPK), kept_ids)
                tla.pipe_barrier(tla.pipes.ALL)
        if tla.const_expr(MODE >= 5):
            tla.sync_all_aiv()
            _merge_inline(keys, qend, klen, out, partial_keys, partial_ids, counts,
                          ingress, offsets, values, members, pos, cdf, pivot, kept_keys, kept_ids,
                          lens, B, T, CAP, SPLITS, TILE, LIMIT)
