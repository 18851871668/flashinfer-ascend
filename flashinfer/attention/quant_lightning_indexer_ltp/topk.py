"""Standalone Ascend 950 TopK over the LTP score stage's sortable BF16 keys."""

from __future__ import annotations

import catlass.tla as tla


TOPK = 2048
# Amortize history merges while keeping _TRUNK + TOPK within signed i16
# CDF counts and positions. 28K has the same merge count as larger trunks at 128K.
_TRUNK = 28672
_LANES = 128  # uint16 keys per vector register
_SIMT_THREADS = 256


@tla.jit
def _flat(ptr, size):
    return tla.make_tensor(ptr, tla.make_layout(tla.make_shape(size), tla.make_stride(1)))


@tla.jit
def _packed_bytes(merge, pair):
    # One native load extracts both byte planes from 256 adjacent keys.
    low, high = tla.tile_view(
        merge, tla.make_shape(2 * _LANES), tla.make_coord(pair)
    ).load(tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_DINTLV_B8))
    return low.bitcast(tla.UInt8), high.bitcast(tla.UInt8)


@tla.jit
def _cdf(merge, length, target, low_byte):
    """Accumulate 256 bins in two registers; low-byte bins filter by high byte."""
    acc0 = tla.params.HistogramsParams(
        mode=tla.params.HistogramsBinType.BIN0, type=tla.params.HistogramsType.ACCUMULATE
    )
    acc1 = tla.params.HistogramsParams(
        mode=tla.params.HistogramsBinType.BIN1, type=tla.params.HistogramsType.ACCUMULATE
    )
    bins0 = tla.full(0, tla.Int16)
    bins1 = tla.full(0, tla.Int16)
    # Full groups are unrolled to match the hardware selector. Only the tail
    # needs a length mask; DMA padding and stale UB lanes are never counted.
    groups = length // 1024
    for group in tla.range(0, groups, 1):
        for j in tla.range_constexpr(4):
            pair = group * 4 + j
            low, high = _packed_bytes(merge, pair)
            if tla.const_expr(low_byte):
                selected = tla.cmp(high, target, "eq")
                bins0 = tla.histograms(low, bins0, acc0, mask=selected)
                bins1 = tla.histograms(low, bins1, acc1, mask=selected)
            else:
                bins0 = tla.histograms(high, bins0, acc0)
                bins1 = tla.histograms(high, bins1, acc1)
    for tail in tla.range(groups * 4, (length + 255) // 256, 1):
        tail_low, tail_high = _packed_bytes(merge, tail)
        width = length - tail * 256
        if width > 256:
            width = tla.Int32(256)
        valid, _ = tla.update_mask(width, tla.UInt8)
        if tla.const_expr(low_byte):
            tail_mask = tla.bitwise_and(tla.cmp(tail_high, target, "eq"), valid)
            bins0 = tla.histograms(tail_low, bins0, acc0, mask=tail_mask)
            bins1 = tla.histograms(tail_low, bins1, acc1, mask=tail_mask)
        else:
            bins0 = tla.histograms(tail_high, bins0, acc0, mask=valid)
            bins1 = tla.histograms(tail_high, bins1, acc1, mask=valid)
    return bins0, bins1


@tla.jit
def _rank_bin(cdf0, cdf1, rank, lane, upper, mask):
    sentinel = tla.full(32767, tla.Int16)
    lo = tla.where(tla.cmp(cdf0, rank, "ge"), lane, sentinel)
    hi = tla.where(tla.cmp(cdf1, rank, "ge"), upper, sentinel)
    return tla.min(lo, hi, mask=mask).reduce(tla.ReductionOp.MIN, mask=mask)


@tla.jit
def _radix_select(merge, cdf, positions, length):
    """Emit > cutoff, then == cutoff in candidate order; consume only TOPK."""
    with tla.vec.func(mode="simd"):
        hi0, hi1 = _cdf(merge, length, None, False)
        tla.tile_view(cdf, tla.make_shape(_LANES), tla.make_coord(0)).store(hi0)
        tla.tile_view(cdf, tla.make_shape(_LANES), tla.make_coord(1)).store(hi1)
    tla.pipe_barrier(tla.pipes.ALL)

    with tla.vec.func(mode="simd"):
        hi0 = tla.tile_view(cdf, tla.make_shape(_LANES), tla.make_coord(0)).load()
        hi1 = tla.tile_view(cdf, tla.make_shape(_LANES), tla.make_coord(1)).load()
        mask, _ = tla.update_mask(_LANES, tla.Int16)
        lane = tla.arange(0, order="increase", dtype=tla.Int16)
        upper = tla.add(lane, tla.full(_LANES, tla.Int16), mask=mask)
        rank = tla.full((length - TOPK + 1).to(tla.Int16), tla.Int16)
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


@tla.jit
def _row_visible(qend, klen, row, batch, cap):
    # Upper bound in prefix ends: empty batches (repeated ends) own no rows.
    lo = tla.Int32(0)
    hi = tla.Int32(batch)
    while lo < hi:
        mid = lo + (hi - lo) // 2
        if qend[mid] <= row:
            lo = mid + 1
        else:
            hi = mid
    visible = tla.Int32(0)
    if lo < batch:
        actual = klen[lo]
        if actual >= 0 and actual <= cap:
            # Right-down causal: the last Q row sees all actual K tokens.
            visible = actual - (qend[lo] - 1 - row)
    return visible  # Nonpositive lengths naturally emit an all-invalid row.


@tla.kernel
def qli_ltp_topk(
    keys: tla.Tensor,
    qend: tla.Tensor,
    klen: tla.Tensor,
    out: tla.Tensor,
    B: tla.Constexpr[int],
    T: tla.Constexpr[int],
    CAP: tla.Constexpr[int],
) -> None:
    """Write logical token indices for each packed Q row.

    Contiguous GM tensors: uint16 sortable keys [T, CAP], int32 exclusive
    query prefix ends [B], int32 actual K lengths [B], int32 output [T, 2048].
    Prefix ends must be nondecreasing and end at T. CAP is padded to a
    multiple of 16 keys for DMA; invalid K lengths produce all -1.
    Long rows return exact membership, not score-sorted order.
    """
    history_idx = _flat(tla.allocate(2 * TOPK, tla.Int32, tla.AddressSpace.ub, 256), 2 * TOPK)
    if tla.const_expr(CAP > TOPK):
        # The CDF always loads complete pairs, even on a masked tail.
        merge_size = (min(CAP, _TRUNK + TOPK) + 255) // 256 * 256
        merge = _flat(tla.allocate(merge_size, tla.UInt16, tla.AddressSpace.ub, 256), merge_size)
        positions = _flat(tla.allocate(merge_size, tla.Int16, tla.AddressSpace.ub, 256), merge_size)
        cdf = _flat(tla.allocate(256, tla.Int16, tla.AddressSpace.ub, 256), 256)
        history_key = _flat(tla.allocate(TOPK, tla.UInt16, tla.AddressSpace.ub, 256), TOPK)

    with tla.vector():
        for row in tla.range(tla.arch.block_idx(), T, tla.arch.block_num()):
            visible = _row_visible(qend, klen, row, B, CAP)
            final_slot = tla.Int32(0)
            if visible <= TOPK:
                with tla.vec.func(mode="simt", thread_block_dim=_SIMT_THREADS):
                    tid, _, _ = tla.arch.thread_idx()
                    for j in tla.range(tid, TOPK, _SIMT_THREADS):
                        idx = tla.Int32(-1)
                        if j < visible:
                            idx = j.to(tla.Int32)
                        history_idx[j] = idx
                tla.pipe_barrier(tla.pipes.ALL)
            else:
                if tla.const_expr(CAP > TOPK):
                    key_base = row.to(tla.Int64) * tla.Int64(CAP)
                    # Round zero only sees new keys. Each subsequent round
                    # considers the previous TOPK plus one new trunk; discarded
                    # keys cannot enter the final TOPK. Merge history first to
                    # keep the earliest token indices at the final cutoff.
                    ntrunks = (visible - 1) // _TRUNK + 1
                    for trunk in tla.range(0, ntrunks, 1):
                        begin = trunk * _TRUNK
                        count = visible - begin
                        if count > _TRUNK:
                            count = tla.Int32(_TRUNK)
                        prefix = tla.Int32(0)
                        if trunk > 0:
                            prefix = tla.Int32(TOPK)
                            tla.copy(_flat(merge.ptr, TOPK), history_key)
                            tla.pipe_barrier(tla.pipes.ALL)

                        # Read no further than this CAP-padded row. The selector
                        # ignores the alignment padding beyond `count`.
                        dma_count = (count + 15) // 16 * 16
                        tla.copy(
                            _flat(merge.ptr + prefix.to(tla.Int64), dma_count),
                            _flat(keys.ptr + key_base + begin.to(tla.Int64), dma_count),
                        )
                        tla.pipe_barrier(tla.pipes.ALL)
                        _radix_select(merge, cdf, positions, prefix + count)

                        dst_slot = (trunk % 2) * TOPK
                        src_slot = TOPK - dst_slot
                        with tla.vec.func(mode="simt", thread_block_dim=_SIMT_THREADS):
                            tid, _, _ = tla.arch.thread_idx()
                            for j in tla.range(tid, TOPK, _SIMT_THREADS):
                                pos = positions[j].to(tla.Int32)
                                idx = begin + pos - prefix
                                if pos < prefix:
                                    idx = history_idx[src_slot + pos]
                                history_idx[dst_slot + j] = idx
                                history_key[j] = merge[pos]
                        tla.pipe_barrier(tla.pipes.ALL)
                    final_slot = ((ntrunks - 1) % 2) * TOPK

            tla.copy(
                _flat(out.ptr + row.to(tla.Int64) * tla.Int64(TOPK), TOPK),
                _flat(history_idx.ptr + final_slot.to(tla.Int64), TOPK),
            )
            tla.pipe_barrier(tla.pipes.ALL)


def compile_qli_ltp_topk(keys, qend, klen, out, B, T, CAP):
    """Compile from TLA tensor views (including fake views for offline builds).

    Launch as ``artifact(keys, qend, klen, out, block_num=min(T, 64), stream=stream)``.
    The block count is a launch option, not part of the compile signature.
    """
    B, T, CAP = int(B), int(T), int(CAP)
    if not (0 < B < 2**31 and 0 < T < 2**31 and 0 < CAP < 2**31 and CAP % 16 == 0):
        raise ValueError("B, T and CAP must be positive int32 sizes; CAP must be a multiple of 16")
    for tensor, dtype, name in (
        (keys, "u16", "keys"), (qend, "i32", "qend"), (klen, "i32", "klen"), (out, "i32", "out")
    ):
        if str(tensor.dtype) != dtype:
            raise ValueError(f"{name} must have TLA dtype {dtype}, got {tensor.dtype}")
    return tla.compile(qli_ltp_topk, keys, qend, klen, out, B, T, CAP, options="--npu-arch 3510")


@tla.jit
def _select_piece(keys, key_base, piece_begin, count, merge, cdf, positions, history_key, history_idx):
    """Select TOPK from a single contiguous range, retaining logical indices."""
    ntrunks = (count - 1) // _TRUNK + 1
    for trunk in tla.range(0, ntrunks, 1):
        begin = trunk * _TRUNK
        width = count - begin
        if width > _TRUNK:
            width = tla.Int32(_TRUNK)
        prefix = tla.Int32(0)
        if trunk > 0:
            prefix = tla.Int32(TOPK)
            tla.copy(_flat(merge.ptr, TOPK), history_key)
            tla.pipe_barrier(tla.pipes.ALL)

        dma_width = (width + 15) // 16 * 16
        tla.copy(
            _flat(merge.ptr + prefix.to(tla.Int64), dma_width),
            _flat(keys.ptr + key_base + begin.to(tla.Int64), dma_width),
        )
        tla.pipe_barrier(tla.pipes.ALL)
        _radix_select(merge, cdf, positions, prefix + width)

        # Earlier trunks precede new tokens for cutoff ties. Ping-pong indices
        # because each output can still refer to any entry in the old history.
        dst_slot = (trunk % 2) * TOPK
        src_slot = TOPK - dst_slot
        with tla.vec.func(mode="simt", thread_block_dim=_SIMT_THREADS):
            tid, _, _ = tla.arch.thread_idx()
            for j in tla.range(tid, TOPK, _SIMT_THREADS):
                pos = positions[j].to(tla.Int32)
                idx = piece_begin + (begin + (pos - prefix))
                if pos < prefix:
                    idx = history_idx[src_slot + pos]
                history_idx[dst_slot + j] = idx
                history_key[j] = merge[pos]
        tla.pipe_barrier(tla.pipes.ALL)
    return ((ntrunks - 1) % 2) * TOPK


@tla.jit
def _copy_short_piece(keys, key_base, begin, count, dma_width, history_key, history_idx):
    tla.copy(_flat(history_key.ptr, dma_width), _flat(keys.ptr + key_base, dma_width))
    with tla.vec.func(mode="simt", thread_block_dim=_SIMT_THREADS):
        tid, _, _ = tla.arch.thread_idx()
        for j in tla.range(tid, dma_width, _SIMT_THREADS):
            idx = tla.Int32(-1)
            if j < count:
                idx = begin + j.to(tla.Int32)
            history_idx[j] = idx
    tla.pipe_barrier(tla.pipes.ALL)


@tla.jit
def _piece_span(visible, splits: tla.Constexpr[int]):
    # All but the last split are equal and DMA-aligned. Divide before
    # multiplying to avoid overflowing int32 at large visible lengths.
    return visible // (16 * splits) * 16


@tla.jit
def _piece_count(visible, span, split, splits: tla.Constexpr[int]):
    count = span
    if split == splits - 1:
        count = visible - split * span
    return count


@tla.jit
def _short_row(result, visible):
    with tla.vec.func(mode="simt", thread_block_dim=_SIMT_THREADS):
        tid, _, _ = tla.arch.thread_idx()
        for j in tla.range(tid, TOPK, _SIMT_THREADS):
            idx = tla.Int32(-1)
            if j < visible:
                idx = j.to(tla.Int32)
            result[j] = idx
    tla.pipe_barrier(tla.pipes.ALL)


@tla.kernel
def qli_ltp_topk_split(
    keys: tla.Tensor,
    qend: tla.Tensor,
    klen: tla.Tensor,
    partial_keys: tla.Tensor,
    partial_indices: tla.Tensor,
    B: tla.Constexpr[int],
    T: tla.Constexpr[int],
    CAP: tla.Constexpr[int],
    SPLITS: tla.Constexpr[int],
) -> None:
    """Each vector task selects one (row, split); globally short rows skip GM."""
    # Only the last piece can exceed floor(CAP / SPLITS), by < 16*(SPLITS-1).
    piece_cap = min(CAP, CAP // SPLITS + 16 * (SPLITS - 1))
    merge_size = (min(piece_cap, _TRUNK + TOPK) + 255) // 256 * 256
    merge = _flat(tla.allocate(merge_size, tla.UInt16, tla.AddressSpace.ub, 256), merge_size)
    positions = _flat(tla.allocate(merge_size, tla.Int16, tla.AddressSpace.ub, 256), merge_size)
    cdf = _flat(tla.allocate(256, tla.Int16, tla.AddressSpace.ub, 256), 256)
    history_key = _flat(tla.allocate(TOPK, tla.UInt16, tla.AddressSpace.ub, 256), TOPK)
    history_idx = _flat(tla.allocate(2 * TOPK, tla.Int32, tla.AddressSpace.ub, 256), 2 * TOPK)

    with tla.vector():
        for task in tla.range(tla.arch.block_idx(), T * SPLITS, tla.arch.block_num()):
            row = task // SPLITS
            split = task % SPLITS
            visible = _row_visible(qend, klen, row, B, CAP)
            if visible > TOPK:
                span = _piece_span(visible, SPLITS)
                begin = split * span
                count = _piece_count(visible, span, split, SPLITS)
                key_base = row.to(tla.Int64) * tla.Int64(CAP) + begin.to(tla.Int64)
                final_slot = tla.Int32(0)
                dma_width = tla.Int32(TOPK)
                if count > TOPK:
                    if tla.const_expr(piece_cap > TOPK):
                        final_slot = _select_piece(
                            keys, key_base, begin, count, merge, cdf, positions, history_key, history_idx
                        )
                else:
                    dma_width = (count + 15) // 16 * 16
                    _copy_short_piece(keys, key_base, begin, count, dma_width, history_key, history_idx)

                # The rounded DMA tail has no rank, regardless of the bits
                # written to partial_keys.
                partial_base = task.to(tla.Int64) * tla.Int64(TOPK)
                tla.copy(
                    _flat(partial_keys.ptr + partial_base, dma_width),
                    _flat(history_key.ptr, dma_width),
                )
                tla.copy(
                    _flat(partial_indices.ptr + partial_base, dma_width),
                    _flat(history_idx.ptr + final_slot.to(tla.Int64), dma_width),
                )
                tla.pipe_barrier(tla.pipes.ALL)


@tla.kernel
def qli_ltp_topk_merge(
    qend: tla.Tensor,
    klen: tla.Tensor,
    partial_keys: tla.Tensor,
    partial_indices: tla.Tensor,
    out: tla.Tensor,
    B: tla.Constexpr[int],
    T: tla.Constexpr[int],
    CAP: tla.Constexpr[int],
    SPLITS: tla.Constexpr[int],
) -> None:
    """Merge at most 8*2048 real candidates, preserving cutoff tie membership."""
    merge_size = (min(CAP, SPLITS * TOPK) + 255) // 256 * 256
    merge = _flat(tla.allocate(merge_size, tla.UInt16, tla.AddressSpace.ub, 256), merge_size)
    members = _flat(tla.allocate(merge_size, tla.Int32, tla.AddressSpace.ub, 256), merge_size)
    positions = _flat(tla.allocate(merge_size, tla.Int16, tla.AddressSpace.ub, 256), merge_size)
    cdf = _flat(tla.allocate(256, tla.Int16, tla.AddressSpace.ub, 256), 256)
    result = _flat(tla.allocate(TOPK, tla.Int32, tla.AddressSpace.ub, 256), TOPK)

    with tla.vector():
        for row in tla.range(tla.arch.block_idx(), T, tla.arch.block_num()):
            visible = _row_visible(qend, klen, row, B, CAP)
            if visible <= TOPK:
                _short_row(result, visible)
            else:
                span = _piece_span(visible, SPLITS)
                length = tla.Int32(0)
                for split in tla.range(0, SPLITS, 1):
                    count = _piece_count(visible, span, split, SPLITS)
                    if count > TOPK:
                        count = tla.Int32(TOPK)
                    # j < count is the membership check: do not insert holes
                    # between pieces and exclude the final DMA pad by length.
                    # No synthetic key (not even 0) represents a -1 index.
                    dma_width = (count + 15) // 16 * 16
                    partial_base = (row * SPLITS + split).to(tla.Int64) * tla.Int64(TOPK)
                    tla.copy(
                        _flat(merge.ptr + length.to(tla.Int64), dma_width),
                        _flat(partial_keys.ptr + partial_base, dma_width),
                    )
                    tla.copy(
                        _flat(members.ptr + length.to(tla.Int64), dma_width),
                        _flat(partial_indices.ptr + partial_base, dma_width),
                    )
                    length = length + count
                tla.pipe_barrier(tla.pipes.ALL)
                _radix_select(merge, cdf, positions, length)
                with tla.vec.func(mode="simt", thread_block_dim=_SIMT_THREADS):
                    tid, _, _ = tla.arch.thread_idx()
                    for j in tla.range(tid, TOPK, _SIMT_THREADS):
                        result[j] = members[positions[j].to(tla.Int32)]
                tla.pipe_barrier(tla.pipes.ALL)

            tla.copy(_flat(out.ptr + row.to(tla.Int64) * tla.Int64(TOPK), TOPK), result)
            tla.pipe_barrier(tla.pipes.ALL)
