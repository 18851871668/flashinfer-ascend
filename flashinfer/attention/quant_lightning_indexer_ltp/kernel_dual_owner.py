"""Two-stage owner-local PA128 score pipeline.

Two complete score tiles go to one AIV, then ownership rotates. A request
with two live 4Q subgroups shares K across both stages. A single 4Q subgroup
uses two adjacent K pairs to fill the stages.
"""

from __future__ import annotations

import catlass.tla as tla

if __package__:
    from .kernel import (
        DIM, GROUP, HEADS, LANES, PAGE, RAW_N, TILE_M, TILE_N, TOPK,
        _copy_k, _live_pairs, _load_f32, _smax, _smin, _store_keys,
    )
    from .kernel_reuse8 import SUPERGROUP, _live_supergroup_pairs
else:
    from kernel import (
        DIM, GROUP, HEADS, LANES, PAGE, RAW_N, TILE_M, TILE_N, TOPK,
        _copy_k, _live_pairs, _load_f32, _smax, _smin, _store_keys,
    )
    from kernel_reuse8 import SUPERGROUP, _live_supergroup_pairs


@tla.jit
def _tile_pages(table, batch, pair, pages, physical_pages):
    first = pair * 2
    page0 = table[batch, first]
    page1 = tla.Int32(-1)
    if first + 1 < pages:
        page1 = table[batch, first + 1]
    valid0 = page0 >= 0 and page0 < physical_pages
    valid1 = page1 >= 0 and page1 < physical_pages
    token0 = page0.to(tla.Int64) * tla.Int64(PAGE)
    token1 = page1.to(tla.Int64) * tla.Int64(PAGE)
    return valid0, valid1, token0, token1


@tla.jit
def _owner_live_pairs(rows, kv, count, reuse: tla.Constexpr[bool]):
    if tla.const_expr(reuse):
        total = _live_supergroup_pairs(rows, kv, count)
    else:
        total = _live_pairs(rows, kv, count)
    return total


@tla.jit
def _describe_stage(
    table, batch, pair_base, pair_end, group_query, q_end, kv, pages, physical_pages,
    share_k, stage: tla.Constexpr[int], FULL_PREFIX: tla.Constexpr[bool] = False,
):
    pair = pair_base if share_k else pair_base + stage
    query = group_query + (stage * GROUP if share_k else 0)
    rows = _smin(tla.Int32(GROUP), q_end - query)
    visible = kv if FULL_PREFIX else kv - (q_end - query - rows)
    valid0 = tla.Int32(0) != 0
    valid1 = valid0
    token0 = tla.Int64(0)
    token1 = token0
    if pair < pair_end:
        valid0, valid1, token0, token1 = _tile_pages(
            table, batch, pair, pages, physical_pages,
        )
    active = (valid0 or valid1) and rows > 0 and pair * TILE_N < visible
    return pair, query, rows, visible, valid0, valid1, token0, token1, active


@tla.jit
def _copy_scales(dst, sk, valid0, valid1, token0, token1):
    layout = tla.make_layout(
        tla.make_shape(PAGE), tla.make_stride(1), layoutTag=tla.arch.RowMajor
    )
    for half in (0, 1):
        valid = valid0 if half == 0 else valid1
        if valid:
            token = token0 if half == 0 else token1
            tla.copy(tla.make_tensor(dst + half * PAGE, layout), tla.make_tensor(sk.ptr + token, layout))


@tla.jit
def _accumulate_owner_bf16_row(raw_tile, ws, r, full32, full16, wide, bcast):
    acc0 = tla.full(0.0, tla.Float32)
    acc1 = acc0
    acc2 = acc0
    acc3 = acc0
    for h in tla.range(HEADS):
        i = r * HEADS + h
        wh = tla.tile_view(ws, tla.make_shape(1), tla.make_coord(i)).load(params=bcast)
        x0 = _load_f32(
            tla.tile_view(raw_tile, tla.make_shape(1, LANES), tla.make_coord(i, 0)),
            full16,
            wide,
        )
        x1 = _load_f32(
            tla.tile_view(raw_tile, tla.make_shape(1, LANES), tla.make_coord(i, 1)),
            full16,
            wide,
        )
        x2 = _load_f32(
            tla.tile_view(raw_tile, tla.make_shape(1, LANES), tla.make_coord(i, 2)),
            full16,
            wide,
        )
        x3 = _load_f32(
            tla.tile_view(raw_tile, tla.make_shape(1, LANES), tla.make_coord(i, 3)),
            full16,
            wide,
        )
        # Independent accumulators preserve serial FP32 head order per key.
        acc0 = tla.add(acc0, tla.mul(x0, wh, mask=full32), mask=full32)
        acc1 = tla.add(acc1, tla.mul(x1, wh, mask=full32), mask=full32)
        acc2 = tla.add(acc2, tla.mul(x2, wh, mask=full32), mask=full32)
        acc3 = tla.add(acc3, tla.mul(x3, wh, mask=full32), mask=full32)
    return acc0, acc1, acc2, acc3


@tla.jit
def _reduce_owner(raw, ws, sk, keys, qr, visible, pair, valid0, valid1):
    raw_tile = tla.make_tensor(
        raw, tla.make_layout(tla.make_shape(TILE_M, TILE_N), tla.make_stride(RAW_N, 1))
    )
    weights = tla.make_tensor(
        ws, tla.make_layout(tla.make_shape(TILE_M), tla.make_stride(1))
    )
    scales = tla.make_tensor(
        sk, tla.make_layout(tla.make_shape(TILE_N), tla.make_stride(1))
    )
    target = tla.make_tensor(
        keys, tla.make_layout(tla.make_shape(GROUP, TILE_N), tla.make_stride(TILE_N, 1))
    )
    page = pair * 2
    with tla.vec.func(mode="simd"):
        full32 = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
        full16 = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.UInt16)
        wide = tla.params.CastParams(
            reg_slot=tla.params.RegSlot.ZERO, round_mode=tla.params.RoundMode.CAST_NONE
        )
        bcast = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
        scale = tuple(
            _load_f32(
                tla.tile_view(scales, tla.make_shape(LANES), tla.make_coord(seg)), full16, wide,
            )
            for seg in (0, 1, 2, 3)
        )
        for row in tla.range(qr):
            row_visible = visible - (qr - 1 - row)
            write0 = valid0 and page * PAGE < row_visible
            write1 = valid1 and (page + 1) * PAGE < row_visible
            if write0 or write1:
                acc = _accumulate_owner_bf16_row(
                    raw_tile, weights, row, full32, full16, wide, bcast
                )
                for seg in (0, 1, 2, 3):
                    write = write0 if seg < 2 else write1
                    if write:
                        _store_keys(
                            tla.tile_view(target, tla.make_shape(1, LANES), tla.make_coord(row, seg)),
                            tla.mul(acc[seg], scale[seg], mask=full32),
                            full32, full16,
                        )


@tla.jit
def _consume_owner_score(raw, ws, scale, keys, scale_lock, output_lock, rows, visible, pair, v0, v1):
    scale_lock.lock(pipe=tla.pipes.VECTOR)
    output_lock.lock(pipe=tla.pipes.VECTOR)
    _reduce_owner(raw, ws, scale, keys, rows, visible, pair, v0, v1)
    output_lock.unlock(pipe=tla.pipes.VECTOR)
    scale_lock.unlock(pipe=tla.pipes.VECTOR)


@tla.jit
def _write_owner(keys, src, query, qr, visible, pair, valid0, valid1, CAP: tla.Constexpr[int], FULL_PREFIX: tla.Constexpr[bool] = False):
    page = pair * 2
    begin = (query.to(tla.Int64) * tla.Int64(CAP) + page.to(tla.Int64) * tla.Int64(PAGE))
    if qr == GROUP and valid0 and valid1 and (page + 1) * PAGE < (visible if FULL_PREFIX else visible - (GROUP - 1)):
        shape = tla.make_shape(GROUP, TILE_N)
        gm = tla.make_layout(shape, tla.make_stride(CAP, 1), layoutTag=tla.arch.RowMajor)
        ub = tla.make_layout(shape, tla.make_stride(TILE_N, 1), layoutTag=tla.arch.RowMajor)
        tla.copy(tla.make_tensor(keys.ptr + begin, gm), tla.make_tensor(src, ub))
    else:
        layout = tla.make_layout(
            tla.make_shape(PAGE), tla.make_stride(1), layoutTag=tla.arch.RowMajor
        )
        for row in tla.range(qr):
            row_visible = visible if FULL_PREFIX else visible - (qr - 1 - row)
            row_begin = begin + row.to(tla.Int64) * tla.Int64(CAP)
            for half in (0, 1):
                valid = valid0 if half == 0 else valid1
                if valid and (page + half) * PAGE < row_visible:
                    tla.copy(
                        tla.make_tensor(keys.ptr + row_begin + half * PAGE, layout),
                        tla.make_tensor(src + row * TILE_N + half * PAGE, layout),
                    )


@tla.jit
def _stage_owner_k(l1, l0, m_l1, m_l0, k, valid0, valid1, token0, token1):
    src0 = token0 if valid0 else token1
    src1 = token1 if valid1 else token0
    m_l1.lock(pipe=tla.pipes.MTE2)
    for half in (0, 1):
        tile = tla.get_tile(l1, tla.make_coord(0, half * PAGE), tla.make_shape(DIM, PAGE))
        _copy_k(tile, k, src0 if half == 0 else src1, PAGE)
    m_l1.unlock(pipe=tla.pipes.MTE2)
    m_l1.lock(pipe=tla.pipes.MTE1)
    m_l0.lock(pipe=tla.pipes.MTE1)
    tla.copy(l0, l1)
    m_l0.unlock(pipe=tla.pipes.MTE1)
    m_l1.unlock(pipe=tla.pipes.MTE1)


@tla.jit
def _owner_mmad(c, q, k, m_c, m_q, m_k):
    m_q.lock(pipe=tla.pipes.CUBE)
    m_k.lock(pipe=tla.pipes.CUBE)
    m_c.lock(pipe=tla.pipes.CUBE)
    tla.mmad(c, q, k, init_c=True)
    m_c.unlock(pipe=tla.pipes.CUBE)
    m_k.unlock(pipe=tla.pipes.CUBE)
    m_q.unlock(pipe=tla.pipes.CUBE)


@tla.jit
def _send_score(c, raw, mutex, free, ready, owner: tla.Constexpr[int]):
    mode = (tla.params.L0C2UBMode.NO_SPLIT_VEC_0, tla.params.L0C2UBMode.NO_SPLIT_VEC_1)[owner]
    target = tla.make_tensor(
        raw,
        tla.make_layout(
            tla.make_shape(TILE_M, TILE_N), tla.make_stride(RAW_N, 1),
            layoutTag=tla.arch.RowMajor,
        ),
    )
    tla.cross_core_wait_flag(free, tla.pipes.FIX, aiv_id=owner)
    mutex.lock(pipe=tla.pipes.FIX)
    tla.copy(target, c, tla.params.CopyL0C2DstParams(l0c2ub_mode=mode, relu_enable=True))
    mutex.unlock(pipe=tla.pipes.FIX)
    tla.cross_core_set_flag(ready, tla.pipes.FIX, aiv_id=owner)


@tla.kernel
def qli_ltp_score_dual_owner(
    q: tla.Tensor,
    k: tla.Tensor,
    w: tla.Tensor,
    sq: tla.Tensor,
    sk: tla.Tensor,
    qend: tla.Tensor,
    klen: tla.Tensor,
    table: tla.Tensor,
    keys: tla.Tensor,
    B: tla.Constexpr[int],
    T: tla.Constexpr[int],
    CAP: tla.Constexpr[int],
    WORKERS: tla.Constexpr[int],
    REUSE_K: tla.Constexpr[bool],
) -> None:
    """Score two owner-local BF16 tiles at a time with FP32 scales and reduction.

    Bind contiguous q/k as E4M3FN [T*32,128]/[P,128*128], w/sq as
    [T,32], sk as [P,128] (one floating scale per token), qend/klen as
    int32 [B], table as int32 [B,max_pages], and keys as uint16 [T,CAP].
    Launch with block_num=WORKERS, npu-arch 3510, explicit synchronization.
    CAP is positive, PA128-aligned and no larger than the table capacity.
    The consumer derives valid lengths; keys outside them are unspecified.
    Batches with at most 2048 keys bypass scoring: TopK emits the prefix.
    Query ends must be monotone and end at T. Out-of-range lengths and
    physical page IDs are not dereferenced; no keys are written for them.
    """
    group_width = SUPERGROUP if REUSE_K else GROUP
    physical_pages = k.origin_shape[0]
    assert CAP > 0 and CAP % PAGE == 0 and CAP // PAGE <= table.origin_shape[1]
    assert WORKERS > 0
    dtype = tla.Float8E4M3FN
    # Independent K banks let MTE2/MTE1 prepare the next pair while the
    # cube consumes the previous pair, even with a shuffled page table.
    l1q = tla.allocate(TILE_M * DIM, dtype, tla.AddressSpace.l1, 512)
    l1k = tuple(
        tla.allocate(TILE_N * DIM, dtype, tla.AddressSpace.l1, 512) for _ in (0, 1)
    )
    l0q = tuple(tla.allocate(TILE_M * DIM, dtype, tla.AddressSpace.l0a, 1024) for _ in (0, 1))
    l0k = tuple(
        tla.allocate(TILE_N * DIM, dtype, tla.AddressSpace.l0b, 1024) for _ in (0, 1)
    )
    # Cube and Fixpipe alternate across the two 128 KiB result banks.
    l0c = tuple(
        tla.allocate(TILE_M * TILE_N, tla.Float32, tla.AddressSpace.l0c, 1024)
        for _ in (0, 1)
    )
    raw = (
        tla.allocate(TILE_M * RAW_N, tla.BFloat16, tla.AddressSpace.ub, 256),
        tla.allocate(TILE_M * RAW_N, tla.BFloat16, tla.AddressSpace.ub, 256),
    )
    key_ub = (
        tla.allocate(GROUP * TILE_N, tla.UInt16, tla.AddressSpace.ub, 256),
        tla.allocate(GROUP * TILE_N, tla.UInt16, tla.AddressSpace.ub, 256),
    )
    w_ub = tla.allocate(TILE_M, w.ptr.dtype, tla.AddressSpace.ub, 256)
    sq_ub = tla.allocate(TILE_M, sq.ptr.dtype, tla.AddressSpace.ub, 256)
    ws_ub = tuple(tla.allocate(TILE_M, tla.Float32, tla.AddressSpace.ub, 256) for _ in (0, 1))
    sk_ub = (
        tla.allocate(TILE_N, sk.ptr.dtype, tla.AddressSpace.ub, 256),
        tla.allocate(TILE_N, sk.ptr.dtype, tla.AddressSpace.ub, 256),
    )

    q_layout = tla.make_layout_with_tag((TILE_M, DIM), dtype, tla.arch.zN)
    l1_q = tla.make_tensor(l1q, q_layout)
    l0_q = (tla.make_tensor(l0q[0], q_layout), tla.make_tensor(l0q[1], q_layout))
    k_layout = tla.make_layout_with_tag((DIM, TILE_N), dtype, tla.arch.nZ)
    l1_k = (tla.make_tensor(l1k[0], k_layout), tla.make_tensor(l1k[1], k_layout))
    l0_k = (tla.make_tensor(l0k[0], k_layout), tla.make_tensor(l0k[1], k_layout))
    c_layout = tla.make_layout_with_tag(
        (TILE_M, TILE_N), tla.Float32, tla.arch.L0Clayout
    )
    l0_c = (tla.make_tensor(l0c[0], c_layout), tla.make_tensor(l0c[1], c_layout))

    m_l1q = tla.mutex("ltp_l1q", id=0)
    m_l1k = (tla.mutex("ltp_l1k0", id=1), tla.mutex("ltp_l1k1", id=10))
    m_l0q = (tla.mutex("ltp_l0q0", id=2), tla.mutex("ltp_l0q1", id=13))
    m_l0k = (tla.mutex("ltp_l0k0", id=3), tla.mutex("ltp_l0k1", id=11))
    m_l0c = (tla.mutex("ltp_l0c0", id=4), tla.mutex("ltp_l0c1", id=12))
    m_w = tla.mutex("ltp_weights", id=5)
    m_key = (tla.mutex("ltp_key0", id=6), tla.mutex("ltp_key1", id=7))
    m_sk = (tla.mutex("ltp_ks0", id=8), tla.mutex("ltp_ks1", id=9))
    ready = (tla.cross_flag("ltp_ready0", mode=4), tla.cross_flag("ltp_ready1", mode=4))
    free = (tla.cross_flag("ltp_free0", mode=4), tla.cross_flag("ltp_free1", mode=4))

    with tla.vector():
        for prime_slot in (0, 1):
            tla.cross_core_set_flag(free[prime_slot], tla.pipes.VECTOR, aiv_id=0)
            tla.cross_core_set_flag(free[prime_slot], tla.pipes.VECTOR, aiv_id=1)

    # Partition this exact live-pair count into WORKERS contiguous intervals.
    # Use int64 for the prefix and pointer products, even with int32 metadata.
    total = tla.Int64(0)
    prev = tla.Int32(0)
    metadata_ok = tla.Int32(1)
    for check_b in tla.range(B):
        check_end = qend[check_b]
        check_kv = klen[check_b]
        if check_end < prev or check_end > T:
            metadata_ok = 0
        elif check_end > prev and check_kv > TOPK and check_kv <= CAP:
            check_rows = check_end - prev
            total = total + _owner_live_pairs(
                check_rows, check_kv, (check_rows + group_width - 1) // group_width, REUSE_K
            )
        prev = check_end

    zero64 = tla.Int64(0)
    workers64 = tla.Int64(WORKERS)
    if metadata_ok != 0 and prev == T and total > zero64:
        worker = tla.arch.block_idx().to(tla.Int64)
        # Put the larger partitions first, so short workloads use cores
        # 0..total-1 rather than stranding live pairs on the last core.
        per_worker = total // workers64
        extra = total % workers64
        work_begin = worker * per_worker + _smin(worker, extra)
        work_end = work_begin + per_worker
        if worker < extra:
            work_end = work_end + tla.Int64(1)
        if work_begin < work_end and worker < workers64:
            prev = tla.Int32(0)
            batch_begin = tla.Int64(0)
            owner_phase = tla.Int32(0)
            for batch in tla.range(B):
                end = qend[batch]
                kv = klen[batch]
                if end > prev and kv > TOPK and kv <= CAP and batch_begin < work_end:
                    rows = end - prev
                    groups = (rows + group_width - 1) // group_width
                    batch_end = batch_begin + _owner_live_pairs(rows, kv, groups, REUSE_K)
                    if batch_end > work_begin and batch_end > batch_begin:
                        local_begin = _smax(work_begin, batch_begin) - batch_begin
                        local_end = _smin(work_end, batch_end) - batch_begin
                        lo = tla.Int32(0)
                        hi = groups
                        while lo < hi:
                            mid = lo + (hi - lo) // 2
                            if _owner_live_pairs(rows, kv, mid + 1, REUSE_K) <= local_begin:
                                lo = mid + 1
                            else:
                                hi = mid
                        group = lo
                        group_base = _owner_live_pairs(rows, kv, group, REUSE_K)
                        while group_base < local_end:
                            group_query = prev + group * group_width
                            group_rows = _smin(tla.Int32(group_width), end - group_query)
                            group_visible = kv - (end - group_query - group_rows)
                            pages = (group_visible + PAGE - 1) // PAGE
                            pairs = (pages + 1) // 2
                            pair_begin = _smax(
                                local_begin - group_base, tla.Int64(0)
                            ).to(tla.Int32)
                            pair_end = _smin(
                                local_end - group_base, pairs.to(tla.Int64)
                            ).to(tla.Int32)

                            for qslot in (0, 1):
                                query = group_query + qslot * GROUP
                                qr = _smin(tla.Int32(GROUP), end - query)
                                if qr > 0:
                                    with tla.cube():
                                        qm = qr * HEADS
                                        gm_q = tla.make_tensor(
                                            q.ptr
                                            + query.to(tla.Int64) * tla.Int64(HEADS * DIM),
                                            tla.make_layout(
                                                tla.make_shape(qm, DIM),
                                                tla.make_stride(DIM, 1),
                                                layoutTag=tla.arch.RowMajor,
                                            ),
                                        )
                                        m_l1q.lock(pipe=tla.pipes.MTE2)
                                        tla.copy(
                                            tla.get_tile(
                                                l1_q,
                                                tla.make_coord(0, 0),
                                                tla.make_shape(qm, DIM),
                                            ),
                                            gm_q,
                                        )
                                        m_l1q.unlock(pipe=tla.pipes.MTE2)
                                        m_l1q.lock(pipe=tla.pipes.MTE1)
                                        m_l0q[qslot].lock(pipe=tla.pipes.MTE1)
                                        tla.copy(l0_q[qslot], l1_q)
                                        m_l0q[qslot].unlock(pipe=tla.pipes.MTE1)
                                        m_l1q.unlock(pipe=tla.pipes.MTE1)

                                    with tla.vector():
                                        vi = query
                                        vr = qr
                                        ws = tla.make_tensor(
                                            ws_ub[qslot],
                                            tla.make_layout(
                                                tla.make_shape(TILE_M), tla.make_stride(1)
                                            ),
                                        )
                                        if vr > 0:
                                            layout = tla.make_layout(
                                                tla.make_shape(vr * HEADS),
                                                tla.make_stride(1),
                                                layoutTag=tla.arch.RowMajor,
                                            )
                                            m_w.lock(pipe=tla.pipes.MTE2)
                                            tla.copy(
                                                tla.make_tensor(w_ub, layout),
                                                tla.make_tensor(
                                                    w.ptr + vi.to(tla.Int64) * tla.Int64(HEADS),
                                                    layout,
                                                ),
                                            )
                                            tla.copy(
                                                tla.make_tensor(sq_ub, layout),
                                                tla.make_tensor(
                                                    sq.ptr
                                                    + vi.to(tla.Int64) * tla.Int64(HEADS),
                                                    layout,
                                                ),
                                            )
                                            m_w.unlock(pipe=tla.pipes.MTE2)
                                            m_w.lock(pipe=tla.pipes.VECTOR)
                                            with tla.vec.func(mode="simd"):
                                                full32 = tla.create_mask(
                                                    pattern=tla.mask.ALL, dtype=tla.Float32
                                                )
                                                full16 = tla.create_mask(
                                                    pattern=tla.mask.ALL, dtype=tla.UInt16
                                                )
                                                wide = tla.params.CastParams(
                                                    reg_slot=tla.params.RegSlot.ZERO,
                                                    round_mode=tla.params.RoundMode.CAST_NONE,
                                                )
                                                wl = tla.make_layout(
                                                    tla.make_shape(LANES), tla.make_stride(1)
                                                )
                                                for half in (0, 1):
                                                    w32 = _load_f32(
                                                        tla.make_tensor(w_ub + half * LANES, wl), full16, wide
                                                    )
                                                    s32 = _load_f32(
                                                        tla.make_tensor(sq_ub + half * LANES, wl), full16, wide
                                                    )
                                                    tla.tile_view(
                                                        ws, tla.make_shape(LANES), tla.make_coord(half)
                                                    ).store(tla.mul(w32, s32, mask=full32), mask=full32)
                                            m_w.unlock(pipe=tla.pipes.VECTOR)

                            share_k = group_rows > GROUP if REUSE_K else False
                            stride = tla.Int32(1) if share_k else tla.Int32(2)
                            batches = (pair_end - pair_begin + stride - 1) // stride
                            for batch_tile in tla.range(batches):
                                pair_base = pair_begin + batch_tile * stride
                                for target in (0, 1):
                                    if owner_phase == target:
                                        with tla.cube():
                                            for stage in (0, 1):
                                                cube_pair = pair_base if share_k else pair_base + stage
                                                cube_query = group_query + (stage * GROUP if share_k else 0)
                                                cube_qr = _smin(tla.Int32(GROUP), end - cube_query)
                                                cube_vis = kv - (end - cube_query - cube_qr)
                                                if cube_pair < pair_end:
                                                    cv0, cv1, ct0, ct1 = _tile_pages(
                                                        table, batch, cube_pair, pages, physical_pages,
                                                    )
                                                    if cv0 or cv1:
                                                        # With 8Q, stage 0 feeds both GEMMs, even if
                                                        # its earliest Q rows cannot see the tail pair.
                                                        for k_bank in (0, 1):
                                                            k_select = target if share_k else stage
                                                            if k_select == k_bank:
                                                                if stage == 0 or not share_k:
                                                                    _stage_owner_k(
                                                                        l1_k[k_bank], l0_k[k_bank],
                                                                        m_l1k[k_bank], m_l0k[k_bank],
                                                                        k, cv0, cv1, ct0, ct1,
                                                                    )
                                                                if cube_qr > 0 and cube_pair * TILE_N < cube_vis:
                                                                    for q_bank in (0, 1):
                                                                        q_select = stage if share_k else 0
                                                                        if q_select == q_bank:
                                                                            _owner_mmad(
                                                                                l0_c[stage], l0_q[q_bank], l0_k[k_bank],
                                                                                m_l0c[stage], m_l0q[q_bank], m_l0k[k_bank],
                                                                            )
                                                                    _send_score(
                                                                        l0_c[stage], raw[stage], m_l0c[stage],
                                                                        free[stage], ready[stage], target,
                                                                    )

                                        with tla.vector():
                                            if tla.arch.sub_block_idx() == target:
                                                desc0 = _describe_stage(
                                                    table, batch, pair_base, pair_end, group_query, end,
                                                    kv, pages, physical_pages, share_k, 0,
                                                )
                                                desc1 = _describe_stage(
                                                    table, batch, pair_base, pair_end, group_query, end,
                                                    kv, pages, physical_pages, share_k, 1,
                                                )
                                                # The other AIV can consume its preceding batch
                                                # while this owner waits for both local stages.
                                                for stage in (0, 1):
                                                    _, _, _, _, vv0, vv1, vt0, vt1, vactive = (desc0, desc1)[stage]
                                                    if (vv0 or vv1) and (stage == 0 or not share_k):
                                                        m_sk[stage].lock(pipe=tla.pipes.MTE2)
                                                        _copy_scales(sk_ub[stage], sk, vv0, vv1, vt0, vt1)
                                                        m_sk[stage].unlock(pipe=tla.pipes.MTE2)
                                                    if vactive:
                                                        tla.cross_core_wait_flag(
                                                            ready[stage], tla.pipes.VECTOR, aiv_id=target
                                                        )
                                                for stage in (0, 1):
                                                    rp, _, rr, rv, rv0, rv1, _, _, ractive = (desc0, desc1)[stage]
                                                    if ractive:
                                                        if share_k:
                                                            _consume_owner_score(
                                                                raw[stage], ws_ub[stage], sk_ub[0],
                                                                key_ub[stage], m_sk[0], m_key[stage],
                                                                rr, rv, rp, rv0, rv1,
                                                            )
                                                        else:
                                                            _consume_owner_score(
                                                                raw[stage], ws_ub[0], sk_ub[stage],
                                                                key_ub[stage], m_sk[stage], m_key[stage],
                                                                rr, rv, rp, rv0, rv1,
                                                            )
                                                        tla.cross_core_set_flag(
                                                            free[stage], tla.pipes.VECTOR, aiv_id=target
                                                        )

                                                # Defer keyed output until both score stages
                                                # have been reduced in the private UB.
                                                for stage in (0, 1):
                                                    wp, wq, wr, wv, wv0, wv1, _, _, wactive = (desc0, desc1)[stage]
                                                    if wactive:
                                                        m_key[stage].lock(pipe=tla.pipes.MTE3)
                                                        _write_owner(
                                                            keys, key_ub[stage], wq, wr, wv,
                                                            wp, wv0, wv1, CAP,
                                                        )
                                                        m_key[stage].unlock(pipe=tla.pipes.MTE3)
                                owner_phase = 1 - owner_phase
                            group_base = group_base + pairs.to(tla.Int64)
                            group = group + 1
                    batch_begin = batch_end
                prev = end

    with tla.cube():
        for drain_slot in (0, 1):
            tla.cross_core_wait_flag(free[drain_slot], tla.pipes.FIX, aiv_id=0)
            tla.cross_core_wait_flag(free[drain_slot], tla.pipes.FIX, aiv_id=1)
        tla.pipe_barrier(tla.pipes.ALL)
    with tla.vector():
        tla.pipe_barrier(tla.pipes.ALL)
