"""Native E4M3FN PA128 scoring stage with paired-page 4Q x 256 tiles."""

from __future__ import annotations

import catlass.tla as tla


PAGE = 128
GROUP = 4
HEADS = 32
DIM = 128
TOPK = 2048
HALF_M = 2 * HEADS
TILE_M = GROUP * HEADS
TILE_N = 2 * PAGE
LANES = 64
# Padding changes UB bank mapping without changing the score tile or arithmetic.
RAW_N = 320


@tla.jit
def _smin(a, b):
    return a if a < b else b  # noqa: FURB136 (DSL scalar comparison)


@tla.jit
def _smax(a, b):
    return a if a > b else b  # noqa: FURB136 (DSL scalar comparison)


@tla.jit
def _live_pairs(rows, kv, groups):
    """Prefix of the flattened (four-query group, live page pair) tasks."""
    # The last row of full group i (one-based) sees kv - rows + 4*i
    # keys. Drop full groups that see no keys before summing their pairs.
    full = _smin(groups, rows // GROUP)
    skip = _smin(full, _smax(tla.Int32(0), (rows - kv) // GROUP))
    count = full - skip
    first = kv - rows + GROUP * (skip + 1) + TILE_N - 1
    # After extracting the first pair count, the remainder advances one
    # unit per group, wrapping every TILE_N/GROUP groups. Sum the wraps in
    # closed form; a worker need not walk earlier query groups.
    prefix = tla.Int64(0)
    if count > 0:
        period = TILE_N // GROUP
        head = (first % TILE_N) // GROUP
        end = head + count
        wraps = end // period
        prefix = (
            count.to(tla.Int64) * (first // TILE_N).to(tla.Int64)
            + wraps.to(tla.Int64) * (wraps - 1).to(tla.Int64) * tla.Int64(period // 2)
            + wraps.to(tla.Int64) * (end % period).to(tla.Int64)
        )
    if groups > full:
        prefix = prefix + ((kv + TILE_N - 1) // TILE_N).to(tla.Int64)
    return prefix


@tla.jit
def _load_f32(tile, mask16, cast_wide):
    if tla.const_expr(tile.ptr.dtype == tla.Float32):
        out = tile.load()
    else:
        out = tile.load(
            params=tla.params.NormalLoadParams(
                load_dist=tla.params.LoadDist.DIST_UNPACK_B16,
            )
        ).to(tla.Float32, cast_wide, mask16)
    return out


@tla.jit
def _store_keys(dst, score, mask32, mask16):
    rounded = score.to(
        tla.BFloat16,
        tla.params.CastParams(
            reg_slot=tla.params.RegSlot.ZERO,
            sat_mode=tla.params.SatMode.NOSAT,
            round_mode=tla.params.RoundMode.CAST_RINT,
        ),
        mask32,
    )
    # BF16 is in even 16-bit lanes after the FP32 cast. Use the same
    # unsigned ordering as V2 and pack those lanes directly to UB.
    bits = rounded.bitcast(tla.UInt16)
    sign = tla.full(0x8000, tla.UInt16)
    flip = tla.where(
        tla.cmp(bits, sign, "ge", mask=mask16),
        tla.full(0xFFFF, tla.UInt16),
        sign,
    )
    dst.store(
        tla.bitwise_xor(bits, flip, mask=mask16),
        params=tla.params.NormalStoreParams(
            store_dist=tla.params.StoreDist.DIST_PACK_B32,
        ),
        mask=mask16,
    )


@tla.jit
def _copy_k(dst, k, offset, width: tla.Constexpr[int]):
    gm_k = tla.make_tensor(
        k.ptr + offset,
        tla.make_layout(
            tla.make_shape(DIM, width),
            tla.make_stride(1, DIM),
            layoutTag=tla.arch.ColumnMajor,
        ),
    )
    tla.copy(dst, gm_k)


@tla.jit
def _accumulate_row(raw_tile, ws, r, full32, bcast):
    acc0 = tla.full(0.0, tla.Float32)
    acc1 = acc0
    acc2 = acc0
    acc3 = acc0
    for h in tla.range(HEADS):
        i = r * HEADS + h
        wh = tla.tile_view(ws, tla.make_shape(1), tla.make_coord(i)).load(params=bcast)
        x0 = tla.tile_view(
            raw_tile, tla.make_shape(1, LANES), tla.make_coord(i, 0)
        ).load()
        x1 = tla.tile_view(
            raw_tile, tla.make_shape(1, LANES), tla.make_coord(i, 1)
        ).load()
        x2 = tla.tile_view(
            raw_tile, tla.make_shape(1, LANES), tla.make_coord(i, 2)
        ).load()
        x3 = tla.tile_view(
            raw_tile, tla.make_shape(1, LANES), tla.make_coord(i, 3)
        ).load()
        # Independent accumulators preserve serial FP32 head order per key.
        acc0 = tla.add(acc0, tla.mul(tla.relu(x0, mask=full32), wh, mask=full32), mask=full32)
        acc1 = tla.add(acc1, tla.mul(tla.relu(x1, mask=full32), wh, mask=full32), mask=full32)
        acc2 = tla.add(acc2, tla.mul(tla.relu(x2, mask=full32), wh, mask=full32), mask=full32)
        acc3 = tla.add(acc3, tla.mul(tla.relu(x3, mask=full32), wh, mask=full32), mask=full32)
    return acc0, acc1, acc2, acc3


@tla.jit
def _reduce_pair(raw, wq, sk, keys, vr, page0, first_visible, valid0, valid1):
    raw_tile = tla.make_tensor(
        raw,
        tla.make_layout(
            tla.make_shape(HALF_M, TILE_N),
            tla.make_stride(RAW_N, 1),
        ),
    )
    ws = tla.make_tensor(
        wq, tla.make_layout(tla.make_shape(HALF_M), tla.make_stride(1))
    )
    ks = tla.make_tensor(
        sk, tla.make_layout(tla.make_shape(TILE_N), tla.make_stride(1))
    )
    out = tla.make_tensor(
        keys, tla.make_layout(tla.make_shape(2, TILE_N), tla.make_stride(TILE_N, 1))
    )
    with tla.vec.func(mode="simd"):
        full32 = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
        full16 = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.UInt16)
        wide = tla.params.CastParams(
            reg_slot=tla.params.RegSlot.ZERO, round_mode=tla.params.RoundMode.CAST_NONE
        )
        bcast = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
        for r in tla.range(vr):
            row_vis = first_visible + r
            write0 = valid0 and page0 * PAGE < row_vis
            write1 = valid1 and (page0 + 1) * PAGE < row_vis
            if write0 or write1:
                acc0, acc1, acc2, acc3 = _accumulate_row(raw_tile, ws, r, full32, bcast)
                for seg in (0, 1, 2, 3):
                    store = write0 if seg < 2 else write1
                    if store:
                        scale = _load_f32(
                            tla.tile_view(
                                ks, tla.make_shape(LANES), tla.make_coord(seg)
                            ),
                            full16,
                            wide,
                        )
                        acc = (acc0, acc1, acc2, acc3)[seg]
                        _store_keys(
                            tla.tile_view(
                                out, tla.make_shape(1, LANES), tla.make_coord(r, seg)
                            ),
                            tla.mul(acc, scale, mask=full32),
                            full32,
                            full16,
                        )


@tla.jit
def _reduce_dense_4q(raw, wq, sk, keys):
    """Branchless two-row AIV epilogue for a fully visible, valid pair."""
    raw_tile = tla.make_tensor(
        raw,
        tla.make_layout(
            tla.make_shape(HALF_M, TILE_N),
            tla.make_stride(RAW_N, 1),
        ),
    )
    ws = tla.make_tensor(
        wq, tla.make_layout(tla.make_shape(HALF_M), tla.make_stride(1))
    )
    ks = tla.make_tensor(
        sk, tla.make_layout(tla.make_shape(TILE_N), tla.make_stride(1))
    )
    out = tla.make_tensor(
        keys, tla.make_layout(tla.make_shape(2, TILE_N), tla.make_stride(TILE_N, 1))
    )
    with tla.vec.func(mode="simd"):
        full32 = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Float32)
        full16 = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.UInt16)
        wide = tla.params.CastParams(
            reg_slot=tla.params.RegSlot.ZERO, round_mode=tla.params.RoundMode.CAST_NONE
        )
        bcast = tla.params.NormalLoadParams(load_dist=tla.params.LoadDist.DIST_BRC_B32)
        scales = tuple(
            _load_f32(
                tla.tile_view(ks, tla.make_shape(LANES), tla.make_coord(seg)),
                full16,
                wide,
            )
            for seg in (0, 1, 2, 3)
        )
        for r in (0, 1):
            acc = _accumulate_row(raw_tile, ws, r, full32, bcast)
            for seg in (0, 1, 2, 3):
                _store_keys(
                    tla.tile_view(
                        out, tla.make_shape(1, LANES), tla.make_coord(r, seg)
                    ),
                    tla.mul(acc[seg], scales[seg], mask=full32),
                    full32,
                    full16,
                )


@tla.jit
def _write_dense_4q(keys, ub, vi, page0, CAP: tla.Constexpr[int]):
    shape = tla.make_shape(2, TILE_N)
    gm_layout = tla.make_layout(
        shape, tla.make_stride(CAP, 1), layoutTag=tla.arch.RowMajor
    )
    ub_layout = tla.make_layout(
        shape, tla.make_stride(TILE_N, 1), layoutTag=tla.arch.RowMajor
    )
    dst = (
        keys.ptr
        + vi.to(tla.Int64) * tla.Int64(CAP)
        + page0.to(tla.Int64) * tla.Int64(PAGE)
    )
    tla.copy(tla.make_tensor(dst, gm_layout), tla.make_tensor(ub, ub_layout))


@tla.kernel
def qli_ltp_score(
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
    KEY_STRIDE: tla.Constexpr[int],
    SCALE_STRIDE: tla.Constexpr[int],
) -> None:
    """Write sortable BF16 score keys for causal, right-aligned TND queries.

    Bind q/k as E4M3FN [T*32,128]/[P,128*128], w/sq as
    [T,32], sk as [P,128] (one floating scale per token), qend/klen as
    int32 [B], table as int32 [B,max_pages], and keys as uint16 [T,CAP].
    K and sk are contiguous within each page and have independent page strides.
    Launch with block_num=WORKERS, npu-arch 3510, explicit synchronization.
    CAP is positive, PA128-aligned and no larger than the table capacity.
    The consumer derives valid lengths; keys outside them are unspecified.
    Batches with at most 2048 keys bypass scoring: TopK emits the prefix.
    Query ends must be monotone and end at T. Out-of-range lengths and
    physical page IDs are not dereferenced; no keys are written for them.
    """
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
    l0q = tla.allocate(TILE_M * DIM, dtype, tla.AddressSpace.l0a, 1024)
    l0k = tuple(
        tla.allocate(TILE_N * DIM, dtype, tla.AddressSpace.l0b, 1024) for _ in (0, 1)
    )
    # Cube and Fixpipe alternate across the two 128 KiB result banks.
    l0c = tuple(
        tla.allocate(TILE_M * TILE_N, tla.Float32, tla.AddressSpace.l0c, 1024)
        for _ in (0, 1)
    )
    raw = (
        tla.allocate(HALF_M * RAW_N, tla.Float32, tla.AddressSpace.ub, 256),
        tla.allocate(HALF_M * RAW_N, tla.Float32, tla.AddressSpace.ub, 256),
    )
    key_ub = (
        tla.allocate(2 * TILE_N, tla.UInt16, tla.AddressSpace.ub, 256),
        tla.allocate(2 * TILE_N, tla.UInt16, tla.AddressSpace.ub, 256),
    )
    w_ub = tla.allocate(HALF_M, w.ptr.dtype, tla.AddressSpace.ub, 256)
    sq_ub = tla.allocate(HALF_M, sq.ptr.dtype, tla.AddressSpace.ub, 256)
    ws_ub = tla.allocate(HALF_M, tla.Float32, tla.AddressSpace.ub, 256)
    sk_ub = (
        tla.allocate(TILE_N, sk.ptr.dtype, tla.AddressSpace.ub, 256),
        tla.allocate(TILE_N, sk.ptr.dtype, tla.AddressSpace.ub, 256),
    )

    q_layout = tla.make_layout_with_tag((TILE_M, DIM), dtype, tla.arch.zN)
    l1_q = tla.make_tensor(l1q, q_layout)
    l0_q = tla.make_tensor(l0q, q_layout)
    k_layout = tla.make_layout_with_tag((DIM, TILE_N), dtype, tla.arch.nZ)
    l1_k = (tla.make_tensor(l1k[0], k_layout), tla.make_tensor(l1k[1], k_layout))
    l0_k = (tla.make_tensor(l0k[0], k_layout), tla.make_tensor(l0k[1], k_layout))
    c_layout = tla.make_layout_with_tag(
        (TILE_M, TILE_N), tla.Float32, tla.arch.L0Clayout
    )
    l0_c = (tla.make_tensor(l0c[0], c_layout), tla.make_tensor(l0c[1], c_layout))

    m_l1q = tla.mutex("ltp_l1q", id=0)
    m_l1k = (tla.mutex("ltp_l1k0", id=1), tla.mutex("ltp_l1k1", id=10))
    m_l0q = tla.mutex("ltp_l0q", id=2)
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
            total = total + _live_pairs(
                check_rows, check_kv, (check_rows + GROUP - 1) // GROUP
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
            for batch in tla.range(B):
                end = qend[batch]
                kv = klen[batch]
                if end > prev and kv > TOPK and kv <= CAP and batch_begin < work_end:
                    rows = end - prev
                    groups = (rows + GROUP - 1) // GROUP
                    batch_end = batch_begin + _live_pairs(rows, kv, groups)
                    if batch_end > work_begin and batch_end > batch_begin:
                        local_begin = _smax(work_begin, batch_begin) - batch_begin
                        local_end = _smin(work_end, batch_end) - batch_begin
                        lo = tla.Int32(0)
                        hi = groups
                        while lo < hi:
                            mid = lo + (hi - lo) // 2
                            if _live_pairs(rows, kv, mid + 1) <= local_begin:
                                lo = mid + 1
                            else:
                                hi = mid
                        group = lo
                        group_base = _live_pairs(rows, kv, group)
                        while group_base < local_end:
                            query = prev + group * GROUP
                            qr = _smin(tla.Int32(GROUP), end - query)
                            visible = kv - (end - query - qr)
                            pages = (visible + PAGE - 1) // PAGE
                            pairs = (pages + 1) // 2
                            pair_begin = _smax(
                                local_begin - group_base, tla.Int64(0)
                            ).to(tla.Int32)
                            pair_end = _smin(
                                local_end - group_base, pairs.to(tla.Int64)
                            ).to(tla.Int32)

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
                                m_l0q.lock(pipe=tla.pipes.MTE1)
                                tla.copy(l0_q, l1_q)
                                m_l0q.unlock(pipe=tla.pipes.MTE1)
                                m_l1q.unlock(pipe=tla.pipes.MTE1)

                            with tla.vector():
                                sub = tla.arch.sub_block_idx()
                                vi = query + sub * 2
                                vr = _smax(
                                    tla.Int32(0), _smin(tla.Int32(2), qr - sub * 2)
                                )
                                ws = tla.make_tensor(
                                    ws_ub,
                                    tla.make_layout(
                                        tla.make_shape(HALF_M), tla.make_stride(1)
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
                                            tla.make_shape(HALF_M), tla.make_stride(1)
                                        )
                                        w32 = _load_f32(
                                            tla.make_tensor(w_ub, wl), full16, wide
                                        )
                                        s32 = _load_f32(
                                            tla.make_tensor(sq_ub, wl), full16, wide
                                        )
                                        ws.store(
                                            tla.mul(w32, s32, mask=full32), mask=full32
                                        )
                                    m_w.unlock(pipe=tla.pipes.VECTOR)

                            for pair in tla.range(pair_begin, pair_end):
                                page0 = pair * 2
                                page1 = page0 + 1
                                phys0 = table[batch, page0]
                                phys1 = tla.Int32(-1)
                                if page1 < pages:
                                    phys1 = table[batch, page1]
                                valid0 = phys0 >= 0 and phys0 < physical_pages
                                valid1 = phys1 >= 0 and phys1 < physical_pages
                                if valid0 or valid1:
                                    # Fill the unused half using the other, in-range page.
                                    # No output is generated for padding or invalid entries.
                                    src0 = phys0 if valid0 else phys1
                                    src1 = phys1 if valid1 else phys0
                                    for slot in (0, 1):
                                        if pair % 2 == slot:
                                            with tla.cube():
                                                m_l1k[slot].lock(pipe=tla.pipes.MTE2)
                                                for k_half in (0, 1):
                                                    phys = src0 if k_half == 0 else src1
                                                    _copy_k(
                                                        tla.get_tile(
                                                            l1_k[slot],
                                                            tla.make_coord(
                                                                0, k_half * PAGE
                                                            ),
                                                            tla.make_shape(DIM, PAGE),
                                                        ),
                                                        k,
                                                        phys.to(tla.Int64) * tla.Int64(KEY_STRIDE),
                                                        PAGE,
                                                    )
                                                m_l1k[slot].unlock(pipe=tla.pipes.MTE2)
                                                m_l1k[slot].lock(pipe=tla.pipes.MTE1)
                                                m_l0k[slot].lock(pipe=tla.pipes.MTE1)
                                                tla.copy(l0_k[slot], l1_k[slot])
                                                m_l0k[slot].unlock(pipe=tla.pipes.MTE1)
                                                m_l1k[slot].unlock(pipe=tla.pipes.MTE1)
                                                m_l0q.lock(pipe=tla.pipes.CUBE)
                                                m_l0k[slot].lock(pipe=tla.pipes.CUBE)
                                                m_l0c[slot].lock(pipe=tla.pipes.CUBE)
                                                tla.mmad(
                                                    l0_c[slot],
                                                    l0_q,
                                                    l0_k[slot],
                                                    init_c=True,
                                                )
                                                m_l0c[slot].unlock(pipe=tla.pipes.CUBE)
                                                m_l0k[slot].unlock(pipe=tla.pipes.CUBE)
                                                m_l0q.unlock(pipe=tla.pipes.CUBE)

                                                tla.cross_core_wait_flag(
                                                    free[slot], tla.pipes.FIX, aiv_id=0
                                                )
                                                tla.cross_core_wait_flag(
                                                    free[slot], tla.pipes.FIX, aiv_id=1
                                                )
                                                fix_dst = tla.make_tensor(
                                                    raw[slot],
                                                    tla.make_layout(
                                                        tla.make_shape(TILE_M, TILE_N),
                                                        tla.make_stride(RAW_N, 1),
                                                        layoutTag=tla.arch.RowMajor,
                                                    ),
                                                )
                                                m_l0c[slot].lock(pipe=tla.pipes.FIX)
                                                tla.copy(
                                                    fix_dst,
                                                    l0_c[slot],
                                                    tla.params.CopyL0C2DstParams(
                                                        l0c2ub_mode=tla.params.L0C2UBMode.SPLIT_M,
                                                    ),
                                                )
                                                m_l0c[slot].unlock(pipe=tla.pipes.FIX)
                                                tla.cross_core_set_flag(
                                                    ready[slot], tla.pipes.FIX, aiv_id=0
                                                )
                                                tla.cross_core_set_flag(
                                                    ready[slot], tla.pipes.FIX, aiv_id=1
                                                )

                                            with tla.vector():
                                                sub = tla.arch.sub_block_idx()
                                                vi = query + sub * 2
                                                vr = _smax(
                                                    tla.Int32(0),
                                                    _smin(tla.Int32(2), qr - sub * 2),
                                                )
                                                # The earliest query in a full group sees
                                                # visible-3 keys. If it reaches page1,
                                                # both pages are writable for every AIV row.
                                                dense = (
                                                    qr == GROUP
                                                    and valid0
                                                    and valid1
                                                    and page1 * PAGE
                                                    < visible - (GROUP - 1)
                                                )
                                                page_layout = tla.make_layout(
                                                    tla.make_shape(PAGE),
                                                    tla.make_stride(1),
                                                    layoutTag=tla.arch.RowMajor,
                                                )
                                                if vr > 0:
                                                    m_sk[slot].lock(pipe=tla.pipes.MTE2)
                                                    for sk_half in (0, 1):
                                                        load_scale = (
                                                            valid0
                                                            if sk_half == 0
                                                            else valid1
                                                        )
                                                        if load_scale:
                                                            phys = (
                                                                phys0
                                                                if sk_half == 0
                                                                else phys1
                                                            )
                                                            offset = phys.to(tla.Int64) * tla.Int64(SCALE_STRIDE)
                                                            tla.copy(
                                                                tla.make_tensor(
                                                                    sk_ub[slot]
                                                                    + sk_half * PAGE,
                                                                    page_layout,
                                                                ),
                                                                tla.make_tensor(
                                                                    sk.ptr + offset,
                                                                    page_layout,
                                                                ),
                                                            )
                                                    m_sk[slot].unlock(
                                                        pipe=tla.pipes.MTE2
                                                    )
                                                tla.cross_core_wait_flag(
                                                    ready[slot],
                                                    tla.pipes.VECTOR,
                                                    aiv_id=0,
                                                )
                                                tla.cross_core_wait_flag(
                                                    ready[slot],
                                                    tla.pipes.VECTOR,
                                                    aiv_id=1,
                                                )
                                                if vr > 0:
                                                    m_sk[slot].lock(
                                                        pipe=tla.pipes.VECTOR
                                                    )
                                                    m_key[slot].lock(
                                                        pipe=tla.pipes.VECTOR
                                                    )
                                                    if dense:
                                                        _reduce_dense_4q(
                                                            raw[slot],
                                                            ws_ub,
                                                            sk_ub[slot],
                                                            key_ub[slot],
                                                        )
                                                    else:
                                                        _reduce_pair(
                                                            raw[slot],
                                                            ws_ub,
                                                            sk_ub[slot],
                                                            key_ub[slot],
                                                            vr,
                                                            page0,
                                                            visible
                                                            - (query + qr - 1 - vi),
                                                            valid0,
                                                            valid1,
                                                        )
                                                    m_key[slot].unlock(
                                                        pipe=tla.pipes.VECTOR
                                                    )
                                                    m_sk[slot].unlock(
                                                        pipe=tla.pipes.VECTOR
                                                    )
                                                tla.cross_core_set_flag(
                                                    free[slot],
                                                    tla.pipes.VECTOR,
                                                    aiv_id=0,
                                                )
                                                tla.cross_core_set_flag(
                                                    free[slot],
                                                    tla.pipes.VECTOR,
                                                    aiv_id=1,
                                                )
                                                if vr > 0:
                                                    m_key[slot].lock(
                                                        pipe=tla.pipes.MTE3
                                                    )
                                                    if dense:
                                                        _write_dense_4q(
                                                            keys,
                                                            key_ub[slot],
                                                            vi,
                                                            page0,
                                                            CAP,
                                                        )
                                                    else:
                                                        pair_layout = tla.make_layout(
                                                            tla.make_shape(TILE_N),
                                                            tla.make_stride(1),
                                                            layoutTag=tla.arch.RowMajor,
                                                        )
                                                        for write_r in tla.range(vr):
                                                            row_vis = visible - (
                                                                query
                                                                + qr
                                                                - 1
                                                                - vi
                                                                - write_r
                                                            )
                                                            write0 = (
                                                                valid0
                                                                and page0 * PAGE
                                                                < row_vis
                                                            )
                                                            write1 = (
                                                                valid1
                                                                and page1 * PAGE
                                                                < row_vis
                                                            )
                                                            gm_row = keys.ptr + (
                                                                vi + write_r
                                                            ).to(tla.Int64) * tla.Int64(
                                                                CAP
                                                            )
                                                            ub_row = (
                                                                key_ub[slot]
                                                                + write_r * TILE_N
                                                            )
                                                            if write0 and write1:
                                                                tla.copy(
                                                                    tla.make_tensor(
                                                                        gm_row
                                                                        + page0.to(
                                                                            tla.Int64
                                                                        )
                                                                        * tla.Int64(
                                                                            PAGE
                                                                        ),
                                                                        pair_layout,
                                                                    ),
                                                                    tla.make_tensor(
                                                                        ub_row,
                                                                        pair_layout,
                                                                    ),
                                                                )
                                                            else:
                                                                for out_half in (0, 1):
                                                                    store = (
                                                                        write0
                                                                        if out_half == 0
                                                                        else write1
                                                                    )
                                                                    if store:
                                                                        out_page = (
                                                                            page0
                                                                            + out_half
                                                                        )
                                                                        tla.copy(
                                                                            tla.make_tensor(
                                                                                gm_row
                                                                                + out_page.to(
                                                                                    tla.Int64
                                                                                )
                                                                                * tla.Int64(
                                                                                    PAGE
                                                                                ),
                                                                                page_layout,
                                                                            ),
                                                                            tla.make_tensor(
                                                                                ub_row
                                                                                + out_half
                                                                                * PAGE,
                                                                                page_layout,
                                                                            ),
                                                                        )
                                                    m_key[slot].unlock(
                                                        pipe=tla.pipes.MTE3
                                                    )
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
