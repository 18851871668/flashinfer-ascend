"""PA128 scoring for native E4M3FN DCP on Ascend 950."""

from __future__ import annotations

import catlass.tla as tla

from ..quant_lightning_indexer_ltp.kernel import (
    DIM,
    GROUP,
    HALF_M,
    HEADS,
    PAGE,
    RAW_N,
    TILE_M,
    TILE_N,
    _load_f32,
    _reduce_dense_4q,
    _reduce_pair,
    _smax,
    _smin,
    _write_dense_4q,
)


from .bf16_epilogue import _reduce_bf16_dense, _reduce_bf16_pair


@tla.jit
def _visible(upper, local_length, period, rank_offset, interleave):
    upper = _smax(upper, tla.Int32(0))
    cycles = upper // period
    tail = _smin(_smax(upper % period - rank_offset, tla.Int32(0)), interleave)
    return _smin(local_length, cycles * interleave + tail)


@tla.jit
def _pair_count(visible):
    return ((visible + TILE_N - 1) // TILE_N).to(tla.Int64)


@tla.jit
def _prefetch_k(
    k,
    table,
    batch,
    pair,
    pages,
    physical_pages,
    l1_k,
    mutex,
    BYPASS_KEY_L2: tla.Constexpr[bool],
    KEY_STRIDE: tla.Constexpr[int],
):
    page = pair * 2
    phys0 = table[batch, page]
    phys1 = tla.Int32(-1)
    if page + 1 < pages:
        phys1 = table[batch, page + 1]
    valid0 = phys0 >= 0 and phys0 < physical_pages
    valid1 = phys1 >= 0 and phys1 < physical_pages
    if valid0 or valid1:
        src0 = phys0 if valid0 else phys1
        src1 = phys1 if valid1 else phys0
        mutex.lock(pipe=tla.pipes.MTE2)
        for half in (0, 1):
            dst = tla.get_tile(
                l1_k, tla.make_coord(0, half * PAGE), tla.make_shape(DIM, PAGE)
            )
            phys = src0 if half == 0 else src1
            src = tla.make_tensor(
                k.ptr + phys.to(tla.Int64) * tla.Int64(KEY_STRIDE),
                tla.make_layout(
                    tla.make_shape(DIM, PAGE),
                    tla.make_stride(1, DIM),
                    layoutTag=tla.arch.ColumnMajor,
                ),
            )
            tla.copy(
                dst,
                src,
                cache_policy=(
                    tla.params.CachePolicy.DISABLE
                    if BYPASS_KEY_L2
                    else tla.params.CachePolicy.NORMAL
                ),
            )
        mutex.unlock(pipe=tla.pipes.MTE2)


@tla.kernel
def qli_dcp_score(
    q: tla.Tensor,
    k: tla.Tensor,
    w: tla.Tensor,
    sq: tla.Tensor,
    sk: tla.Tensor,
    qend: tla.Tensor,
    klen: tla.Tensor,
    global_end: tla.Tensor,
    table: tla.Tensor,
    keys: tla.Tensor,
    B: tla.Constexpr[int],
    T: tla.Constexpr[int],
    CAP: tla.Constexpr[int],
    WORKERS: tla.Constexpr[int],
    PERIOD: tla.Constexpr[int],
    RANK_OFFSET: tla.Constexpr[int],
    INTERLEAVE: tla.Constexpr[int],
    FIXPIPE_BF16: tla.Constexpr[bool],
    KEY_STRIDE: tla.Constexpr[int],
    SCALE_STRIDE: tla.Constexpr[int],
) -> None:
    """Score the visible prefix of the last query for each request.

    Earlier rows share the same PA128 reads. TopK applies their individual
    causal bounds before consuming the ranking keys.
    """
    physical_pages = k.origin_shape[0]
    assert CAP > 0 and CAP % PAGE == 0 and CAP // PAGE <= table.origin_shape[1]
    assert WORKERS > 0
    dtype = tla.Float8E4M3FN
    # Specialize the Key cache policy for the measured 4Q shape family.
    # T == GROUP * B is a shape check; request lengths still come from metadata.
    BYPASS_KEY_L2 = (
        B >= 20
        and T == GROUP * B
        and 256 * PAGE <= CAP <= 264 * PAGE
        and PERIOD == 4 * PAGE
        and INTERLEAVE == PAGE
    )
    # L1 stages two future page pairs. The two L0B/L0C paths still
    # alternate by the current pair to keep Cube and Fixpipe overlapped.
    l1q = tla.allocate(TILE_M * DIM, dtype, tla.AddressSpace.l1, 512)
    l1k = tuple(
        tla.allocate(TILE_N * DIM, dtype, tla.AddressSpace.l1, 512) for _ in (0, 1, 2)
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
    raw_dtype = tla.BFloat16 if FIXPIPE_BF16 else tla.Float32
    raw = (
        tla.allocate(HALF_M * RAW_N, raw_dtype, tla.AddressSpace.ub, 256),
        tla.allocate(HALF_M * RAW_N, raw_dtype, tla.AddressSpace.ub, 256),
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
    l1_k = tuple(tla.make_tensor(ptr, k_layout) for ptr in l1k)
    l0_k = (tla.make_tensor(l0k[0], k_layout), tla.make_tensor(l0k[1], k_layout))
    c_layout = tla.make_layout_with_tag(
        (TILE_M, TILE_N), tla.Float32, tla.arch.L0Clayout
    )
    l0_c = (tla.make_tensor(l0c[0], c_layout), tla.make_tensor(l0c[1], c_layout))

    m_l1q = tla.mutex("dcp_l1q", id=0)
    m_l1k = (
        tla.mutex("dcp_l1k0", id=1),
        tla.mutex("dcp_l1k1", id=10),
        tla.mutex("dcp_l1k2", id=13),
    )
    m_l0q = tla.mutex("dcp_l0q", id=2)
    m_l0k = (tla.mutex("dcp_l0k0", id=3), tla.mutex("dcp_l0k1", id=11))
    m_l0c = (tla.mutex("dcp_l0c0", id=4), tla.mutex("dcp_l0c1", id=12))
    m_w = tla.mutex("dcp_weights", id=5)
    m_key = (tla.mutex("dcp_key0", id=6), tla.mutex("dcp_key1", id=7))
    m_sk = (tla.mutex("dcp_ks0", id=8), tla.mutex("dcp_ks1", id=9))
    ready = (tla.cross_flag("dcp_ready0", mode=4), tla.cross_flag("dcp_ready1", mode=4))
    free = (tla.cross_flag("dcp_free0", mode=4), tla.cross_flag("dcp_free1", mode=4))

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
        elif check_end > prev and check_kv > 0 and check_kv <= CAP:
            check_rows = check_end - prev
            last_visible = _visible(
                global_end[check_b], check_kv, PERIOD, RANK_OFFSET, INTERLEAVE
            )
            total = total + _pair_count(last_visible) * (
                (check_rows + GROUP - 1) // GROUP
            ).to(tla.Int64)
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
                if end > prev and kv > 0 and kv <= CAP and batch_begin < work_end:
                    rows = end - prev
                    groups = (rows + GROUP - 1) // GROUP
                    visible = _visible(
                        global_end[batch], kv, PERIOD, RANK_OFFSET, INTERLEAVE
                    )
                    pairs = _pair_count(visible)
                    batch_end = batch_begin + pairs * groups.to(tla.Int64)
                    if pairs > zero64 and batch_end > work_begin:
                        local_begin = _smax(work_begin, batch_begin) - batch_begin
                        local_end = _smin(work_end, batch_end) - batch_begin
                        group = (local_begin // pairs).to(tla.Int32)
                        group_base = group.to(tla.Int64) * pairs
                        while group_base < local_end:
                            query = prev + group * GROUP
                            qr = _smin(tla.Int32(GROUP), end - query)
                            pages = (visible + PAGE - 1) // PAGE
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

                            # Prime this worker's range. Each next DMA uses a different
                            # L1 bank from the current pair. The bank mutex hands it back
                            # to MTE2 only after the previous MTE1 read has finished.
                            with tla.cube():
                                for warm in tla.range(
                                    pair_begin, _smin(pair_end, pair_begin + 2)
                                ):
                                    for bank in (0, 1, 2):
                                        if warm % 3 == bank:
                                            _prefetch_k(
                                                k,
                                                table,
                                                batch,
                                                warm,
                                                pages,
                                                physical_pages,
                                                l1_k[bank],
                                                m_l1k[bank],
                                                BYPASS_KEY_L2,
                                                KEY_STRIDE,
                                            )

                            for pair in tla.range(pair_begin, pair_end):
                                with tla.cube():
                                    upcoming = pair + 2
                                    if upcoming < pair_end:
                                        for bank in (0, 1, 2):
                                            if upcoming % 3 == bank:
                                                _prefetch_k(
                                                    k,
                                                    table,
                                                    batch,
                                                    upcoming,
                                                    pages,
                                                    physical_pages,
                                                    l1_k[bank],
                                                    m_l1k[bank],
                                                    BYPASS_KEY_L2,
                                                    KEY_STRIDE,
                                                )
                                page0 = pair * 2
                                page1 = page0 + 1
                                phys0 = table[batch, page0]
                                phys1 = tla.Int32(-1)
                                if page1 < pages:
                                    phys1 = table[batch, page1]
                                valid0 = phys0 >= 0 and phys0 < physical_pages
                                valid1 = phys1 >= 0 and phys1 < physical_pages
                                if valid0 or valid1:
                                    for slot in (0, 1):
                                        if pair % 2 == slot:
                                            with tla.cube():
                                                for bank in (0, 1, 2):
                                                    if pair % 3 == bank:
                                                        m_l1k[bank].lock(
                                                            pipe=tla.pipes.MTE1
                                                        )
                                                        m_l0k[slot].lock(
                                                            pipe=tla.pipes.MTE1
                                                        )
                                                        tla.copy(l0_k[slot], l1_k[bank])
                                                        m_l0k[slot].unlock(
                                                            pipe=tla.pipes.MTE1
                                                        )
                                                        m_l1k[bank].unlock(
                                                            pipe=tla.pipes.MTE1
                                                        )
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
                                                if tla.const_expr(FIXPIPE_BF16):
                                                    # The half-tile transfers support F32 to BF16 and ReLU.
                                                    fix_dst = tla.make_tensor(
                                                        raw[slot],
                                                        tla.make_layout(
                                                            tla.make_shape(
                                                                HALF_M, TILE_N
                                                            ),
                                                            tla.make_stride(RAW_N, 1),
                                                            layoutTag=tla.arch.RowMajor,
                                                        ),
                                                    )
                                                    m_l0c[slot].lock(pipe=tla.pipes.FIX)
                                                    for owner in (0, 1):
                                                        mode = (
                                                            tla.params.L0C2UBMode.NO_SPLIT_VEC_0,
                                                            tla.params.L0C2UBMode.NO_SPLIT_VEC_1,
                                                        )[owner]
                                                        tla.copy(
                                                            fix_dst,
                                                            tla.get_tile(
                                                                l0_c[slot],
                                                                tla.make_coord(
                                                                    owner * HALF_M, 0
                                                                ),
                                                                tla.make_shape(
                                                                    HALF_M, TILE_N
                                                                ),
                                                            ),
                                                            tla.params.CopyL0C2DstParams(
                                                                l0c2ub_mode=mode,
                                                                relu_enable=True,
                                                            ),
                                                        )
                                                else:
                                                    fix_dst = tla.make_tensor(
                                                        raw[slot],
                                                        tla.make_layout(
                                                            tla.make_shape(
                                                                TILE_M, TILE_N
                                                            ),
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
                                                dense = (
                                                    qr == GROUP and valid0 and valid1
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
                                                    if tla.const_expr(FIXPIPE_BF16):
                                                        if dense:
                                                            _reduce_bf16_dense(
                                                                raw[slot],
                                                                ws_ub,
                                                                sk_ub[slot],
                                                                key_ub[slot],
                                                            )
                                                        else:
                                                            _reduce_bf16_pair(
                                                                raw[slot],
                                                                ws_ub,
                                                                sk_ub[slot],
                                                                key_ub[slot],
                                                                vr,
                                                                page0,
                                                                visible,
                                                                valid0,
                                                                valid1,
                                                            )
                                                    else:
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
                                                                visible,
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
                                                            write0 = valid0
                                                            write1 = valid1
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
                            group_base = group_base + pairs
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
