"""Widen BF16 QK tiles for FP32 weighted reduction."""

from __future__ import annotations

import catlass.tla as tla

from ..quant_lightning_indexer_ltp.kernel import (
    HALF_M,
    HEADS,
    LANES,
    PAGE,
    RAW_N,
    TILE_N,
    _load_f32,
    _store_keys,
)


@tla.jit
def _accumulate_row(raw_tile, ws, r, full32, full16, wide, bcast):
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
def _reduce_bf16_pair(raw, wq, sk, keys, vr, page0, first_visible, valid0, valid1):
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
                acc0, acc1, acc2, acc3 = _accumulate_row(
                    raw_tile, ws, r, full32, full16, wide, bcast
                )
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
def _reduce_bf16_dense(raw, wq, sk, keys):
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
            acc = _accumulate_row(raw_tile, ws, r, full32, full16, wide, bcast)
            for seg in (0, 1, 2, 3):
                _store_keys(
                    tla.tile_view(
                        out, tla.make_shape(1, LANES), tla.make_coord(r, seg)
                    ),
                    tla.mul(acc[seg], scales[seg], mask=full32),
                    full32,
                    full16,
                )
