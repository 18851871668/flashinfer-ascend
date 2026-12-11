# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# See the License for the specific language governing permissions and limitations under the License.

"""CPU and Ascend 950 oracle checks for the FP8 TND/PA128 LTP indexer."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import accumulate
from typing import NamedTuple

import pytest
import torch

PAGE = 128
HEADS = 32
DIM = 128
TOPK = 2048
PROD_PAGES = 11136
PROD_TABLE_PAGES = 8256


@dataclass(frozen=True)
class Workload:
    """Synthetic ragged lengths and allocation policy; lengths count tokens."""

    q_lens: tuple[int, ...]
    kv_lens: tuple[int, ...]
    production_capacity: bool = False
    shared_pages: bool = False
    table_pages: int | None = None
    physical_pages: int | None = None
    seed: int = 0
    contiguous_pages: bool = False


class Inputs(NamedTuple):
    q: torch.Tensor
    k: torch.Tensor
    w: torch.Tensor
    sq: torch.Tensor
    sk: torch.Tensor
    qend: torch.Tensor
    klen: torch.Tensor
    block_table: torch.Tensor

    def to(self, device: torch.device) -> Inputs:
        return Inputs(*(tensor.to(device) for tensor in self))


def pages_for(tokens: int) -> int:
    return (tokens + PAGE - 1) // PAGE


def build_inputs(spec: Workload) -> Inputs:
    """Build contiguous CPU tensors in the public ABI, with shuffled physical pages.

    Small capacities default to what the workload needs. The production switch
    fixes both storage axes even when actual lengths are much shorter. By default
    active logical pages in different batches use disjoint physical pages.
    """
    batch, total = len(spec.q_lens), sum(spec.q_lens)
    if not 1 <= batch <= 64 or not 1 <= total <= 256 or len(spec.kv_lens) != batch:
        raise ValueError("expected T=1..256, B=1..64 and one KV length per sequence")
    if any(n < 0 for n in (*spec.q_lens, *spec.kv_lens)):
        raise ValueError("sequence lengths cannot be negative")

    counts = [pages_for(n) for n in spec.kv_lens]
    minimum_table = max(1, max(counts))
    minimum_physical = max(counts) if spec.shared_pages else sum(counts)
    if spec.production_capacity:
        if spec.table_pages is not None or spec.physical_pages is not None:
            raise ValueError("do not override page capacities in production-capacity mode")
        width, physical = PROD_TABLE_PAGES, PROD_PAGES
    else:
        width = minimum_table if spec.table_pages is None else spec.table_pages
        physical = max(1, minimum_physical) if spec.physical_pages is None else spec.physical_pages
    if not minimum_table <= width <= PROD_TABLE_PAGES or physical < max(1, minimum_physical):
        raise ValueError("invalid table or physical capacity; use shared pages only if intended")

    rng = torch.Generator(device="cpu").manual_seed(spec.seed)
    permutation = torch.randperm(physical, generator=rng, dtype=torch.int32)
    table = torch.full((batch, width), -1, dtype=torch.int32)
    offset = 0
    for row, count in enumerate(counts):
        table[row, :count] = permutation[offset:offset + count]
        if not spec.shared_pages:
            offset += count

    def fp8(shape):
        # Small finite E4M3 codes and dyadic w/scales make cutoff tests insensitive
        # to FP32 accumulation order while still exercising nontrivial scaling.
        return torch.randint(-8, 9, shape, generator=rng, dtype=torch.int8).to(torch.float8_e4m3fn)

    inputs = Inputs(
        fp8((total, HEADS, DIM)),
        fp8((physical, PAGE, 1, DIM)),
        torch.randint(-16, 17, (total, HEADS), generator=rng).to(torch.bfloat16).mul_(0.125),
        torch.randint(1, 9, (total, HEADS), generator=rng).float().mul_(0.125),
        torch.randint(1, 9, (physical, PAGE, 1), generator=rng).float().mul_(0.125),
        torch.tensor(tuple(accumulate(spec.q_lens)), dtype=torch.int32),
        torch.tensor(spec.kv_lens, dtype=torch.int32),
        table,
    )
    if not spec.contiguous_pages:
        return inputs
    # Change only the physical order, not the data seen through the table.
    order = permutation.long()
    inverse = torch.empty_like(permutation)
    inverse[order] = torch.arange(physical, dtype=torch.int32)
    live = table >= 0
    table[live] = inverse[table[live].long()]
    return inputs._replace(
        k=inputs.k.view(torch.uint8).index_select(0, order).view(inputs.k.dtype),
        sk=inputs.sk.index_select(0, order),
    )


def visible_lengths(q_len: int, kv_len: int) -> tuple[int, ...]:
    """Right-down causal: the last query sees exactly kv_len keys."""
    return tuple(max(0, kv_len - q_len + i + 1) for i in range(q_len))


def reference_scores(inputs: Inputs, chunk_keys: int = 4096) -> list[torch.Tensor]:
    """Per-row CPU scores, in logical key order, truncated to causal visibility."""
    q, k, w, sq, sk, qend, klen, table = inputs
    if any(t.device.type != "cpu" for t in inputs) or chunk_keys < 1:
        raise ValueError("reference_scores requires CPU inputs and a positive chunk size")
    rows = []
    start = 0
    # Index bytes instead of indexing float8 tensors directly (CPU support varies).
    k_bytes = k.view(torch.uint8)
    for batch, (end, length) in enumerate(zip(qend.tolist(), klen.tolist(), strict=True)):
        count = end - start
        if count == 0:
            continue
        if length == 0:
            rows.extend(torch.empty(0, dtype=torch.bfloat16) for _ in range(count))
            start = end
            continue
        q32 = q[start:end].float().reshape(count * HEADS, DIM)
        head_scale = (w[start:end].float() * sq[start:end]).unsqueeze(-1)
        scores = torch.empty((count, length), dtype=torch.bfloat16)
        for left in range(0, length, chunk_keys):
            right = min(left + chunk_keys, length)
            logical = torch.arange(left, right)
            physical = table[batch, logical // PAGE].long()
            assert ((0 <= physical) & (physical < k.shape[0])).all(), "invalid active page"
            slots = logical % PAGE
            keys = k_bytes[physical, slots, 0].view(torch.float8_e4m3fn).float()
            dot = (q32 @ keys.T).reshape(count, HEADS, right - left)
            weighted = (dot.clamp_min_(0) * head_scale).sum(dim=1)
            scores[:, left:right] = (weighted * sk[physical, slots, 0]).to(torch.bfloat16)
        rows.extend(scores[i, :v] for i, v in enumerate(visible_lengths(count, length)))
        start = end
    return rows


def reference_scores_bf16_intermediate(inputs: Inputs, chunk_keys: int = 4096) -> list[torch.Tensor]:
    """DeepGEMM-style BF16 score handoff and sequential weighted reduction."""
    q, k, w, sq, sk, qend, klen, table = inputs
    if any(t.device.type != "cpu" for t in inputs) or chunk_keys < 1:
        raise ValueError("reference_scores_bf16_intermediate requires CPU inputs and a positive chunk size")
    rows = []
    k_bytes = k.view(torch.uint8)
    start = 0
    for batch, (end, length) in enumerate(zip(qend.tolist(), klen.tolist(), strict=True)):
        count = end - start
        if not count:
            continue
        if length == 0:
            rows.extend(torch.empty(0, dtype=torch.bfloat16) for _ in range(count))
            start = end
            continue
        q32 = q[start:end].float().reshape(count * HEADS, DIM)
        head_weight = (w[start:end].float() * sq[start:end]).to(torch.bfloat16)
        scores = torch.empty((count, length), dtype=torch.bfloat16)
        for left in range(0, length, chunk_keys):
            right = min(left + chunk_keys, length)
            logical = torch.arange(left, right)
            physical = table[batch, logical // PAGE].long()
            assert ((0 <= physical) & (physical < k.shape[0])).all(), "invalid active page"
            slots = logical % PAGE
            keys = k_bytes[physical, slots, 0].view(torch.float8_e4m3fn).float()
            dot = (q32 @ keys.T).reshape(count, HEADS, right - left)
            dot_bf16 = dot.clamp_min_(0).to(torch.bfloat16)
            acc = torch.zeros((count, right - left), dtype=torch.bfloat16)
            for head in range(HEADS):
                product = (dot_bf16[:, head].float() * head_weight[:, head, None].float()).to(torch.bfloat16)
                acc = (acc.float() + product.float()).to(torch.bfloat16)
            scores[:, left:right] = (
                acc.float() * sk[physical, slots, 0][None, :]
            ).to(torch.bfloat16)
        rows.extend(scores[i, :v] for i, v in enumerate(visible_lengths(count, length)))
        start = end
    return rows


def topk_quality(reference: list[torch.Tensor], candidate: list[torch.Tensor]) -> dict[str, float]:
    """Summarize overlap and exact-score regret; ties may change membership."""
    if len(reference) != len(candidate):
        raise ValueError("score lists must have matching row counts")
    recalls, regrets, abs_errors, rel_errors, cutoff_gaps = [], [], [], [], []
    for exact, approx in zip(reference, candidate, strict=True):
        if exact.shape != approx.shape:
            raise ValueError("score rows must have matching shapes")
        n = exact.numel()
        if n == 0:
            continue
        error = (approx.float() - exact.float()).abs()
        abs_errors.append(error)
        rel_errors.append(error / exact.float().abs().clamp_min(1e-6))
        take = min(TOPK, n)
        if n <= TOPK:
            recalls.append(1.0)
            regrets.append(0.0)
            continue
        ref_ids = torch.topk(exact.float(), take, sorted=False).indices
        candidate_ids = torch.topk(approx.float(), take, sorted=False).indices
        recalls.append(len(set(ref_ids.tolist()) & set(candidate_ids.tolist())) / take)
        exact_values = exact.float()
        exact_sum = exact_values[ref_ids].sum()
        candidate_sum = exact_values[candidate_ids].sum()
        regrets.append(float((exact_sum - candidate_sum).clamp_min(0) / exact_sum.abs().clamp_min(1e-6)))
        ordered = torch.topk(exact_values, take, sorted=True).values
        cutoff_gaps.append(float(ordered[-1] - ordered[-2]))
    if not recalls:
        return {"recall_min": 1.0, "recall_mean": 1.0, "regret_max": 0.0,
                "regret_mean": 0.0, "abs_error_max": 0.0, "rel_error_median": 0.0,
                "cutoff_gap_min": 0.0}
    all_abs = torch.cat(abs_errors) if abs_errors else torch.zeros(1)
    all_rel = torch.cat(rel_errors) if rel_errors else torch.zeros(1)
    return {
        "recall_min": min(recalls),
        "recall_mean": sum(recalls) / len(recalls),
        "regret_max": max(regrets),
        "regret_mean": sum(regrets) / len(regrets),
        "abs_error_max": float(all_abs.max()),
        "rel_error_median": float(all_rel.median()),
        "cutoff_gap_min": min(cutoff_gaps, default=0.0),
    }


def assert_topk(indices: torch.Tensor, scores: list[torch.Tensor]) -> None:
    """Check shape, valid-prefix size, sentinel padding, and BF16 Top-K sets.

    Ordering is not checked. All scores above the cutoff must be represented;
    any distinct indices exactly at the cutoff can fill the remaining slots.
    """
    assert isinstance(indices, torch.Tensor), f"expected indices tensor, got {type(indices)}"
    assert indices.shape == (len(scores), 1, TOPK), indices.shape
    assert indices.dtype == torch.int32, indices.dtype
    for row, (actual, score) in enumerate(zip(indices.cpu()[:, 0], scores, strict=True)):
        visible = score.numel()
        count = min(visible, TOPK)
        context = f"row={row}, visible={visible}, take={count}"
        assert (actual[count:] == -1).all(), f"bad -1 padding: {context}"
        picked = actual[:count].long()
        assert ((0 <= picked) & (picked < visible)).all(), f"invalid logical key index: {context}"
        assert picked.unique().numel() == count, f"duplicate keys: {context}"
        if visible <= TOPK:
            continue  # count unique in-range entries already implies every visible key.
        cutoff = torch.topk(score, TOPK, sorted=False).values.min()
        selected = score[picked]
        assert (selected >= cutoff).all(), f"selected a key below BF16 cutoff {cutoff}: {context}"
        assert (selected > cutoff).sum() == (score > cutoff).sum(), f"missing above-cutoff key: {context}"


def _tie_inputs() -> Inputs:
    inputs = build_inputs(Workload((4,), (TOPK + 9,), table_pages=20, seed=11))
    q, k, w, sq, sk, _, _, table = inputs
    # A single nonzero dot term, predominantly tied scores, plus a strict high
    # and a strict low group in permuted pages. A scaled negative dot exercises ReLU.
    one = torch.tensor(1.0, dtype=q.dtype).view(torch.uint8).item()
    neg = torch.tensor(-1.0, dtype=q.dtype).view(torch.uint8).item()
    q.view(torch.uint8).zero_()[:, 0, 0] = one
    k.view(torch.uint8).zero_()[:, :, 0, 0] = one
    k.view(torch.uint8)[table[0, 1], :4, 0, 0] = neg
    w.fill_(1)
    sq.fill_(2)
    sk.fill_(1)
    sk[table[0, 2], :4, 0] = 3
    return inputs


def test_cpu_stream_plan_capacity_range():
    from flashinfer.attention.quant_lightning_indexer_ltp.quant_lightning_indexer_ltp import (
        _split_capacity,
        _stream_plan,
    )

    for capacity in (131072, 131200):
        assert _stream_plan(1, 4, capacity) == (8, 16384, 16384)
        assert _stream_plan(2, 8, capacity) == (8, 16384, 16384)
        assert _stream_plan(3, 12, capacity) == (4, 32768, 8960)
        assert _stream_plan(8, 32, capacity) == (2, 28672, 10752)
        assert _stream_plan(12, 48, capacity) == (1, 28672, 10752)
    assert _stream_plan(2, 7, 131072) is None
    assert _stream_plan(3, 12, 131328) is None
    assert _split_capacity(1, 131200) == 131072
    assert _split_capacity(2, 131200) == 131072
    assert _split_capacity(3, 131200) == 131200


def test_cpu_builder_and_visibility():
    spec = Workload((0, 3, 0, 1, 0), (999, 1, 7, 129, 0), table_pages=10, seed=4)
    inputs = build_inputs(spec)
    assert inputs.qend.tolist() == [0, 3, 3, 4, 4]
    assert inputs.klen.tolist() == list(spec.kv_lens)
    assert inputs.q.shape == (4, HEADS, DIM)
    assert inputs.k.shape == (12, PAGE, 1, DIM)
    active = inputs.block_table[inputs.block_table >= 0]
    assert active.unique().numel() == 12
    assert [x.numel() for x in reference_scores(inputs, chunk_keys=127)] == [0, 0, 1, 129]
    empty = build_inputs(Workload((4,), (0,), table_pages=3))
    assert empty.k.shape[0] == 1
    assert empty.block_table.tolist() == [[-1, -1, -1]]
    assert_topk(torch.full((4, 1, TOPK), -1, dtype=torch.int32), reference_scores(empty))


def test_cpu_contiguous_pages_preserve_logical_data():
    from dataclasses import replace

    for shared in (False, True):
        spec = Workload((3, 1), (258, 129), shared_pages=shared, table_pages=8, seed=12)
        shuffled = build_inputs(spec)
        contiguous = build_inputs(replace(spec, contiguous_pages=True))
        assert contiguous.block_table[0, :3].tolist() == [0, 1, 2]
        assert contiguous.block_table[1, :2].tolist() == ([0, 1] if shared else [3, 4])
        for lhs, rhs in zip(reference_scores(shuffled), reference_scores(contiguous), strict=True):
            assert torch.equal(lhs, rhs)


def test_cpu_bf16_intermediate_quality():
    inputs = build_inputs(Workload((4, 4), (4097, 8193), shared_pages=True, seed=101))
    exact = reference_scores(inputs, chunk_keys=1024)
    approximate = reference_scores_bf16_intermediate(inputs, chunk_keys=1024)
    quality = topk_quality(exact, approximate)
    assert quality["recall_min"] >= 0.99, quality
    assert quality["regret_max"] <= 1e-4, quality
    assert quality["cutoff_gap_min"] >= -2, quality


def test_cpu_reference_and_cutoff():
    inputs = _tie_inputs()
    scores = reference_scores(inputs, chunk_keys=127)
    assert [row.numel() for row in scores] == [2054, 2055, 2056, 2057]
    for row in scores:
        assert row.dtype == torch.bfloat16
        assert row[:128].eq(2).all() and row[128:132].eq(0).all() and row[256:260].eq(6).all()
    indices = torch.stack([torch.argsort(row, stable=True, descending=True)[:TOPK] for row in scores])
    indices = indices.to(torch.int32).unsqueeze(1)
    assert_topk(indices, scores)
    alternate = indices.clone()
    alternate[0, 0, -1] = scores[0].numel() - 1
    assert_topk(alternate, scores)  # Another legitimate choice at the cutoff.
    alternate[0, 0, 0] = 128
    with pytest.raises(AssertionError, match="below BF16 cutoff"):
        assert_topk(alternate, scores)
    alternate[0, 0, 0] = scores[0].numel() - 2
    with pytest.raises(AssertionError, match="missing above-cutoff"):
        assert_topk(alternate, scores)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_npu_ragged_lengths(a5_device):
    device = a5_device
    from flashinfer.attention.quant_lightning_indexer_ltp import quant_lightning_indexer_ltp

    # Exercises K=0, visible=0 with nonempty K, 127/128/129, and 2047/2048/2049.
    cpu = build_inputs(Workload((1, 4, 3, 3), (0, 2, 129, 2049), table_pages=32, seed=3))
    scores = reference_scores(cpu)
    assert [x.numel() for x in scores] == [0, 0, 0, 1, 2, 127, 128, 129, 2047, 2048, 2049]
    inputs = cpu.to(device)
    assert_topk(quant_lightning_indexer_ltp(*inputs, max_kv_len=2050), scores)
    assert_topk(quant_lightning_indexer_ltp(*inputs), scores)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_npu_empty_batches_and_shared_pages(a5_device):
    device = a5_device
    from flashinfer.attention.quant_lightning_indexer_ltp import quant_lightning_indexer_ltp

    cpu = build_inputs(Workload((0, 3, 0, 1, 0), (129, 650, 218, 2050, 0), shared_pages=True, seed=21))
    assert_topk(quant_lightning_indexer_ltp(*cpu.to(device)), reference_scores(cpu))


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_npu_prepared_cutoff(a5_device):
    device = a5_device
    from flashinfer.attention.quant_lightning_indexer_ltp import prepare_quant_lightning_indexer_ltp, quant_lightning_indexer_ltp

    cpu = _tie_inputs()
    scores = reference_scores(cpu)
    inputs = cpu.to(device)
    bound = TOPK + 9
    assert_topk(quant_lightning_indexer_ltp(*inputs, max_kv_len=bound), scores)
    run = prepare_quant_lightning_indexer_ltp(*inputs, max_kv_len=bound)
    first = run()
    assert_topk(first, scores)
    # Metadata is device-resident; replay with a shorter length inside the bound.
    cpu.klen.fill_(PAGE + 1)
    inputs.klen.copy_(cpu.klen)
    second = run()
    assert second.data_ptr() == first.data_ptr(), "prepared call should reuse output storage"
    assert_topk(second, reference_scores(cpu))


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_npu_split_topk_ties_and_length_update(a5_device):
    device = a5_device
    from flashinfer.attention.quant_lightning_indexer_ltp import prepare_quant_lightning_indexer_ltp

    cpu = build_inputs(Workload((4, 0, 3, 1), (131071, 0, 2049, 128), shared_pages=True, seed=57))
    # All live scores tie below zero; padded candidate slots cannot outrank them.
    cpu.q.view(torch.uint8).fill_(0x38)  # E4M3 encoding of 1
    cpu.k.view(torch.uint8).fill_(0x38)
    cpu.w.fill_(-1)
    cpu.sq.fill_(1)
    cpu.sk.fill_(1)
    inputs = cpu.to(device)
    run = prepare_quant_lightning_indexer_ltp(*inputs, max_kv_len=131072)
    assert run.splits == 8
    assert_topk(run(), reference_scores(cpu))
    assert torch.equal(run.output[0, 0].cpu().sort().values, torch.arange(TOPK, dtype=torch.int32))

    cpu.klen[0] = 2047
    inputs.klen.copy_(cpu.klen)
    assert_topk(run(), reference_scores(cpu))


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_npu_stream_topk_matches_reference(a5_device):
    device = a5_device
    from flashinfer.attention.quant_lightning_indexer_ltp import prepare_quant_lightning_indexer_ltp

    for kv_len in (131072, 131192):
        cpu = build_inputs(Workload((4,) * 3, (kv_len, kv_len, kv_len - 5),
                                    production_capacity=True, shared_pages=True, seed=52))
        scores = reference_scores(cpu, chunk_keys=8192)
        run = prepare_quant_lightning_indexer_ltp(
            *cpu.to(device), max_kv_len=kv_len, topk_mode="stream")
        assert run.topk_mode == "stream"
        assert run.splits == 4
        assert_topk(run(), scores)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_npu_small_model_stream_topk_ties_and_length_update(a5_device):
    device = a5_device
    from flashinfer.attention.quant_lightning_indexer_ltp import prepare_quant_lightning_indexer_ltp

    # The public shape matches B=2/T=8, while the device metadata is ragged.
    cpu = build_inputs(Workload((7, 1), (131192, 2049), shared_pages=True, seed=17))
    cpu.q.view(torch.uint8).fill_(0x38)
    cpu.k.view(torch.uint8).fill_(0x38)
    cpu.w.fill_(-1)
    cpu.sq.fill_(1)
    cpu.sk.fill_(1)
    inputs = cpu.to(device)
    run = prepare_quant_lightning_indexer_ltp(*inputs, max_kv_len=131200)
    assert run.topk_mode == "stream"
    assert run.splits == 8
    assert_topk(run(), reference_scores(cpu))

    # A replay moves the long row to the direct short-row epilogue.
    cpu.klen[0] = 2047
    inputs.klen.copy_(cpu.klen)
    assert_topk(run(), reference_scores(cpu))


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_npu_large_model_shape(a5_device):
    device = a5_device
    from flashinfer.attention.quant_lightning_indexer_ltp import quant_lightning_indexer_ltp

    cpu = build_inputs(Workload((4,) * 64, (64,) * 64, shared_pages=True,
                                table_pages=16, seed=61))
    assert cpu.q.shape == (256, HEADS, DIM)
    assert cpu.block_table.shape == (64, 16)
    assert cpu.qend[-1].item() == 256
    assert_topk(quant_lightning_indexer_ltp(*cpu.to(device), max_kv_len=2048),
                reference_scores(cpu))


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_npu_production_shape_multiple_trunks(a5_device):
    device = a5_device
    from flashinfer.attention.quant_lightning_indexer_ltp import quant_lightning_indexer_ltp

    cpu = build_inputs(Workload((4,) * 8, (16385, 28673, 33261, 58173, 2048, 2049, 0, 129),
                                production_capacity=True, seed=52))
    scores = reference_scores(cpu)
    inputs = cpu.to(device)
    assert_topk(quant_lightning_indexer_ltp(*inputs, max_kv_len=58173), scores)
    assert_topk(quant_lightning_indexer_ltp(*inputs), scores)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_npu_multiple_query_groups(a5_device):
    device = a5_device
    from flashinfer.attention.quant_lightning_indexer_ltp import quant_lightning_indexer_ltp

    cpu = build_inputs(Workload((48,), (2179,), seed=49))
    assert_topk(quant_lightning_indexer_ltp(*cpu.to(device)), reference_scores(cpu))


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("scored_rows,pages", [(8, 17), (19, 129)])
def test_npu_mxfp8_cube_block_scales(scored_rows, pages, a5_device):
    device = a5_device
    from flashinfer.attention.quant_lightning_indexer_ltp import (
        prepare_quant_lightning_indexer_ltp_mxfp8, quant_lightning_indexer_ltp_mxfp8,
    )

    # Select one of four dot-product blocks at each key, with independent
    # powers of two on Q and K. Use a fragmented page order and both score signs.
    # The longer request refills all four K scale stages and has a short Q tail.
    rows = scored_rows + 2
    tokens = torch.arange(pages * PAGE)
    block = tokens % 4
    key_exponent = (tokens // 4) % 4
    query_exponent = (torch.arange(rows)[:, None] + torch.arange(4)) % 4
    q = torch.ones((rows, 1, HEADS, DIM)).to(torch.float8_e4m3fn)
    q_scale = (127 + query_exponent).to(torch.uint8)
    q_scale = q_scale[:, None, None, :].expand(rows, 1, HEADS, 4).contiguous().view(torch.int16)
    k = torch.zeros((pages * PAGE, DIM))
    k.view(-1, 4, 32)[tokens, block] = 1
    k_scale = torch.full((pages * PAGE, 4), 127, dtype=torch.uint8)
    k_scale[tokens, block] = (127 + key_exponent).to(torch.uint8)
    payload = k.to(torch.float8_e4m3fn).view(torch.uint8).reshape(pages, -1)
    cache = torch.cat((payload, k_scale.reshape(pages, -1)), dim=1).view(pages, PAGE, 1, 132)
    weights = torch.zeros((rows, HEADS), dtype=torch.bfloat16)
    weights[:, 0] = torch.where(torch.arange(rows) % 2 == 0, 1, -1)
    lens = torch.tensor([*range(pages * PAGE - scored_rows + 1, pages * PAGE + 1), 0, 130], dtype=torch.int32)
    indices = torch.tensor([0] * scored_rows + [1, 2], dtype=torch.int32)
    mapping = torch.randperm(pages, generator=torch.Generator().manual_seed(91), dtype=torch.int32)
    table = mapping.expand(rows, pages).contiguous()
    physical = mapping[tokens // PAGE] * PAGE + tokens % PAGE
    score = 32 * torch.exp2(query_exponent[:, block[physical]] + key_exponent[physical])
    score = (score * weights[:, :1]).to(torch.bfloat16)
    golden = [line[:length] for line, length in zip(score, lens)]
    args = (
        (q.to(device), q_scale.to(device)), cache.to(device), weights.to(device),
        lens[:, None].to(device), table.to(device), indices.to(device),
    )
    for reuse in (False, True):
        plan = prepare_quant_lightning_indexer_ltp_mxfp8(
            *args, max_context_len=pages * PAGE, reuse_k_8q=reuse,
        )
        assert_topk(plan(), golden)
        keys = plan.keys.view(torch.int16).cpu().int() & 0xFFFF
        decoded = (keys ^ torch.where(keys >= 0x8000, 0x8000, 0xFFFF)).to(torch.int16)
        decoded = decoded.view(torch.bfloat16)
        for row in range(scored_rows):
            assert torch.equal(decoded[row, :lens[row]], golden[row])
    short = (*args[:3], lens.clamp(max=128)[:, None].to(device), *args[4:])
    output = quant_lightning_indexer_ltp_mxfp8(*short, max_context_len=128).cpu()
    assert torch.equal(output[0, 0, :128], torch.arange(128))
    assert (output[0, 0, 128:] == -1).all()
    assert (output[scored_rows] == -1).all()
