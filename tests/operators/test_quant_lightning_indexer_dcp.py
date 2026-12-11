"""A5 correctness checks against a CPU paged-cache oracle."""

import pytest
import torch

@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("fixpipe_bf16", [False, True], ids=["fp32", "fixpipe-bf16"])
@pytest.mark.parametrize(
    "q_lengths,lengths,global_ends,world,rank,interleave,all_tied",
    [
        ([4, 2, 1, 1], [2401, 15, 0, 8], [7204, 14, 0, 0], 3, 1, 5, False),
        ([0] * 63 + [1], [0] * 63 + [9], [0] * 63 + [19], 2, 1, 4, False),
        ([256], [129], [129], 1, 0, 128, False),
        pytest.param([4], [16387], [32899], 2, 0, 128, False, id="sampled-long"),
        pytest.param(
            [4], [16387], [32899], 2, 0, 128, True, id="sampled-all-tied-fallback"
        ),
        pytest.param([4], [32768], [131072], 4, 0, 128, False, id="32k-single-scan"),
        pytest.param(
            [4], [32768], [131072], 4, 0, 128, True, id="32k-all-tied-fallback"
        ),
        pytest.param(
            [5, 3], [32769, 17], [131073, 17], 4, 0, 128, False, id="32k-mixed-tail"
        ),
        pytest.param([3], [2049], [2049], 1, 0, 128, False, id="exact-topk-boundary"),
    ],
)
def test_dcp_candidates(
    q_lengths, lengths, global_ends, world, rank, interleave, all_tied, fixpipe_bf16, a5_device
):
    from flashinfer.attention.quant_lightning_indexer_dcp import (
        prepare_quant_lightning_indexer_dcp,
    )

    device = a5_device
    generator = torch.Generator().manual_seed(123)
    ends = [0]
    for count in q_lengths:
        ends.append(ends[-1] + count)
    rows = ends[-1]
    pages = (max(lengths) + 127) // 128
    table = torch.stack([torch.randperm(pages, generator=generator) for _ in lengths])
    q = torch.randint(-2, 3, (rows, 32, 128), generator=generator).float()
    k = torch.randint(-2, 3, (pages, 128, 1, 128), generator=generator).float()
    weights = torch.randint(-2, 3, (rows, 32), generator=generator).float()
    if all_tied:
        weights.zero_()
    sq = torch.full_like(weights, 0.5)
    sk = torch.randint(1, 5, (pages, 128, 1), generator=generator).float() / 4
    args = (
        q.to(torch.float8_e4m3fn),
        k.to(torch.float8_e4m3fn),
        weights,
        sq,
        sk,
        torch.tensor(ends, dtype=torch.int32),
        torch.tensor(lengths, dtype=torch.int32),
        table.int(),
        torch.tensor(global_ends, dtype=torch.int32),
    )
    device_args = [tensor.to(device) for tensor in args]
    prepared = prepare_quant_lightning_indexer_dcp(
        *device_args,
        cp_world=world,
        cp_rank=rank,
        cp_kv_cache_interleave_size=interleave,
        fixpipe_bf16=fixpipe_bf16,
    )
    for causal_ends in (global_ends, [max(0, upper - 7) for upper in global_ends]):
        device_args[-1].copy_(torch.tensor(causal_ends, dtype=torch.int32))
        indices, scores = prepared()
        indices, scores = indices.cpu()[:, 0], scores.cpu()[:, 0]
        for batch, length in enumerate(lengths):
            if not q_lengths[batch]:
                continue
            local = torch.arange(length)
            global_key = (
                (local // interleave) * world + rank
            ) * interleave + local % interleave
            keys = k[table[batch]].reshape(-1, 128)[:length]
            scales = sk[table[batch]].flatten()[:length]
            start, end = ends[batch : batch + 2]
            dot = (q[start:end] @ keys.T).relu()
            if fixpipe_bf16:
                dot = dot.bfloat16().float()
            expected = (
                (dot * (weights * sq)[start:end, :, None]).sum(dim=1) * scales
            ).bfloat16()
            for row in range(start, end):
                visible = int((global_key < causal_ends[batch] - (end - 1 - row)).sum())
                count = min(visible, 2048)
                selected = indices[row, :count].long()
                assert selected.unique().numel() == count
                assert ((selected >= 0) & (selected < visible)).all()
                assert (indices[row, count:] == -1).all()
                assert scores[row, count:].isneginf().all()
                torch.testing.assert_close(
                    scores[row, :count], expected[row - start, selected], atol=0, rtol=0
                )
                best = expected[row - start, :visible].topk(count).values
                torch.testing.assert_close(
                    scores[row, :count].sort(descending=True).values,
                    best,
                    atol=0,
                    rtol=0,
                )


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("reuse_k_8q", [False, True])
def test_dcp_mxfp8_local_prefix(reuse_k_8q, a5_device):
    from flashinfer.attention.quant_lightning_indexer_dcp import prepare_quant_lightning_indexer_dcp_mxfp8

    device = a5_device
    rows, pages = 12, 129
    q = torch.ones((rows, 1, 32, 128)).to(torch.float8_e4m3fn)
    qe = (torch.arange(rows)[:, None] + torch.arange(4)) % 4
    qs = (127 + qe).byte()[:, None, None].expand(rows, 1, 32, 4)
    qs = qs.contiguous().view(torch.int16)
    token = torch.arange(pages * 128)
    block = token % 4
    ke = (token // 4) % 4
    raw = torch.zeros((pages * 128, 4, 32))
    raw[token, block] = 1
    scales = torch.full((pages * 128, 4), 127, dtype=torch.uint8)
    scales[token, block] = (127 + ke).byte()
    cache = torch.cat((
        raw.to(torch.float8_e4m3fn).view(torch.uint8).reshape(pages, -1),
        scales.reshape(pages, -1),
    ), dim=1).reshape(pages, 128, 1, 132)
    weights = torch.zeros((rows, 32), dtype=torch.bfloat16)
    weights[:, 0] = torch.where(torch.arange(rows) % 2 == 0, 1, -1)
    ends = [0, 9, 9, 11, 12]
    lengths = [16401, 0, 129, 0]
    upper = [49206, 0, 390, 0]
    table = torch.randperm(pages, generator=torch.Generator().manual_seed(23))
    table = table.expand(4, pages).int().contiguous()
    cu_q, local, global_ends = [
        torch.tensor(x, dtype=torch.int32, device=device) for x in (ends, lengths, upper)
    ]
    plan = prepare_quant_lightning_indexer_dcp_mxfp8(
        (q.to(device), qs.to(device)), cache.to(device), weights.to(device),
        cu_q, local, table.to(device), global_ends, cp_world=3, cp_rank=1,
        cp_kv_cache_interleave_size=5, reuse_k_8q=reuse_k_8q,
    )
    for cutoff in (upper, [x // 2 for x in upper]):
        global_ends.copy_(torch.tensor(cutoff, dtype=torch.int32))
        indices, scores = (x.cpu()[:, 0] for x in plan())
        for batch, length in enumerate(lengths):
            logical = torch.arange(length)
            global_index = ((logical // 5) * 3 + 1) * 5 + logical % 5
            physical = table[batch, logical // 128] * 128 + logical % 128
            for row in range(ends[batch], ends[batch + 1]):
                visible = int((global_index < cutoff[batch] - (ends[batch + 1] - 1 - row)).sum())
                count = min(visible, 2048)
                expected = (32 * torch.exp2(qe[row, block[physical]] + ke[physical])
                            * weights[row, 0]).bfloat16()
                picked = indices[row, :count].long()
                assert picked.unique().numel() == count
                assert ((0 <= picked) & (picked < visible)).all()
                assert (indices[row, count:] == -1).all()
                assert scores[row, count:].isneginf().all()
                assert torch.equal(scores[row, :count], expected[picked])
                assert torch.equal(scores[row, :count].sort(descending=True).values,
                                   expected[:visible].topk(count).values)
