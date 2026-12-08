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
