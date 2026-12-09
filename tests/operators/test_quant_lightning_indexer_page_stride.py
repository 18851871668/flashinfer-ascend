"""PA128 page stride regressions on Ascend 950."""

import pytest
import torch

from .test_quant_lightning_indexer_ltp import DIM, PAGE, Workload, build_inputs


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
@pytest.mark.parametrize("operator", ["ltp", "dcp"])
def test_independent_key_and_scale_page_strides(a5_device, operator):
    from flashinfer.attention.quant_lightning_indexer_dcp import quant_lightning_indexer_dcp
    from flashinfer.attention.quant_lightning_indexer_ltp import quant_lightning_indexer_ltp

    cpu = build_inputs(Workload((4, 3), (2305, 2063), seed=42))
    inputs = cpu.to(a5_device)
    pages = cpu.k.shape[0]
    key_bytes = PAGE * DIM
    page_bytes = key_bytes + PAGE * cpu.sk.element_size()
    # Include a leading page so both views exercise a nonzero storage offset.
    raw = torch.zeros((pages + 1, page_bytes), dtype=torch.uint8)
    raw[1:, :key_bytes].copy_(cpu.k.view(torch.uint8).view(pages, key_bytes))
    raw[1:, key_bytes:].view(torch.float32).copy_(cpu.sk.view(pages, PAGE))
    raw = raw.to(a5_device)
    key = raw[1:, :key_bytes].view(torch.float8_e4m3fn).view_as(inputs.k)
    scale = raw[1:, key_bytes:].view(torch.float32).view_as(inputs.sk)
    assert not key.is_contiguous() and not scale.is_contiguous()
    assert key.stride(0) == page_bytes and scale.stride(0) == page_bytes // 4

    if operator == "dcp":
        cu = torch.cat((torch.zeros(1, dtype=torch.int32), cpu.qend)).to(a5_device)
        weights = cpu.w.float().to(a5_device)
        global_ends = (cpu.klen * 4).to(a5_device)

        def run(k, sk):
            return quant_lightning_indexer_dcp(
                inputs.q, k, weights, inputs.sq, sk, cu, inputs.klen,
                inputs.block_table, global_ends, cp_world=4, cp_rank=0,
                cp_kv_cache_interleave_size=PAGE,
            )
    else:
        def run(k, sk):
            return (quant_lightning_indexer_ltp(*inputs._replace(k=k, sk=sk)),)

    expected = tuple(output.cpu() for output in run(inputs.k, inputs.sk))
    for k, sk in ((key, inputs.sk), (inputs.k, scale), (key, scale)):
        for output, reference in zip(run(k, sk), expected, strict=True):
            torch.testing.assert_close(output.cpu(), reference, atol=0, rtol=0)
