"""Compare the native gradient and loss against an independent CPU reference."""

import pytest

import flashinfer
from flashinfer.operators.attention.lightning_indexer_grad_kl_loss import cases

@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend910B", "Ascend910C")
@pytest.mark.usefixtures("aot_runtime")
@pytest.mark.parametrize("configuration", cases.CASE_PARAMETERS)
def test_accuracy(npu_runtime, configuration):
    torch, torch_npu = npu_runtime
    args, options, expected = cases.sample(torch, torch_npu, **configuration)
    actual = flashinfer.lightning_indexer_grad_kl_loss(*args, **options)
    assert len(actual) == len(expected) == len(cases.TOLERANCES)
    for output, reference, (atol, rtol) in zip(actual, expected, cases.TOLERANCES):
        torch.testing.assert_close(output.cpu(), reference, atol=atol, rtol=rtol)
    if configuration["masked"]:
        for output in (actual[0], actual[2]):
            assert torch.count_nonzero(output[[1, 3]]).item() == 0


@pytest.mark.parametrize("overrides, message", [
    ({"block_size": 0}, "positive block_size"),
    ({"actual_seq_lengths_query": [1, 4]}, "start at zero"),
    ({"actual_seq_lengths_key": [0, 127]}, "end at T"),
])
def test_reject_invalid_attributes(overrides, message):
    from types import SimpleNamespace
    from flashinfer.operators.attention.lightning_indexer_grad_kl_loss.operator import validate_values

    arguments = dict(
        query=SimpleNamespace(shape=(4, 64, 512)),
        key=SimpleNamespace(shape=(128, 1, 512)),
        layout="TND", sparse_mode=3, block_size=1,
        actual_seq_lengths_query=[0, 4], actual_seq_lengths_key=[0, 128],
    )
    arguments.update(overrides)
    with pytest.raises(ValueError, match=message):
        validate_values(arguments)
