"""Sparse LightningIndexer gradient and KL loss."""

from flashinfer.operators import Invocation, OperatorDefinition, OutputSpec
from flashinfer.runtime import InferenceSpec

OP = "attention.lightning_indexer_grad_kl_loss"
INPUTS = (
    "query", "key", "query_index", "key_index", "weight", "sparse_indices",
    "softmax_max", "softmax_sum", "query_rope", "key_rope", "mask",
)
ATTRS = (
    "actual_seq_lengths_query", "actual_seq_lengths_key", "scale_value",
    "layout", "sparse_mode", "pre_tokens", "next_tokens", "block_size",
    "deterministic", "valid_token_num",
)
OUTPUTS = ("d_query_index", "d_key_index", "d_weight", "loss")


def infer(arguments, layouts):
    tensors = tuple(arguments[name] for name in INPUTS)
    q, k, qi, ki, w, indices, maximum, total, qr, kr, mask = tensors
    attrs = {name: arguments[name] for name in ATTRS}
    layout = attrs["layout"]
    if layout not in ("TND", "BSND"):
        raise ValueError("layout must be TND or BSND")
    rank = 3 if layout == "TND" else 4
    if any(t.ndim != rank for t in (q, k, qi, ki, indices)):
        raise ValueError("input ranks must agree with layout")
    if (
        q.shape[:-2] != qi.shape[:-2] or k.shape[:-2] != ki.shape[:-2]
        or k.shape[-2] != 1 or ki.shape[-2] != 1
        or q.shape[-1] != k.shape[-1] or qi.shape[-1] != ki.shape[-1]
        or w.shape != qi.shape[:-1] or indices.shape[:-1] != (*q.shape[:-2], 1)
    ):
        raise ValueError("inconsistent query, key, weight or sparse index shapes")
    topk = indices.shape[-1]
    if layout == "TND":
        if not 1024 <= topk < 5120 or topk % 128:
            raise ValueError("TND topK must be a multiple of 128 in [1024, 4992]")
    elif topk not in (1024, 2048, 3072, 4096):
        raise ValueError("BSND topK must be 1024, 2048, 3072 or 4096")
    stats = (1, q.shape[0], q.shape[-2]) if rank == 3 else (
        q.shape[0], 1, q.shape[1], q.shape[-2]
    )
    if tuple(maximum.shape) != stats or tuple(total.shape) != stats:
        raise ValueError("softmax statistics do not match query layout")
    if (qr is None) != (kr is None):
        raise ValueError("query_rope and key_rope must be supplied together")
    if qr is not None and (
        qr.shape[:-1] != q.shape[:-1] or kr.shape[:-1] != k.shape[:-1]
        or qr.shape[-1] != kr.shape[-1]
    ):
        raise ValueError("RoPE shapes must match query and key")
    if mask is not None and tuple(mask.shape) != tuple(q.shape[:-2]):
        raise ValueError("mask must have one element per query token")
    dtype = str(q.dtype).removeprefix("torch.")
    if dtype not in ("float16", "bfloat16") or any(
        t is not None and t.dtype != q.dtype for t in (k, qi, ki, qr, kr)
    ):
        raise ValueError("query, key, index and RoPE dtypes must agree")
    for tensor, expected in ((w, "float32"), (maximum, "float32"),
                             (total, "float32"), (indices, "int32"), (mask, "int8")):
        if tensor is not None and str(tensor.dtype).removeprefix("torch.") != expected:
            raise ValueError("expected " + expected)
    return Invocation(
        tensors,
        (OutputSpec(tuple(qi.shape), dtype, q.device),
         OutputSpec(tuple(ki.shape), dtype, q.device),
         OutputSpec(tuple(w.shape), "float32", q.device),
         OutputSpec((1,), "float32", q.device)),
        attrs, InferenceSpec(),
    )


def validate_values(arguments):
    q, k = arguments["query"], arguments["key"]
    if arguments["sparse_mode"] != 3 or arguments["block_size"] < 1:
        raise ValueError("expected sparse_mode=3 and positive block_size")
    if arguments["layout"] == "BSND":
        if q.shape[0] != k.shape[0] or q.shape[1] > k.shape[1]:
            raise ValueError("invalid BSND query and key lengths")
        return
    qlen, klen = (arguments[name] for name in ATTRS[:2])
    if not qlen or not klen or len(qlen) != len(klen):
        raise ValueError("TND requires paired cumulative sequence boundaries")
    if qlen[0] != 0 or klen[0] != 0 or qlen[-1] != q.shape[0] or klen[-1] != k.shape[0]:
        raise ValueError("TND boundaries must start at zero and end at T")
    for q0, q1, k0, k1 in zip(qlen, qlen[1:], klen, klen[1:]):
        if not 0 < q1 - q0 <= k1 - k0:
            raise ValueError("each sequence requires 0 < query length <= key length")


OPERATOR = OperatorDefinition(
    name="lightning_indexer_grad_kl_loss", domain="attention", op=OP,
    schema=(
        "(Tensor query, Tensor key, Tensor query_index, Tensor key_index, Tensor weight, "
        "Tensor sparse_indices, Tensor softmax_max, Tensor softmax_sum, "
        "Tensor? query_rope=None, Tensor? key_rope=None, Tensor? mask=None, *, "
        "int[]? actual_seq_lengths_query=None, int[]? actual_seq_lengths_key=None, "
        "float scale_value=1., str layout='TND', int sparse_mode=3, "
        "int pre_tokens=2147483647, int next_tokens=2147483647, int block_size=1, "
        "bool deterministic=False, int valid_token_num=-1) -> (Tensor, Tensor, Tensor, Tensor)"
    ),
    output_names=OUTPUTS,
    infer=infer,
    validate_values=validate_values,
)
