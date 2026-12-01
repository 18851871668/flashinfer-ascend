"""Map the public dense QW tensors onto the internal 15-Tensor mixed ABI."""

from dataclasses import dataclass

from flashinfer.jit.tensor_adapter import package_tensor_runner

N_HEADS = 32
HEAD_DIM = 128
ROPE_DIM = 64
DIM_X = 5120
DIM_QR = 1280
DIM_Q = N_HEADS * HEAD_DIM


def _scratch(torch, shape, dtype, device):
    return torch.empty(shape, dtype=dtype, device=device)


def dense_admission(recipe, signature):
    names = recipe.tensor_parameter_names
    attrs = dict(signature.specializations)
    try:
        softmax_scale = float(attrs["attribute.softmax_scale"])
    except (KeyError, TypeError, ValueError):
        return ("dense QW requires a finite softmax_scale",)
    import math
    if not math.isfinite(softmax_scale):
        return ("dense QW requires a finite softmax_scale",)
    if len(signature.shapes) != 9 or len(signature.dtypes) != 9:
        return ("public QW signature must contain six inputs and three outputs",)
    if len(names) != 15:
        return ("dense QW native ABI requires 15 Tensors",)
    tokens = signature.shapes[0][0]
    shapes = {
        "qr": signature.shapes[1],
        "activation_q": (tokens, DIM_QR),
        "weight_q": (DIM_Q, DIM_QR),
        "w_qb": (DIM_Q, DIM_QR),
        "weight_scale": (DIM_Q,),
        "activation_scale": (tokens,),
        "qb": (tokens, DIM_Q),
        "x": signature.shapes[0],
        "w_w": signature.shapes[3],
        "wb": (tokens, N_HEADS),
        "rope_sin": signature.shapes[4],
        "rope_cos": signature.shapes[5],
        "q": signature.shapes[6],
        "q_scale": signature.shapes[7],
        "w": signature.shapes[8],
    }
    dtypes = {
        "qr": "bfloat16", "activation_q": "int8", "weight_q": "int8",
        "w_qb": "bfloat16", "weight_scale": "float32", "activation_scale": "float32",
        "qb": "bfloat16", "x": "bfloat16", "w_w": "bfloat16", "wb": "bfloat16",
        "rope_sin": "float32", "rope_cos": "float32", "q": "int8",
        "q_scale": "float16", "w": "float16",
    }
    if signature.physical_layouts[2] != "ND":
        return ("dense QW requires a physical ND w_qb",)
    try:
        recipe.validate_tensor_metadata(shapes=shapes, dtypes=dtypes)
        recipe.validate_attributes({"w_scale": softmax_scale * (32 ** -0.5)})
    except (ValueError, TypeError) as error:
        return (str(error),)
    return ()


@dataclass(frozen=True)
class IndexerPrologueQwDenseRunner:
    native: object

    def __call__(self, x, qr, w_qb, w_w, rope_sin, rope_cos, q, q_scale, w, *,
                 softmax_scale):
        import torch

        tokens = x.shape[0]
        device = x.device
        activation_q = _scratch(torch, (tokens, DIM_QR), torch.int8, device)
        weight_q = _scratch(torch, (DIM_Q, DIM_QR), torch.int8, device)
        weight_scale = _scratch(torch, (DIM_Q,), torch.float32, device)
        activation_scale = _scratch(torch, (tokens,), torch.float32, device)
        qb = _scratch(torch, (tokens, DIM_Q), torch.bfloat16, device)
        wb = _scratch(torch, (tokens, N_HEADS), torch.bfloat16, device)
        return self.native(
            qr, activation_q, weight_q, w_qb, weight_scale, activation_scale, qb,
            x, w_w, wb, rope_sin, rope_cos, q, q_scale, w,
            w_scale=softmax_scale * (32 ** -0.5),
        )


def make_dense_runner(module, spec, recipe):
    return IndexerPrologueQwDenseRunner(package_tensor_runner(module, recipe, spec=spec))
