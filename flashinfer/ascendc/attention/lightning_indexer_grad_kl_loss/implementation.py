"""Native ACLNN declaration for the experimental gradient kernel."""

from flashinfer.ascendc.definition import AscendCImplementation, BuildConfig, NativeBinding
from flashinfer.jit.aclnn_contract import AttributeParameter
from flashinfer.jit.recipe import ShapeConstraint, TensorParameter
from flashinfer.operators.author_api import Support
from flashinfer.operators.attention.lightning_indexer_grad_kl_loss.operator import OPERATOR
from flashinfer.runtime.targets import ARCH22_SOCS
from .runner import make_runner


def tensor(name, dtype, bsnd, tnd, *, output=False, optional=False):
    return TensorParameter(
        name=name, role="output" if output else "input", dtype=dtype,
        shape=bsnd, shape_alternatives=(tnd,), optional=optional,
    )


Q = (("B", "SQ", "H", "D"), ("SQ", "H", "D"))
K = (("B", "SK", 1, "D"), ("SK", 1, "D"))
QI = (("B", "SQ", "HI", "DI"), ("SQ", "HI", "DI"))
KI = (("B", "SK", 1, "DI"), ("SK", 1, "DI"))
W = (("B", "SQ", "HI"), ("SQ", "HI"))
STATS = (("B", 1, "SQ", "H"), (1, "SQ", "H"))
HOST = "op_host/lightning_indexer_grad_kl_loss"

IMPLEMENTATIONS = AscendCImplementation.for_targets(
    operator=OPERATOR,
    default_target="Ascend910B",
    support=Support(
        soc_models=ARCH22_SOCS,
        dtype=("float16", "bfloat16", "float32", "int32", "int8", "none"),
        physical_layouts=("ND",),
    ),
    build=BuildConfig(
        device="op_kernel/lightning_indexer_grad_kl_loss.cpp",
        host=(HOST + "_def.cpp", HOST + "_proto.cpp", HOST + "_tiling.cpp",
              HOST + "_tiling_general.cpp"),
        op_type="LightningIndexerGradKLLoss",
        tiling="TilingSparseLightningIndexerGradKLLoss",
        device_entry="lightning_indexer_grad_kl_loss",
    ),
    binding=NativeBinding(
        tensors=(
            tensor("query", "float16", *Q),
            tensor("key", "float16", *K),
            tensor("query_index", "float16", *QI),
            tensor("key_index", "float16", *KI),
            tensor("weight", "float32", *W),
            tensor("sparse_indices", "int32", ("B", "SQ", 1, "SP"), ("SQ", 1, "SP")),
            tensor("softmax_max", "float32", *STATS),
            tensor("softmax_sum", "float32", *STATS),
            tensor("query_rope", "float16", ("B", "SQ", "H", "R"), ("SQ", "H", "R"), optional=True),
            tensor("key_rope", "float16", ("B", "SK", 1, "R"), ("SK", 1, "R"), optional=True),
            tensor("mask", "int8", ("B", "SQ"), ("SQ",), optional=True),
            tensor("d_query_index", "float16", *QI, output=True),
            tensor("d_key_index", "float16", *KI, output=True),
            tensor("d_weight", "float32", *W, output=True),
            TensorParameter(name="loss", role="output", dtype="float32", shape=(1,)),
        ),
        dimensions=tuple(ShapeConstraint(name, 1, limit) for name, limit in (
            ("B", 4096), ("SQ", 1048576), ("SK", 1048576), ("H", 128), ("HI", 128),
            ("D", 1024), ("DI", 1024), ("R", 128), ("SP", 8192),
        )),
        dtype_signatures=tuple(
            (dtype,) * 4 + ("float32", "int32", "float32", "float32", dtype, dtype,
                            "int8", dtype, dtype, "float32", "float32")
            for dtype in ("float16", "bfloat16")
        ),
        attributes=(
            AttributeParameter("actual_seq_lengths_query", "int_array", None,
                               optional=True, value_dependent_input=True),
            AttributeParameter("actual_seq_lengths_key", "int_array", None,
                               optional=True, value_dependent_input=True),
            AttributeParameter("scale_value", "float64", 1.0, -3.4e38, 3.4e38),
            AttributeParameter("layout", "string", "TND"),
            AttributeParameter("sparse_mode", "int64", 3, 3, 3),
            AttributeParameter("pre_tokens", "int64", 2147483647, 0, 2147483647),
            AttributeParameter("next_tokens", "int64", 2147483647, 0, 2147483647),
            AttributeParameter("block_size", "int64", 1, 1, 2147483647),
            AttributeParameter("deterministic", "bool", False),
            AttributeParameter("valid_token_num", "int64", -1, -2147483648, 2147483647),
        ),
    ),
    runner_factory=make_runner,
    workspace_bound=8 * 1024**3,
)
