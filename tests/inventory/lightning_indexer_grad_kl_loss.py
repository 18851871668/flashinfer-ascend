"""Reviewed arch22 LightningIndexerGradKLLoss targets."""

from flashinfer.runtime import CapabilitySpec
from tests.inventory import ReviewedKernel

KERNELS = tuple(
    ReviewedKernel(
        "ascendc/attention/lightning_indexer_grad_kl_loss/native/" + soc,
        CapabilitySpec(
            op="attention.lightning_indexer_grad_kl_loss",
            soc_models=(soc,),
            dtypes=("float16", "bfloat16", "float32", "int32", "int8", "none"),
            physical_layouts=("ND",),
        ),
        backend="ascendc",
        native_recipe=("lightning_indexer_grad_kl_loss", "native"),
    )
    for soc in ("Ascend910B", "Ascend910C")
)
