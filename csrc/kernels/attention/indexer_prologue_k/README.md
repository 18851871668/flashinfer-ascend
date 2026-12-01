# IndexerPrologueK

DS4.1 Indexer Key prologue 融合算子。一次 launch 完成 BF16 投影、RMSNorm、
partial RoPE、per-row INT8 动态量化，并把量化结果与 FP16 scale 原地
scatter 到调用方持有的分页 K cache。

## 产品支持情况

| 产品 | 是否支持 |
| --- | :---: |
| Atlas A3 系列产品 | √ |
| Atlas A2 系列产品 | √ |
| Ascend950 系列 | × |

## 接口

```python
from flashinfer.attention.indexer_prologue import indexer_prologue_k

indexer_prologue_k(
    latent, wk, norm_weight, rope_cos, rope_sin, indices,
    k_cache, k_scale_cache,
    norm_eps=1e-6,
    kernel_id=None, backend=None,
)
```

算子原地更新 `k_cache` 与 `k_scale_cache`，返回 `None`。

## 形状与约束

- `T = latent.shape[0]`；`T = 0` 只做静态校验并直接返回，不读取 slot、不加载 AOT 包。
- `k_cache` 与 `k_scale_cache` 必须使用相同的逻辑分页几何 `[NB, NS]`：同一个 `(block, slot)` 同时定位两份 cache；不要求共享 storage/alias，二者 stride 可独立。`k_cache` 最后一维 128，`k_scale_cache` 最后一维 1。
- 两个 cache 的第 0/1 维 stride 可以独立非连续；最后一维必须连续。block/slot 布局必须保证不同 slot 的物理区间不重叠。
- `indices` 中 `(-1, -1)` 表示跳过该 token；其余地址必须落在 `[NB, NS]` 内。重复有效 slot 不在支持输入域内。
- descriptor 为 `CAPTURE_SAFE`；capture 时跳过 host slot 值校验，只做静态 shape/dtype/stride 校验，`[-1,-1]` 由 kernel 处理。非法 slot 仍属于调用方契约之外；不支持在 capture 中做 host 值校验。

## 功能说明

```text
key = rmsnorm(latent @ wk^T, norm_weight, norm_eps).to(bf16)
key[..., -64:] = interleave_rope(key[..., -64:], rope_cos, rope_sin)
q8, scale = per_row_dynamic_quant(key)          # INT8 + FP16 scale
scatter_cache_sk(k_cache, indices, q8)
scatter_cache_sk(k_scale_cache, indices, scale.unsqueeze(-1))
return None
```

## 参数说明

### 输入

| 参数 | 形状 | 数据类型 | 格式 | 说明 |
| --- | --- | --- | :---: | --- |
| `latent` | `[T, 512]` | BF16 | ND | token 输入 |
| `wk` | `[128, 512]` | BF16 | ND | Key 投影权重 |
| `norm_weight` | `[128]` | BF16 / FP32 | ND | RMSNorm affine weight |
| `rope_cos` | `[T, 1, 1, 64]` | FP32 | ND | partial RoPE cos |
| `rope_sin` | `[T, 1, 1, 64]` | FP32 | ND | partial RoPE sin |
| `indices` | `[T, 2]` | INT32 | ND | 每行 `(block, slot)`；`(-1,-1)` 跳过 |
| `k_cache` | `[NB, NS, 1, 128]` | INT8 | ND | 分页 K data cache，原地更新 |
| `k_scale_cache` | `[NB, NS, 1, 1]` | FP16 | ND | 每行 scale cache，原地更新 |

### 输出

无返回值；`k_cache`、`k_scale_cache` 为被修改的输入，保持原 storage/alias。

### 属性

| 属性 | 类型 | 默认值 | 约束 |
| --- | --- | --- | --- |
| `norm_eps` | float | `1e-6` | 有限正数，binary32 收窄后仍为正 |
| `kernel_id` / `backend` | 通用 harness 提示 | `None` | 仅 ABI 兼容，内部忽略 |

## 实现要点

- 单个 `MIX_AIC` launch；AOT op_package 按目标 Soc 与权重 dtype 选择。
- 量化与 cache 写入在同一个 kernel 内完成；未写入的 slot、storage gap 与 padding 行保持不变。
- 输出与输入 cache 为 exact alias；不构造新 cache、不做 `.contiguous()` 或拷贝。
