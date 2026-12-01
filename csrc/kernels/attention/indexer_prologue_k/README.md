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
    latent, w_k, norm_weight_k, rope_sin, rope_cos, cache_index,
    kv_cache, kv_scale_cache,
    norm_eps=1e-6,
)
```

算子原地更新 `kv_cache` 与 `kv_scale_cache`，返回 `None`。

## 形状与约束

- `kv_cache` 与 `kv_scale_cache` 使用相同的逻辑分页几何 `[NB, NS]`：同一个 `(block, slot)` 同时定位两份 cache；不要求共享 storage/alias，二者 stride 可独立。`kv_cache` 最后一维 128，`kv_scale_cache` 最后一维 1。
- 两个 cache 的第 0/1 维 stride 可以独立非连续；最后一维必须连续。block/slot 布局必须保证不同 slot 的物理区间不重叠。
- `cache_index` 中 `(-1, -1)` 表示跳过该 token；其余地址必须落在 `[NB, NS]` 内。重复有效 slot 不在支持输入域内。
- descriptor 为 `CAPTURE_SAFE`；capture 时跳过 host slot 值校验，只做静态 shape/dtype/stride 校验，`[-1,-1]` 由 kernel 处理。非法 slot 仍属于调用方契约之外。

## 功能说明

```text
key = rmsnorm(latent @ w_k^T, norm_weight_k, norm_eps).to(bf16)
key[..., -64:] = interleave_rope(key[..., -64:], rope_sin, rope_cos)
q8, scale = per_row_dynamic_quant(key)          # INT8 + FP16 scale
scatter_cache_sk(kv_cache, cache_index, q8)
scatter_cache_sk(kv_scale_cache, cache_index, scale.unsqueeze(-1))
return None
```

## 参数说明

### 输入

| 参数 | 形状 | 数据类型 | 格式 | 说明 |
| --- | --- | --- | :---: | --- |
| `latent` | `[T, 512]` | BF16 | ND | token 输入 |
| `w_k` | `[128, 512]` | BF16 | ND | Key 投影权重 |
| `norm_weight_k` | `[128]` | BF16 / FP32 | ND | RMSNorm affine weight |
| `rope_sin` | `[T, 1, 1, 64]` | FP32 | ND | partial RoPE sin |
| `rope_cos` | `[T, 1, 1, 64]` | FP32 | ND | partial RoPE cos |
| `cache_index` | `[T, 2]` | INT32 | ND | 每行 `(block, slot)`；`(-1,-1)` 跳过 |
| `kv_cache` | `[NB, NS, 1, 128]` | INT8 | ND | 分页 K data cache，原地更新 |
| `kv_scale_cache` | `[NB, NS, 1, 1]` | FP16 | ND | 每行 scale cache，原地更新 |

### 输出

无返回值；`kv_cache`、`kv_scale_cache` 为被修改的输入，保持原 storage/alias。

### 属性

| 属性 | 类型 | 默认值 | 约束 |
| --- | --- | --- | --- |
| `norm_eps` | float | `1e-6` | 有限正数，binary32 收窄后仍为正 |
