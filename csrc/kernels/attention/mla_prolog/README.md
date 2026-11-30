# MlaProlog

DS4.1 MLA prolog 融合算子。一次 launch 完成 Q/KV 双投影、双 RMSNorm、Q 侧动态
INT8 量化、INT8 GEMM、partial RoPE，并把 KV 行原地 scatter 到分页 `kv_cache`。

## 产品支持情况

| 产品 | 是否支持 |
| --- | :---: |
| Atlas A3 系列产品 | √ |
| Atlas A2 系列产品 | √ |
| Ascend950 系列 | × |

## 接口

```python
from flashinfer.attention.mla_prolog import mla_prolog

q, qr = mla_prolog(
    x, w_qa, w_qb, w_kv,
    norm_weight_qa, norm_weight_kv,
    rope_sin, rope_cos, cache_index, kv_cache,
    q_out=None, qr_out=None,
    *,
    rms_norm_eps=1e-6,
    q_head_num=64,
    w_qb_scale=None,
    backend=None,
    kernel_id=None,
)
```

## 形状与约束

- `x` 必须是 2 维 `[T, 5120]`、BF16、ND、contiguous；`T ∈ [1, 4096]`。
- `rope_sin` / `rope_cos` 的第一维必须等于 `T`，且每行相邻偶奇值相等
  （interleaved RoPE）。
- `cache_index` 第一维必须等于 `T`，单次调用内 `(page, row)` 必须唯一；
  未寻址的 cache 行保持原值。
- `kv_cache` 的最后两维固定为 `[128, 512]`，页数固定为 `22594`。
- 固定维度：

  - `HIDDEN = 5120`
  - `Q_LORA = 1280`
  - `KV_LORA = 512`
  - `HEAD_DIM = 512`
  - `NOPE_DIM = 448`
  - `ROPE_DIM = 64`


## 功能说明

伪代码（`bf16()` 表示该步按 BF16 物化）：

```text
mla_prolog(x, w_qa, w_qb, w_kv, norm_weight_qa, norm_weight_kv,
           rope_sin, rope_cos, cache_index, kv_cache, w_qb_scale,
           eps, q_head_num):
    T = x.shape[0]
    qr = bf16(RMSNorm(x @ w_qa^T, norm_weight_qa, eps))
    s  = max(|qr|, dim=-1) / 127
    q8 = int8(round(qr / s))                 # s=0 -> q8=0
    q  = (q8 @ w_qb) * s * w_qb_scale
    q  = bf16(partial_rope(reshape(q, [T, q_head_num, 512]),
                           rope_cos, rope_sin))
    kv = bf16(RMSNorm(x @ w_kv^T, norm_weight_kv, eps))
    kv = partial_rope(kv, rope_cos, rope_sin)
    for t in 0..T-1:
        kv_cache[cache_index[t].page, cache_index[t].row] = kv[t]
    return q, qr

RMSNorm(h, w, eps) = h / sqrt(mean(h^2, -1) + eps) * w

partial_rope(x, cos, sin):  # last 64 of 512, pair (2i, 2i+1)
    e, o = x[..., 448+2i], x[..., 449+2i]
    x[..., 448+2i] = e*cos[...,2i] - o*sin[...,2i]
    x[..., 449+2i] = e*sin[...,2i] + o*cos[...,2i]
```

## 参数说明

### 输入

| 参数 | 形状 | 数据类型 | 格式 | 说明 |
| --- | --- | --- | :---: | --- |
| `x` | `[T, 5120]` | BF16 | ND | token block，`1 ≤ T ≤ 4096` |
| `w_qa` | `[1280, 5120]` | BF16 | ND | Q-LoRA A 权重 |
| `w_qb` | `[q_head_num*16, 80, 16, 32]` | INT8 | **NZ** | Q-LoRA B 权重，逻辑形状 `[1280, q_head_num*512]` |
| `w_kv` | `[512, 5120]` | BF16 | ND | KV 投影权重 |
| `norm_weight_qa` | `[1280]` | BF16 | ND | Q 分支 RMSNorm affine weight |
| `norm_weight_kv` | `[512]` | BF16 | ND | KV 分支 RMSNorm affine weight |
| `rope_sin` | `[T, 1, 1, 64]` | FP32 | ND | partial RoPE sin |
| `rope_cos` | `[T, 1, 1, 64]` | FP32 | ND | partial RoPE cos |
| `cache_index` | `[T, 2]` | INT32 | ND | 每行 `(page, row)`，page ∈ [0,22594)，row ∈ [0,128) |
| `kv_cache` | `[22594, 128, 512]` | BF16 | ND | 分页 KV cache，按 `cache_index` 原地写 |
| `w_qb_scale` | `[q_head_num*512]` | BF16 | ND | INT8 权重的 per-output-channel 反量化 scale |


### 输出

| 参数 | 形状 | 数据类型 | 格式 | 说明 |
| --- | --- | --- | :---: | --- |
| `q_out` | `[T, q_head_num, 512]` | BF16 | ND | Q 输出，最后 64 维已做 RoPE |
| `qr_out` | `[T, 1280]` | BF16 | ND | `q_norm(wq_a(x))`，不随 `q_head_num` 切分 |

### 属性

| 属性 | 类型 | 默认值 | 约束 |
| --- | --- | --- | --- |
| `rms_norm_eps` | float64（ACLNN） | `1e-6` | 有限且 > 0；DS4.1 可传 `1e-20` |
| `q_head_num` | int64 | `64` | `1 ≤ q_head_num ≤ 64`，必须是整数 |
