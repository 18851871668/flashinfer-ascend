# IndexerPrologueQW

DS4.1 Indexer Query/W prologue 融合算子。一次 launch 完成 activation/weight
动态量化、W8A8 Q 投影、query RoPE 与 per-head INT8 量化，以及 FP16 W 投影。

## 产品支持情况

| 产品 | 是否支持 |
| --- | :---: |
| Atlas A3 系列产品 | √ |
| Atlas A2 系列产品 | √ |
| Ascend950 系列 | × |

## 接口

```python
import flashinfer

q, q_scale, w = flashinfer.indexer_prologue_qw(
    x, qr, w_qb, w_w, rope_sin, rope_cos,
    softmax_scale=128 ** -0.5,
)
```

## 形状与约束

- 固定维度：`DIM_X = 5120`、`DIM_QR = 1280`、`N_HEADS = 32`、`HEAD_DIM = 128`、`ROPE_DIM = 64`。

## 功能说明

```text
q_act, q_act_scale = per_token_dynamic_quant(qr)
w_act, w_scale = per_channel_dynamic_quant(w_qb)
acc = q_act @ w_act                               # INT32 accumulate
q_bf16 = dequant(acc, q_act_scale, w_scale).to(bf16).view(T, 32, 128)
q_bf16[..., -64:] = interleave_rope(q_bf16[..., -64:], rope_sin, rope_cos)
q, q_scale = per_head_int8_quant(q_bf16)
w = ((x @ w_w^T).float() * softmax_scale / sqrt(32)).to(fp16)
return q, q_scale, w
```

## 参数说明

### 输入

| 参数 | 形状 | 数据类型 | 格式 | 说明 |
| --- | --- | --- | :---: | --- |
| `x` | `[T, 5120]` | BF16 | ND | W 投影输入 |
| `qr` | `[T, 1280]` | BF16 | ND | Q-LoRA 输入 |
| `w_qb` | `[4096, 1280]` | BF16 | ND | Q 投影权重 |
| `w_w` | `[32, 5120]` | BF16 | ND | W 投影权重 |
| `rope_sin` | `[T, 64]` | FP32 | ND | interleave RoPE sin |
| `rope_cos` | `[T, 64]` | FP32 | ND | interleave RoPE cos |

### 输出

| 参数 | 形状 | 数据类型 | 格式 | 说明 |
| --- | --- | --- | :---: | --- |
| `q` | `[T, 32, 128]` | INT8 | ND | 量化后的 query，尾部 64 维已做 RoPE |
| `q_scale` | `[T, 32]` | FP16 | ND | per-head query scale |
| `w` | `[T, 32]` | FP16 | ND | W 投影输出（已乘 `softmax_scale / sqrt(32)`） |

### 属性

| 属性 | 类型 | 默认值 | 约束 |
| --- | --- | --- | --- |
| `softmax_scale` | float | `128 ** -0.5` | 有限 float |
