# IndexerPrologueQW

DS4.1 Indexer Query/W prologue 融合算子。一次 launch 完成 activation 动态量化、
W8A8 Q 投影、query RoPE 与 per-head INT8 量化，以及 FP16 W 投影；同一公开入口
支持 dense BF16 权重和 caller-prequantized INT8 NZ 权重两种模式。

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
    x, qr, wqb, ww, rope_sin, rope_cos,
    softmax_scale=128 ** -0.5,
    *,
    wqb_scale=None,
    prequantized=False,
)
```

dense 模式：`prequantized=False`，`wqb` 为 BF16 `[4096,1280]`，`wqb_scale=None`。
prequantized 模式：`prequantized=True`，`wqb` 为 INT8 `[1280,4096]` 的物理 FRACTAL_NZ，
并提供 FP32 `[4096]` 的 `wqb_scale`。

可用 `prepare_indexer_prologue_qw_weight(wqb)` 从 BF16 权重一次性生成
INT8 NZ 权重与 FP32 per-channel scale；该 helper 不缓存结果。

## 形状与约束

- 固定维度：`DIM_X = 5120`、`DIM_QR = 1280`、`N_HEADS = 32`、`HEAD_DIM = 128`、`ROPE_DIM = 64`。
- `T = x.shape[0] >= 1`；`qr`、`rope_sin`、`rope_cos` 的第 0 维必须等于 `T`。
- dense 的 `wqb`、`ww`、activations 与 RoPE 表均为物理 ND；preq 的 `wqb` 必须是物理 FRACTAL_NZ，其余输入 ND。
- `softmax_scale` 必须是有限 float；默认 `128 ** -0.5`。

## 功能说明

```text
# activation 始终动态量化；dense 模式的 weight 在 launch 内量化，
# prequantized 模式直接消费调用方准备的 INT8 NZ 权重与 FP32 scale。
q_act, q_act_scale = per_token_dynamic_quant(qr)
w_act, w_scale = per_channel_dynamic_quant(wqb)   # dense only
acc = q_act @ w_act                               # INT32 accumulate
q_bf16 = dequant(acc, q_act_scale, w_scale).to(bf16).view(T, 32, 128)
q_bf16[..., -64:] = interleave_rope(q_bf16[..., -64:], rope_sin, rope_cos)
q, q_scale = per_head_int8_quant(q_bf16)
w = ((x @ ww^T).float() * softmax_scale / sqrt(32)).to(fp16)
return q, q_scale, w
```

## 参数说明

### 输入

| 参数 | 形状 | 数据类型 | 格式 | 说明 |
| --- | --- | --- | :---: | --- |
| `x` | `[T, 5120]` | BF16 | ND | W 投影输入 |
| `qr` | `[T, 1280]` | BF16 | ND | Q-LoRA 输入 |
| `wqb`（dense） | `[4096, 1280]` | BF16 | ND | Q 投影权重 |
| `wqb`（preq） | `[1280, 4096]` | INT8 | NZ | 调用方预量化的 Q 权重，逻辑形状 |
| `wqb_scale`（preq） | `[4096]` | FP32 | ND | per-output-channel scale |
| `ww` | `[32, 5120]` | BF16 | ND | W 投影权重 |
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
| `prequantized` | bool | `False` | True 时 `wqb_scale` 必填且 `wqb` 为 INT8 NZ |
| `wqb_scale` | Tensor? | `None` | 仅 prequantized=True 时允许 |

## 实现要点

- 单个 `MIX_AIC` launch；dense 的 weight DynamicQuant 仍在 launch 内，preq 跳过 weight 预处理。
- dense 与 preq 共享同一公开 schema 和输出 tuple；内部保留两份独立 AOT 实现。
- Q 的 RoPE 只作用于最后 64 维；`q_scale` 按 head 生成，`w` 使用 FP16 输出。
- E3c Post 输入预取为 kernel 内部优化，不改变公开 ABI、dense/preq 语义或输出布局。
