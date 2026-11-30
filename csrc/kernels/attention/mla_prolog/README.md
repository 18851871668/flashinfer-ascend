# MlaProlog

DS4.1 MLA prolog 融合算子。一次 launch 完成 Q/KV 双投影、双 RMSNorm、Q 侧动态
INT8 量化、INT8 GEMM、partial RoPE，并把 KV 行原地 scatter 到分页 `kv_cache`。

## 产品支持情况

| 产品 | 是否支持 |
| --- | :---: |
| Atlas A3 系列产品 | √ |
| Atlas A2 系列产品 | √ |
| Ascend950 系列 | × |

## 功能说明

固定维度：

- `HIDDEN = 5120`
- `Q_LORA = 1280`
- `KV_LORA = 512`
- `HEAD_DIM = 512`
- `NOPE_DIM = 448`
- `ROPE_DIM = 64`

计算链：

```
import torch


def _rms_norm(x, weight, eps=1e-6):
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * weight.float()


def _dynamic_quant(x):
    """per-token 对称 INT8 量化，返回 (int8, per-token scale)。"""
    x = x.float()
    scale = x.abs().amax(-1).clamp_min(1e-12) / 127
    q = (x / scale[..., None]).round().clamp(-127, 127).to(torch.int8)
    return q, scale


def _partial_rope(x, cos, sin):
    """x: [T, ..., 512]；cos/sin: [T, 1, 1, 64]；只旋转最后 64 维。"""
    t = x.shape[0]
    c = cos.reshape(t, *([1] * (x.dim() - 2)), 32)
    s = sin.reshape(t, *([1] * (x.dim() - 2)), 32)
    even, odd = x[..., 448:512:2], x[..., 449:512:2]
    x = x.clone()
    x[..., 448:512:2] = even * c - odd * s
    x[..., 449:512:2] = even * s + odd * c
    return x


@torch.no_grad()
def mla_prolog_ref(x, w_qa, w_qb, w_kv, norm_weight_qa, norm_weight_kv,
                   rope_sin, rope_cos, cache_index, kv_cache,
                   w_qb_scale, rms_norm_eps=1e-6, q_head_num=64):
    # w_qb: 逻辑 [1280, q_head_num*512] int8；NZ 格式需先 unpack
    t = x.shape[0]

    # 1. Q 投影 + RMSNorm
    qr = _rms_norm(x @ w_qa.T, norm_weight_qa, rms_norm_eps).to(torch.bfloat16)

    # 2. per-token 动态 INT8 量化
    q8, scale = _dynamic_quant(qr)

    # 3. INT8 GEMM + per-token / per-channel 反量化
    q_raw = (q8.float() @ w_qb.float()) * scale[..., None] * w_qb_scale.float()[None, :]
    q_raw = q_raw.reshape(t, q_head_num, 512)

    # 4. Q partial RoPE
    q = _partial_rope(q_raw, rope_cos, rope_sin).to(torch.bfloat16)

    # 5. KV 投影 + RMSNorm + partial RoPE + scatter
    kv = _rms_norm(x @ w_kv.T, norm_weight_kv, rms_norm_eps).to(torch.bfloat16)
    kv = _partial_rope(kv, rope_cos, rope_sin)
    kv_cache[cache_index[:, 0].long(), cache_index[:, 1].long()] = kv

    return q, qr
```

## 接口

公开入口：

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

`q_out` 可以是单个 `q` Tensor，也可以是 `(q, qr)` 二元组；
`qr_out` 可单独传。返回 `(q, qr)`。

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

`w_qb` 是唯一的 NZ 张量：

```python
w_qb_nz = torch_npu.npu_format_cast(pack_weight_nz(w_qb_logical).npu(), 29)
assert torch_npu.get_npu_format(w_qb_nz) == 29  # FRACTAL_NZ
```

`pack_weight_nz` 是测试用例里的打包辅助函数，见
`flashinfer/operators/attention/mla_prolog/cases.py`。

逻辑权重 `[K=1280, N=q_head_num*512]` 打包成
`[N/32, K/16, 16, 32] = [q_head_num*16, 80, 16, 32]`。其他张量必须是 ND。

### 输出

| 参数 | 形状 | 数据类型 | 格式 | 说明 |
| --- | --- | --- | :---: | --- |
| `q_output` | `[T, q_head_num, 512]` | BF16 | ND | Q 输出，最后 64 维已做 RoPE |
| `qr` | `[T, 1280]` | BF16 | ND | `q_norm(wq_a(x))`，不随 `q_head_num` 切分 |

### 属性

| 属性 | 类型 | 默认值 | 约束 |
| --- | --- | --- | --- |
| `rms_norm_eps` | float64（ACLNN） | `1e-6` | 有限且 > 0；DS4.1 可传 `1e-20` |
| `q_head_num` | int64 | `64` | `1 ≤ q_head_num ≤ 64`，必须是整数 |

`w_qb_scale` 在 Python 签名里是可选的 `None`，但运行期必填；传 `None` 会在
Torch 实现边界抛 `ValueError`，不存在全 1 兜底。

## 形状与约束

- `x` 必须是 2 维 `[T, 5120]`、BF16、ND、contiguous；`T ∈ [1, 4096]`。
- `rope_sin` / `rope_cos` 的第一维必须等于 `T`，且每行相邻偶奇值相等
  （interleaved RoPE）。
- `cache_index` 第一维必须等于 `T`，单次调用内 `(page, row)` 必须唯一；
  未寻址的 cache 行保持原值。
- `kv_cache` 的最后两维固定为 `[128, 512]`，页数固定为 `22594`。
- `w_qb_scale` 必须非负且有限；`norm_weight_qa` / `norm_weight_kv` 必须有限。
- `q_head_num` 只影响 `q_output`、`w_qb`、`w_qb_scale`，不影响 `x` / `qr` / `kv_cache`。
- 仅支持 fused 模式：KV 只写 `kv_cache`，没有独立 KV 输出。

## 构建

依赖：

- CANN（含 Ascend C 编译器）
- CATLASS v2.2.0，commit `6c0a3242b2effd861ac91aab1999f2226b643614`

```bash
export FLASHINFER_CATLASS_ROOT=/path/to/catlass
source /usr/local/Ascend/cann/set_env.sh   # 按实际 CANN 路径调整

python -B -m flashinfer.operators generate
python -B -m flashinfer.operators check

python -B -m flashinfer.operators build \
  --kernel-id ascendc/attention/mla_prolog/catlass/op_package/Ascend910C \
  --cache-dir build/aot-cache \
  --output-dir build/mla-prolog-aot

python -B -m flashinfer.aclnn.build --output-dir build/aclnn
```

该实现 `allow_jit_fallback=False`，必须使用 AOT 包；缺少包会抛 `AotMissingError`。
`generate` / `check` / `freeze` 不需要 NPU，但需要 CANN 工具链和 CATLASS 头文件；
编译产物目标 SoC 是 `Ascend910C`。

## 精度验证

CPU 契约测试：

```bash
python -B -m pytest -p no:cacheprovider -q tests/operators/test_mla_prolog.py
```

A3 设备上的数值验收：

```bash
FLASHINFER_OPERATOR_TEST_RELEASE=$PWD/build/mla-prolog-aot \
FLASHINFER_OPERATOR_TEST_ADAPTER=$PWD/build/aclnn \
python -B tools/run_regression.py --profile full -k mla_prolog \
  tests/operators/test_declared_implementations.py
```

单 case 调试：

```bash
python -B -m flashinfer.operators.testing mla_prolog one \
  --kernel-id ascendc/attention/mla_prolog/catlass/op_package/Ascend910C
```

验证重点：

- `q_output` / `qr` 与 CPU oracle 一致；
- `kv_cache` 只被 `cache_index` 指定行更新，未寻址行（sentinel）不变；
- `q_out` / `qr_out` 的 out-buffer identity 保持不变。

## 实现说明

| 项 | 值 |
| --- | --- |
| OpType | `FiMlaProlog` |
| 设备入口 | `fi_mla_prolog` |
| Host 入口 | `aclnnFiMlaProlog` |
| Tiling | `MlaPrologTiling` |
| Launch ABI | `aclnn.mla_prolog.v2` |
| Tiling payload 版本 | 5 |
| 架构 | arch22，`CATLASS_ARCH=2201` |
| Workspace | 动态；T=4096 时约 99 MiB，保守上界 128 MiB |
| 包 vendor | `flashinfer_mla_prolog` |

Kernel 由四段组成：`DualProjection` → `NormQuant` → `QuantMatmul` → `RopeScatter`。
`RopeScatter` 只保留 fused 路径：读入 `cache_index` 的 `(page, row)`，把
`page * 128 + row` 行写回 `kv_cache`。

文件结构：

```
csrc/kernels/attention/mla_prolog/
├── CMakeLists.txt
├── include/mla_prolog_tiling_data.h
├── op_host/mla_prolog_def.cpp
├── op_host/mla_prolog_infershape.cpp
├── op_host/arch22/mla_prolog_tiling.cpp
└── op_kernel/
    ├── mla_prolog.cpp
    └── mla_prolog_kernel.h
```
