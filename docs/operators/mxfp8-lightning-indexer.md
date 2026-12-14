# Ascend 950 原生 MXFP8 LTP 与 DCP 调用指南

LTP 在单个逻辑 KV 序列上选择 TopK，返回逻辑 token 索引。DCP 在当前 context-parallel rank 的本地 KV 上选择 TopK，返回本地索引和 BF16 分数。两条路径均使用 CATLASS TLA 和同一套 PA128 MXFP8 输入格式。

## 环境和入口

使用支持 Ascend 950 的 CANN 环境，以及与其匹配的 `torch`、`torch_npu` 和 `catlass.tla`。从包含本指南的 FlashInfer 分支安装包，或在该源码树中运行。首次准备某个规格时可能触发 kernel 编译。先确认 `import torch_npu`、`import acl`、`import catlass.tla` 均成功，并检查 `torch.npu.is_available()`。

| 算子 | 导入模块 | 一次性入口 | 预绑定入口 |
|---|---|---|---|
| LTP | `flashinfer.attention.quant_lightning_indexer_ltp` | `quant_lightning_indexer_ltp_mxfp8` | `prepare_quant_lightning_indexer_ltp_mxfp8` |
| DCP | `flashinfer.attention.quant_lightning_indexer_dcp` | `quant_lightning_indexer_dcp_mxfp8` | `prepare_quant_lightning_indexer_dcp_mxfp8` |

一次性入口会准备参数并执行一次。循环调用优先复用预绑定入口返回的对象。现有 FP8 入口使用独立的反量化参数，调用 packed MXFP8 时选用带 `_mxfp8` 后缀的入口。

## 通用输入与打包

| 参数 | 形状和 dtype | 约束 |
|---|---|---|
| `query[0]` | `[T,1,32,128]`，`torch.float8_e4m3fn` | 连续存储 |
| `query[1]` | `[T,1,32,2]` 或 `[T*32,2]`，`torch.int16` | 每个 head 打包四个 UE8M0 字节，分别对应连续的 32 个特征 |
| `kv_cache` | `[P,128,1,132]`，`torch.uint8` | 每个物理页有 128 个 token；页内先连续存所有 K 的 E4M3FN 字节，再连续存所有 scale 字节 |
| `weights` | `[T,32]`，`torch.bfloat16` | head 维 stride 为 1 |

所有输入放在同一张 NPU 上。页内前 16384 字节是按 token 排列的 K，紧接的 512 字节是每 token 四个 UE8M0 scale。`[P,128,1,132]` 是对页存储的视图。打包时先沿页拼接两段扁平数据，再 reshape。页 stride 可以大于 16896 字节，须为 4 的倍数，且 `stride(1)=132`、`stride(3)=1`。将 UE8M0 原始字节 reinterpret 成 `int16` 时用 `.view(torch.int16)`。scale 来自调用方的 MXFP8 量化器，下面用字节 `0x7f` 表示单位 scale。

## 可运行示例

示例建一个 17 页的缓存，单请求有四行 query。LTP 使用逐行上下文，DCP 示例模拟 CP=4 时 rank 0 的局部结果。

```python
import torch
import torch_npu
from flashinfer.attention.quant_lightning_indexer_ltp import (
    prepare_quant_lightning_indexer_ltp_mxfp8,
)
from flashinfer.attention.quant_lightning_indexer_dcp import (
    prepare_quant_lightning_indexer_dcp_mxfp8,
)

device = torch.device("npu:0")
torch.npu.set_device(device)

def i32(values):
    return torch.tensor(values, dtype=torch.int32, device=device)

t, p = 4, 17
q = torch.ones((t, 1, 32, 128)).to(torch.float8_e4m3fn).to(device)
q_scale_bytes = torch.full((t, 1, 32, 4), 0x7f, dtype=torch.uint8, device=device)
query = (q, q_scale_bytes.view(torch.int16))
k = torch.ones((p, 128, 128)).to(torch.float8_e4m3fn).to(device)
k_scale_bytes = torch.full((p, 128, 4), 0x7f, dtype=torch.uint8, device=device)
kv_cache = torch.cat(
    (k.view(torch.uint8).reshape(p, -1), k_scale_bytes.reshape(p, -1)), dim=1,
).view(p, 128, 1, 132)
weights = torch.ones((t, 32), dtype=torch.bfloat16, device=device)
page_table = i32([list(range(p))])

ltp = prepare_quant_lightning_indexer_ltp_mxfp8(
    query, kv_cache, weights, i32([[2173], [2174], [2175], [2176]]),
    page_table.expand(t, -1).contiguous(), i32([0, 0, 0, 0]),
    max_context_len=2176,
)
ltp_indices = ltp()
assert ltp_indices.shape == (t, 1, 2048)
assert ltp_indices.dtype == torch.int32

dcp = prepare_quant_lightning_indexer_dcp_mxfp8(
    query, kv_cache, weights, i32([0, 4]), i32([2176]), page_table,
    i32([8320]), cp_world=4, cp_rank=0,
    cp_kv_cache_interleave_size=128, max_kv_len=2176,
)
local_indices, scores = dcp()
assert local_indices.shape == scores.shape == (t, 1, 2048)
assert local_indices.dtype == torch.int32 and scores.dtype == torch.bfloat16
torch.npu.synchronize()
```

## LTP 元数据和返回值

- `context_lens` 为连续的 `int32[T,1]`，每个 query 填可见 KV token 数。空上下文填 0。
- `block_table` 为 `int32[T,max_pages]`，每行从逻辑页 0 开始列出物理页 ID，页维连续。连续 query 行的请求 ID 相同且长度逐行增加 1 时，内核按一次请求处理，读取该组末行的页表。同组各行应共享逻辑到物理页映射。
- `indices` 为连续的 `int32[T]` 请求 ID。一个请求的连续 query 行填写同一 ID。
- `max_context_len` 是正整数，须覆盖所有可见长度，并且不超过页表列数乘 128。它决定工作区容量。
- `topk_mode` 支持 `"auto"`（默认）、`"split_merge"`、`"stream"`。`"stream"` 只适用于可规划的输入。`reuse_k_8q=True` 启用 8Q K 复用，默认使用 4Q 调度。
- 返回 `int32[T,1,2048]`，有效值是请求内的逻辑 KV token 索引，空余位置填 `-1`。调用方若需要访问物理缓存，先根据该行页表转换 `physical_page = block_table[row, idx // 128]`，页内偏移为 `idx % 128`。

## DCP 元数据、局部候选与跨 rank 合并

元数据使用同设备连续 `int32` 张量。当前支持 `1 <= T <= 256`、`1 <= B <= 64`，页表宽度为 1～8256，`topk=2048`。

| 参数 | 形状 | 含义 |
|---|---|---|
| `cu_seqlens_q` | `[B+1]` | 请求的 query 前缀和，从 0 开始到 T 结束，空请求可重复 |
| `seqused_k` | `[B]` | 当前 rank 每请求实际可用的本地 KV 长度 |
| `block_table` | `[B,max_pages]` | 每个请求的本地逻辑页到当前 rank 的物理页映射 |
| `causal_seqlens_kv_global` | `[B]` | 每个请求最后一行 query 的全局可见上界，不包含上界位置 |

`cp_world` 为总 rank 数，`cp_rank` 从 0 开始，`cp_kv_cache_interleave_size` 为交错块长 S。请求的较早 query 行每往前一行，全局上界减 1。当前 rank 从本地前缀取出满足该上界的键。`max_kv_len` 可选，若指定则覆盖所有本地长度且不超过页表容量。`reuse_k_8q` 默认关闭。

返回两个 `[T,1,2048]` 张量，分别为本地 `int32` 索引和对应 `bfloat16` 分数。候选顺序不保证按分数排序，空余位置用 `-1` 和 `-inf` 填充。可见键少于 2048 时，有效键仍带实际分数。跨 rank 合并由调用方完成：

1. 先过滤 `local_idx == -1`。
2. 将每个有效索引转为全局逻辑索引。令 `i = local_idx`，则 `global_idx = ((i // S) * cp_world + cp_rank) * S + i % S`。
3. 对相同 query 行收集各 rank 的 `(global_idx, score)`，再按分数取全局 TopK。需要固定的同分顺序时，由合并端统一定义规则。

## 预绑定、stream 与生命周期

- 两种预绑定对象都支持 `plan(stream=stream)`，也可直接 `plan()` 使用当前 NPU stream。DCP 一次性入口也接受 `stream=`。
- 输出和工作区会复用。要跨调用保留结果，先在同一 stream 上复制输出；要跨 stream 并发，分别创建 plan，并在调用前处理生产输入的 stream 依赖。
- LTP 准备阶段会压缩请求元数据。修改 `context_lens`、请求 ID 或页表后重新 prepare。DCP 支持原地更新绑定的长度和页表张量，更新后的内容须满足原容量和分片约束。
- 输入张量的绑定地址、形状、页 stride 或 DCP 分片参数变化时重新 prepare。打包或连续化可能生成中间张量，需要更新 query scale 或权重时重新 prepare 可避免沿用旧副本。
- 测 kernel 性能时先 prepare 和预热，并将输入打包、首次编译及 DCP 跨 rank 合并的耗时单独统计。
