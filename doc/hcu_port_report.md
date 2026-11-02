# DeepInfer 在海光 HCU 上的移植：DeepSeek-V4.1-Flash Channel-FP8

> 技术报告 · 2026-11 · 分支 `hcu-port`

目标：在 8× BW1100 (gfx938) 上以 DeepInfer 原生方式运行 DeepSeek-V4.1-Flash-Channel-FP8。FP4 路径在 BW1100 上不可用，全部改为 per-channel FP8 W8A8；算子优先对接 HCU 现有库，缺失的用 Triton 实现。

## 概要

| 指标 | 结果 |
|---|---|
| decode 单步（CUDA Graph） | **44 ms**（初始 1650 ms） |
| decode 吞吐 | **≈20 步/s**，EP=8，GPU 忙碌约 87% |
| prefill indexer logits | **5–12×** 提速（Triton FP8） |
| decode 与 prefill 路径 ppl 差异 | **≤ 约 3%** |

- 完整 checkpoint 加载约 100 s/rank，102.8 GiB/卡，逐字节校验通过；EP=8，每卡 48 个专家。
- 样例输出正确（“北京”、“William Shakespeare”、菜谱问答）。
- MoE：prefill 走 DeepEP normal，decode 走 DeepEP low-latency，可被 CUDA Graph 捕获。
- 数值上 decode 路径没有引入批次组成噪声之外的额外误差（详见[数值验证](#数值验证)）。

## 环境与目标配置

| 项 | 值 |
|---|---|
| 硬件 | 8× BW1100 (gfx938, 64 CU, 144 GB)，单节点 xGMI |
| 软件 | DTK 26.10，torch 2.11 (HIP)，Triton 3.6 (DTK)，TileLang 0.1.15 (DTK)，Python 3.12 |
| HCU 库 | `deepgemm`、`deep_ep`（仅 `Buffer`）、`flash_mla`（BF16 sparse fwd）、`lightop`、`deep_select`（仅 BF16） |
| 参考 vLLM 配置 | DP 8 + EP，deepep_auto，deep_gemm MoE，KV fp8_e4m3，block 256，MTP 3，max-model-len 32768，max-num-batched-tokens 16384，max-num-seqs 64 |

## 移植架构

### 平台层

- `DEEPINFER_ACCELERATOR=hcu` 选择 `PlatformHCU(PlatformGPU)`：KV 的 ue8m0 scale 按 int32 打包，安装 TileLang 兼容层，关闭 PDL 与 CTA 限制。
- `deep_cluster/hardware/hcu.py`：从 KFD sysfs 探测设备与 NUMA 节点；MFU 使用 `DEEPINFER_HCU_BF16_TFLOPS`。
- HCU 上禁用 expandable segments（启用后所有 HIP 分配都 OOM）。
- `_C` 扩展：`std::format` 缺失回退到 fmt，补齐 hipify 漏掉的 event API。

### 导入重定向

一个 meta-path finder 把 `deep_gemm`、`deep_ep`、`deep_select.interface` 映射到 `deepinfer/hcu_ops/` 的适配器，上层模型代码基本不用改。适配器通过 `import_original` 拿到原始 HCU 库；未移植的接口在调用时抛 `NotImplementedError`，不会静默出错。

### TileLang 策略

- target 必须用 `auto`（走 `hcu` 后端）；PDL 相关 intrinsic 做成 no-op。
- HCU codegen 不接受超过 4 lane 的 ramp：通过 `hcu_pass_configs` 关闭向量化。
- codegen 有问题的算子（e8m0 类型、`__1` 标识符等）用 `use_ref_on_hcu` 回退到 torch 参考实现，或改写成 Triton。

### TileKernels（分支 `hcu`，基于 v2.1.0）

pre_big_fuse 在 HCU 上走非融合链；MoE gate 的 force_random 改为无同步的 torch 路径；per_token_cast 回退到逐位一致的 Triton 实现；swiglu 使用 torch 参考实现。

## 数据格式

| 对象 | 上游 | HCU 移植 |
|---|---|---|
| 权重 | FP8 块 scale / FP4 专家 | FP8 E4M3，`weight_scale_inv` [N,1] FP32 per-channel；专家 (E,N,K) |
| 激活 | FP8 块量化 | per-token FP8（`lightop.per_token_quant_fp8`），`torch._scaled_mm` (hipBLASLt) |
| KV cache | V41_FORMAT | 保留：512 e4m3 + 16 ue8m0 = 528 B/token；decode 时 gather 并反量化成 BF16 |
| Indexer KV | FP4 | FP8 + FP32 scale，132 B/token（`FP8_FLOAT32_SF_INDEX_KV_FORMAT`） |
| Engram 表 | FP8 + E8M0，CPU RDMA 存储 | 按行分片放在 GPU（约 23.6 GB/卡），all_gather + all_to_all 取行 |

Checkpoint 的 index.json 已过时（列出的是 `.scale`，还有 43 个 BF16 `wo_a` 的 scale 条目）：加载时把名字规范化，并丢掉多余条目。

## 组件映射

| 组件 | HCU 实现 | 来源 |
|---|---|---|
| Dense FP8 GEMM | `torch._scaled_mm` per-token × per-channel | hipBLASLt |
| BF16 GEMM / HC prenorm | `deepgemm.bf16_gemm_nt`、`tf32_hc_pernorm_gemm` | HCU deepgemm |
| MoE prefill | DeepEP normal dispatch/combine + 连续分组 GEMM | HCU deep_ep + marlin_fp8 |
| MoE decode | DeepEP low-latency + masked 分组 GEMM + masked Triton swiglu | HCU deep_ep + Triton |
| Indexer logits | Triton：dense 分块 / sparse / paged / paged-sparse，FP8 dot | 新写 |
| Top-k 选择 | `deep_select` 内核（BF16、未排序）或 torch 回退 | HCU deep_select |
| Sparse attention prefill | `flash_mla_sparse_fwd` (BF16) | HCU flash_mla |
| Sparse attention decode | Triton gather + 反量化，再调 `flash_mla_sparse_fwd` | Triton + flash_mla |
| KV / indexer 写入 | Triton 量化 + 存储 | 新写 |
| RMSNorm (+残差) | Triton | 新写 |
| Engram | GPU 分片表 + 集合通信 | 新写 |
| 采样 / 部分 TileLang 算子 | torch 参考实现 | 上游 ref |

## 关键问题与修复

| 现象 | 原因 | 修复 |
|---|---|---|
| decode 单步 1650 ms，91% GPU 时间在拷贝 | `_gather_cached_kv` 的 reshape 复制了整个 KV cache | Triton gather |
| MQA kernel VMFault | padding 行带哨兵 request id 998244353，context_len 为 1 | 超出 block table 的 id 视为 padding（空 context） |
| `convert_kv_index` 访存越界 | TileLang 生成不安全访存 | 带 clamp 的就地 ref 实现 |
| ppl 643，部分 logprob 为 -inf | top_p=1 时 top-p ref 仍裁掉尾部；排序占 6 GB | 修正 mask，按 1024 行分块 |
| 中文 prompt 编码为空 | transformers 5 的 LlamaTokenizerFast Metaspace bug | 改用 AutoTokenizer |
| 所有 HIP 分配 OOM | expandable segments | HCU 上禁用 |
| clang 不认 `--fmad=false` | NVCC 专有参数 | 改为 `-ffp-contract=off` |
| deep_select 不支持 fp32 / sorted | HCU 版只支持 BF16 未排序 | 按条件走 torch 回退 |

## 性能

### decode 单步时间（EP=8，max_num_seqs=4）

| 阶段 | 单步 (ms) |
|---|---:|
| 初始移植 | 1650 |
| KV gather 修复 | 200 |
| 去同步，Triton cast/norm | 183 |
| sparse decode gather、KV 写入 | 162 |
| fused-transform 写入 | 150 |
| low-latency MoE（eager） | 123 |
| + CUDA Graph | **44** |

```mermaid
xychart-beta
    title "decode 单步时间 (ms)"
    x-axis ["初始", "gather", "去同步", "sparse", "fused", "LL MoE", "Graph"]
    y-axis "ms" 0 --> 1700
    bar [1650, 200, 183, 162, 150, 123, 44]
```

用 CUDA Graph 后约 20 步/s，GPU 忙碌约 87%，CPU 侧 launch 约 10 ms。Graph batch size 为 [1, 2, 4]。

### Prefill indexer logits（8192 query × 16384 KV × 32 head）

| 模式 | 优化前 | 优化后 | 提速 |
|---|---:|---:|---:|
| dense（完整） | 148 ms | 21 ms | ≈7× |
| dense（causal） | 148 ms | ≈12 ms | ≈12× |
| sparse | 157 ms | 29.6 ms | ≈5.3× |

做法：dense 模式每个程序让 64 个 query 行（×head）共享一个 256 位置的 K tile，跳过全部落在窗口外的 tile；E4M3 操作数直接进 dot（E4M3 乘积在 FP32 中精确，结果一致，速度翻倍）；把 `q_sf·w` 合成一个系数（relu 对正数缩放可交换）。

### Low-latency MoE（37 token）

- normal 3.8 ms → low-latency 1.5 ms。
- 与参考实现的误差和 normal 相同（约 4.6%）；LL 与 normal 之间相差 3.4e-3；Graph 回放逐位一致。

## 数值验证

### 方法

取 16 段真实文本（仓库文档），每段 2048 token prompt + 256 token 续写：

1. **decode 路径**：prefill prompt 后用 golden token 强制逐步 decode，记录每个真实 token 的 logprob。
2. **prefill 路径**：把 prompt + 续写一次性 prefill，取同一批 token 的 prompt logprob。
3. **噪声基线**：每条序列单独 prefill，与批量 prefill 比较。两者内核相同，只有批次组成和 chunk 边界不同。

两条路径在 HCU 上用的内核不同（gather 版 sparse decode 与 BF16 sparse FlashMLA、paged 与 dense indexer、LL 与 normal MoE），因此一致性检验覆盖了两套实现；temperature=1、top_p=1 保证用的是模型本身的分布。

### 结果

| 指标 | 范围 |
|---|---:|
| 真实文本 ppl | 2.5 – 10.5 |
| decode 与 prefill 的 ppl 相对差 | ≤ 约 2.75%（最大一段：8.051 对 8.279） |
| mean \|Δlogp\|：decode 与 prefill | 0.054 – 0.107 |
| mean \|Δlogp\|：批量 prefill 与单独 prefill（噪声基线） | 0.06 – 0.11 |
| 非有限 logprob | 0 |

**结论：** decode 与 prefill 的差异和噪声基线处于同一量级，decode 路径没有引入额外误差；LL MoE 已经排除是误差来源。更正：之前口头汇报的“ppl 差异在 1.9% 以内”不准确，实测最大差异约 2.75%。

**待查：** 噪声基线本身偏高（常见水平为 0.01–0.03）。可能的来源：DeepEP combine 的 BF16 累加顺序、hipBLASLt 按 M 选择不同内核、FlashMLA 的 split 数。这属于 batch invariance 问题，不影响正确性，但会影响结果的可复现性。

## 使用方式

在 DeepInfer 仓库根目录运行离线推理（CUDA Graph 开启、NextN 关闭、EP=8）：

```bash
export DEEPINFER_ACCELERATOR=hcu
export DEEPINFER_ENFORCE_EAGER=0
export DEEPINFER_USE_NEXTN_DECODE=0
python examples/offline_inference.py --model_name <checkpoint 目录> \
    --ep 8 --disable_eplb --gpu_memory_utilization 0.92 --max_num_batched_tokens 16384
```

profiling 时设 `DEEPINFER_PROFILE_WITH_STACK=1` 记录调用栈。数值验证按上一节的三遍方法，用 `golden_token_ids` 和 `prompt_logprobs` 实现。

关键环境变量：`DEEPINFER_ACCELERATOR=hcu`、`DEEPINFER_ENFORCE_EAGER=0`、`DEEPINFER_ENGRAM_FORCE_GPU_STORAGE`（HCU 上默认开启）、`DEEPINFER_FORCE_LOAD_BALANCE`（仅压测用）。

## 代码提交

| 仓库 | 分支 | 代码提交 | 改动 |
|---|---|---:|---:|
| DeepInfer | `hcu-port` | 7 | 74 文件，+2033 / −123 |
| TileKernels | `hcu`（基于 v2.1.0） | 2 | 10 文件，+284 / −10 |

## 已知限制与后续工作

| 项 | 状态 | 说明 |
|---|---|---|
| MTP / DSpark 投机解码 | ⏳ 未做 | 目前 NEXTN=0；参考配置使用 3 个 spec token |
| EPLB | ⏳ 未做 | 运行时带 `--disable_eplb`；comm weights 的接口已经接上 |
| 完整 vLLM 规模配置 | ⏳ 未验证 | 64 seqs、32k 上下文、16384 batched tokens 下的显存与 Graph batch 覆盖 |
| Batch invariance | ⏳ 待查 | 噪声基线 0.06–0.11，需要逐个算子定位 |
| 剩余 torch ref 算子 | ⏳ 待优化 | 采样、部分 TileLang 算子；等 TileLang HCU codegen 修好后再换回 |
| Engram fetch | ⚠️ 限制 | 未给定 padding 时有一次 host 同步，这时不能被 Graph 捕获；decode 已用固定 padding 规避 |
| FP8 W8A8 主路径 | ✅ 完成 | 加载、prefill、decode、LL MoE、CUDA Graph |
