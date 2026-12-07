# Cyberminer vLLM (Pearl V4 Dual-Mining)

面向 **NVIDIA Blackwell GB10 (`sm_121`, 128 GB 统一内存)** 的 vLLM + Pearl V4 推理/挖矿双用扩展。**仅包含程序源码、单测与配置模板，不包含任何模型权重或预编译二进制文件**；模型权重请由使用者自行从 Hugging Face 下载。**0% 开发费，MIT 开源。**

vLLM v1 (ModelRunner V1 + V2) + Pearl V4 joint-mining extensions tuned for **NVIDIA Blackwell GB10 (`sm_121`, 128 GB unified memory)**. **Source code only — zero model weights or prebuilt binaries are bundled.** Download model weights separately from Hugging Face. **0% developer fee, MIT licensed.**

---

## 一眼看懂：相比无 Pearl 慢多少？能有多少等效 TH/s？ / TL;DR: Overhead vs Native & Effective TH/s

单张 **NVIDIA GB10 (`sm_121`, 128 GB 统一内存)** 实测汇总（负百分比 = **开双挖比原生更快**；`1 MAC = 1 H`）：

| 模型与档位 / Model & Preset | 场景 / Workload | 对比**未优化官方原生** | 对比**同等优化关 Pearl** *(纯双挖损耗)* | 等效算力 / **Effective TH/s** | 推荐用途 |
| --- | --- | ---: | ---: | ---: | --- |
| **`Qwen4-35B-A3B-FP8`** `all` 121L + **MoE 37L** *(158 层拉满, `--kv-gib 2.5`)* | 51K prefill (180K KV) | -- | **-0.4% ~ -0.5% (更快)** | **8.460 TH/s** *(峰值)* | 算力拉满 + 日常长文本 |
| **`Qwen4-35B-A3B-FP8`** `attn+ple` 81L + **MoE 38L** *(`--kv-gib 2.5`)* | 51K prefill (180K KV) | -- | **-1.0% ~ -1.2% (更快)** | **8.231 TH/s** | 极速预填充 + 高算力 |
| **`Qwen4-35B-A3B-FP8`** `attn+ple` 81L + **MoE 12L** *(1M KV)* | 50K prefill (1M KV) | -- | **-1.2% ~ -1.7% (更快)** | **6.482 TH/s** | **1M 满上下文推荐** |
| **`Qwen4-35B-A3B-FP8`** `attn+ple` 81L 稠密 *(1M KV)* | **1M 满上下文** (`1,006,154` tok) | **-7.9% (更快)** | **-4.4% (更快)** | **3.997 / 3.967 TH/s** | 超长上下文低内存占用 |
| **`Qwen4-35B-A3B-FP8`** `attn+ple` 81L 稠密 *(65K KV)* | RAG18 长文本编程 (36 请求) | -- | **-3.0% (更快)** | **1.753 TH/s** | 编程 / 检索服务 |
| **`Qwen4-35B-A3B-FP8`** `attn+ple` 81L 稠密 *(65K KV)* | Team36 6 并发聊天 (72 请求) | -- | **+1.3%** *(近零损耗)* | **0.851 TH/s** | 日常多轮聊天 |
| **`Qwen3.8-27B-FP8`** `all` 256L 稠密 *(`--batch 4102`)* | RAG18 长文本编程 (36 请求) | +1.9% | +16.7% *(vs `b=2048`)* | **8.523 TH/s** *(峰值)* | Qwen3.8 极限算力 |
| **`Qwen3.8-27B-FP8`** `mlp` 128L 稠密 *(`--batch 4102`)* | Team36 6 并发聊天 (72 请求) | **-22.0% (更快)** | **-14.0% (更快)** | **5.778 TH/s** | **Qwen3.8 均衡推荐** |

> **实话实说 / Honest expectation**:
> - **为什么反而能更快？** `Qwen4` 的 121 个稠密层原生是 BF16，换成 Pearl V4 FP8 `mixed_gemm` + 融合 Triton `HyperConnection` 后 prefill 本身就快了 20.8%–24.8%；路由 MoE `w13` 经过 5 个融合 Triton kernel 并保住 `DeepGEMM w2` 后，单层几乎零开销（decode 仍走原生 CUDA Graph，实测 `29.1–29.8 tok/s` vs 原生 `29.6 tok/s`）。
> - **为什么聊天和长文本 `TH/s` 差很多？** Pearl V4 共识只计入 `M >= 1024` 的 **prefill** 矩阵，单 token **decode (`M=1`) 不产生算力**。所以输入越长（代码库/RAG/文档分析），平均 `TH/s` 越高（`4–8.5 TH/s`）；重对话短输入则约 `0.85–1.9 TH/s`。
> - **和纯挖矿机比是什么量级？** 根目录 RTX 5060 Ti 8 GB 独立纯挖在 `v0.3.0` 满尺寸预设下约 **`100.0–101.0 TH/s`（`114–117 W`）**（短题 `testnet2` 约 `98.8 TH/s`）。vLLM 双挖定位是**“跑本地大模型推理时几乎零损耗顺手白嫖 PoW”**，不是替代专业纯挖矿机。

---

## 支持的模型 / Supported Models

| 模型 / Model | 架构 / Architecture | vLLM Runner | 参与双挖的投影 / Mined Projections | 启动入口 / Entrypoint |
| --- | --- | --- | --- | --- |
| [`Qwen/Qwen3.8-27B-FP8`](https://huggingface.co/Qwen/Qwen3.8-27B-FP8) | 27B Dense hybrid GDN/QSA (FP8) | v1 ModelRunner V1 | 最多 256 个融合 (= 400 HF) FP8 稠密投影（6 个家族） | `serve_opt_vllm.py` / `launch_docker.py` |
| [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) | 35B-A3B Sparse MoE + GDN/QSA + PLE | v1 ModelRunner V2 (`qwen4_exp`) | 81 (`attn+ple`) 或 121 (`all`) 个原生 BF16 稠密投影 **+ 可选 0..40 层路由 MoE `w13` FP8 (`E=256, n_e=1024, K=2048`)** | `serve_qwen4_vllm.py` |

> **单卡提示 / Single-GPU note**: 单张 128 GB 统一内存卡无法同时驻留两个模型，请一次运行一个服务（例如 Qwen3.8 用 `127.0.0.1:8130/v1`，Qwen4 用 `127.0.0.1:8131/v1`）。普通 8 GB / 24 GB 独显无法装下这两个权重。

## 协议与共识说明 / Protocol & Consensus Notes

- **Pearl V4 (`cert_version = 4`)**: 固定对应官方源码提交 [`11956cb9`](https://github.com/pearl-research-labs/pearl/commit/11956cb9c42a1b22ba6301a724b6dace9a1384fd)。当前已在 **`testnet2`**（激活高度 [`150,283`](https://blockbook.testnet2.pearlnetwork.net/block/150283)）生效，并支持本地 **`regtest`** 端到端出块验证；**主网在 V4 激活前仍为旧版 V3（仅稠密）**。
- **路由 MoE 支持范围 (`w13` vs `w2`)**: Pearl V4 在 ZK-STARK AIR 中重新设计了 MoE 验证（完整打开中奖专家路由切片 `R[w]` 并强制严格递增无重复、单调偏移 `O`、将 `HR || HO` 绑定入 `noise_seedA` 与 `jackpotKey`）。`Qwen4-35B-A3B-FP8` 中：
  - `mlp.experts.w13` (`gate_proj + up_proj`, `E=256, n_e=1024, N=262144, K=2048`, tile `4x64`) **满足共识下限并已支持双挖**；
  - `mlp.experts.w2` (`K=512 < MIN_K=1024`) **不满足 V4 最小 `K` 限制**，继续保留在 vLLM 高速 `DeepGEMM` 上运行。
- **严格复用计算 / Strict compute reuse**: 每次被挖矿的稠密或 MoE `w13` 投影均直接把 Pearl V4 GEMM 的精确 BF16 输出交给下游算子（并在 forward hook 中校验 `shape` / `dtype` / `data_ptr()` 完全一致），**绝不做重复 GEMM**。

---

## 核心优化一览 / Key Optimizations

### 共享 GB10 (`sm_121`) 核心优化
1. **`FULL_DECODE_ONLY` CUDA Graphs (`mode=0`, `[1..8]`) + 零同步 CPU Decode 快速跳过** — 消除逐 token decode 的 Python 与 GPU 同步开销。
2. **SM121 无竞态 Autotune (`gb10_autotune.py`, `gb10_autotune_qwen4.py`)** — 强制 `tensor_hash_plus_stats(sync_loads=True)` 消除 `sm_121` 异步加载导致的 Merkle root 竞态（8 次复现 `1/8` 唯一），内置全形状实测最优 kernel 参数。
3. **PTX `satfinite` 硬件不变量 (`check_prime=False`) + 25x 批处理 CPU 账本 (`worker_ledger_cpu.py`) + 零拷贝多窗口切片 (`worker_common.py`)** — 省去冗余 `a_prime` 显存扫描（`-8.85 GB/step`），直接将 `4096 -> 2048 -> 1024` 窗口切入预分配缓冲。
4. **独立回环 RPC 喂块与即时 ZK 出块桥 (`live_solo_bridge.py`)** — 仅连本机回环 `pearld` RPC（`127.0.0.1` / `::1` / `localhost`），显式白名单 RPC 方法、校验 coinbase 收款地址与 `v4_cache.bin` 指纹（SHA-256 + BLAKE3），中奖后立即拉起独立 `Fp8Prover(Device.B200)` 子进程生成 ZK-STARK 证明并 `submitblock`（按 `K` 自动估算内存，支持 `testnet2` 与 `regtest`，亦兼容外部 `PEARL_GATEWAY_APP_DIR`）。

### `Qwen/Qwen3.8-27B-FP8` 专项优化
- **`--batch 4102` (`4096 + max_num_seqs`)**: 避免 Mamba `1024`-block 对齐把混合 prefill 向下截断为 `3072`，稳定触发 `M=4096` Pearl GEMM（`60.1 TH/s`）。
- **双向融合 Triton `GemmaRMSNormChecked` (`fast_guard.py`)**: 替换 129 个 `GemmaRMSNorm` 的未融合 eager 回退（**8.55x 提速**，`-735.6 ms/step`，`cos=1.0000000`），同时在寄存器内完成输入 `C` 与输出 `A` 有限性检查。
- **Split-2048 原生 CUTLASS 回退 (`K > 5120` 且 `M > 2048`)**: 高 `K` 原生回退节省 `-215.4 ms/step`。

### `Qwen/Qwen4-35B-A3B-FP8` 专项优化（稠密 1M + 路由 MoE `w13`）
- **原生 BF16 -> Pearl V4 FP8 反向提速**: 121 个稠密投影原生为 BF16（`attn+ple` 81L 的 `CompactB` 仅 `1.40 GiB`，全 121L 仅 `1.47 GiB`），通过 hook `Qwen4ExpLowLatencyLinearMethod.apply` 保留 decode 小矩阵加速，prefill `M=4096` GEMM 比原生 BF16 **快 20.8%–24.8%**。
- **SM121 融合 `HyperConnection` Triton 补丁 (`use_fast_hc_triton=True`)**: 修复上游仅对 `sm90` 启用 `hc_up_gate_mix_triton` 的遗漏，80 个 block 节省 `11.1 GB/step` 显存流量（`99.6 ms -> 38.5 ms`，`max_diff=0.0000`）。
- **原生 1M (`1,048,576`) 零尾块对齐 (`--block-size 4096 --batch 4102 --gpu-mem 0.70`)**: 覆盖默认 `block_size=2112`（避免 `4224 = 4096 + 128` 尾块拆分），保留 `--enable-prefix-caching`，分配 `1,122,638+` FP8 KV tokens。
- **ModelRunner V2 密码学级混合批次校验 (`worker_opt_qwen4.py`)**: 交叉验证 `SchedulerOutput`、`InputBatch`、`RequestState`、`query_start_loc_np` 与精确 GPU `input_ids`/`positions`，确保混合 prefill+decode 0 修复、0 重复行。
- **路由 MoE `w13` 融合引擎 (`moe_pearl_qwen4.py`, `--moe-w13-layers`)**:
  - 5 个融合 Triton kernel（含打包 `int32` UE8M0 直接反量化 `7.56 ms`、融合 `silu_mul_ue8m0_quant_scatter_checked` `0.42 ms`），输出直接送入 vLLM `DeepGEMM w2`。
  - **生命周期复用 `MoeWorkspacePool`（`-70.2%` 临时显存）**: 将 `M={1024, 2048, 4096}` 全部 3 个桶以及互斥的 Phase A/B（`ap_g`/`c`/`a_prime`/`roots` 等 `140.8 MiB`）与 Phase C（`mm2` `255.0 MiB`）共享为单个 256B 对齐 slab，实测总临时显存从 **`~965 MiB` 压至 `287.79 MiB`（实省 `~677 MiB`）**。
  - **防驱逐自动水位封顶 (`--moe-reserve-gib`, 默认 `reserve_gib + 4.5 GiB`)**: 实测 OS `MemAvailable` 差值并优先原位刷新已驻留层，达到安全上限后对未驻留层自动冷却 `30s`；直接传 `--moe-w13-layers 40` 即可自动吃满当前可用内存且**保持 0 次稠密缓存驱逐**。
  - **精简 `CompactB`（`545.13 MiB/layer`）+ 零同步 A-plane ring（`~10.13 MiB/layer` @ `M=4096`）+ 专用无载荷 `HitSignal`**: 中奖时才在 CPU 按需重建 `b_commitment`（`~0.505 s`）。

---

## 前置依赖与模型下载 / Prerequisites & Model Download

1. **硬件与系统**: NVIDIA GB10 (`sm_121`, 128 GB 统一内存), Linux, CUDA 13+, Python 3.12。
2. **官方 Pearl V4 构建 (`PEARL_BUILD_DIR`)**:
   - 从 [`pearl-research-labs/pearl`](https://github.com/pearl-research-labs/pearl/commit/11956cb9c42a1b22ba6301a724b6dace9a1384fd) 固定提交 `11956cb9c42a1b22ba6301a724b6dace9a1384fd` 构建：
     - `pearld` 节点（同步到 `testnet2`，或本地 `--regtest`）
     - Python 原生扩展 `pearl_mining.so`（放于 `$PEARL_BUILD_DIR/python/` 或通过 `PEARL_NATIVE_DIR` 指定）
     - 上游 Python 包源码（`miner-base`, `miner-utils`, `pearl-gateway`, `pearl-gemm`, `vllm-miner` 位于 `$PEARL_BUILD_DIR/miner/*/src` 或 `$PEARL_BUILD_DIR/source/miner/*/src`）
     - 验证器缓存 `zk-pow/src/v4/api/v4_cache.bin`（SHA-256 `dc622c18897d980d241c6dfc7a382538bd97af1380befe1738f364b20398fc7d`）
3. **vLLM 与 Python 依赖**:
   - 安装本目录辅助依赖：`python3 -m pip install -r requirements.txt`
   - Qwen3.8: 支持 v1 ModelRunner V1 的 [vLLM](https://github.com/vllm-project/vllm)（推荐配合只读 Docker 镜像 + `launch_docker.py`）。
   - Qwen4: 支持 `qwen4_exp`、ModelRunner V2 与 SM121 `DeepGEMM` 的 [vLLM](https://github.com/vllm-project/vllm)（实测基于含 `qwen4_exp` 的 vLLM 0.35 源码构建）。
4. **自行下载模型权重（仓库不自带权重）/ Download Model Weights Separately**:

```bash
# 安装 Hugging Face CLI（如尚未安装）
python3 -m pip install -U huggingface_hub

# 下载 Qwen3.8-27B-FP8（按需）
hf download Qwen/Qwen3.8-27B-FP8 --local-dir /path/to/Qwen3.8-27B-FP8

# 下载 Qwen4-35B-A3B-FP8（约 56 GiB，按需）
hf download Qwen/Qwen4-35B-A3B-FP8 --local-dir /path/to/Qwen4-35B-A3B-FP8
```

建议加载前核对所有 `.safetensors` 分片哈希，确认目录中无 `.pt`/`.bin`/`.pkl`/`.so`，并审查开启 `--trust-remote-code` 时的自定义 `.py` 与 chat template。推理默认强制离线模式（`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`）。

---

## 快速开始 / Quick Start

### 1. 配置环境变量 / Configure `.env`

```bash
cd vllm
cp .env.example .env
# 编辑 .env，填入你的模型路径、PEARL_BUILD_DIR、本机回环 pearld RPC 凭据与收款地址
# .env 已被根 .gitignore 严格排除，切勿提交
set -a && source .env && set +a

# 检查本机回环 pearld 模板与当前难度
python3 -B live_solo_bridge.py status
```

### 2. 运行 `Qwen/Qwen4-35B-A3B-FP8`（推荐）

```bash
# A) 极限算力档（180K FP8 KV + 121L 全稠密 + 自动装满 ~37-38/40 层 MoE w13 -> 8.23-8.46 TH/s，比原生快 0.4%-1.2%）
python3 -B serve_qwen4_vllm.py \
  --model "$QWEN4_MODEL_DIR" \
  --live-local \
  --families all \
  --moe-w13-layers 40 \
  --kv-gib 2.5 --max-len 131072 --max-seqs 2 --block-size 4096 --batch 4102 \
  --tool-call-parser qwen4 --reasoning-parser qwen4 \
  --host 127.0.0.1 --port 8131

# B) 1M 满上下文 + 81L 稠密 + 自动安全封顶 MoE w13（0 驱逐，依可用内存自动驻留 ~12-19 层）
python3 -B serve_qwen4_vllm.py \
  --model "$QWEN4_MODEL_DIR" \
  --live-local \
  --families attn+ple \
  --moe-w13-layers 40 \
  --max-len 1048576 --max-seqs 2 --block-size 4096 --batch 4102 --gpu-mem 0.70 \
  --tool-call-parser qwen4 --reasoning-parser qwen4 \
  --host 127.0.0.1 --port 8131

# C) 1M 满上下文 + 仅 81L 稠密（不启用 MoE，预留 ~20 GiB 可用内存）
python3 -B serve_qwen4_vllm.py \
  --model "$QWEN4_MODEL_DIR" \
  --live-local \
  --families attn+ple \
  --max-len 1048576 --max-seqs 2 --block-size 4096 --batch 4102 --gpu-mem 0.70 \
  --tool-call-parser qwen4 --reasoning-parser qwen4 \
  --host 127.0.0.1 --port 8131

# D) 65K 高并发对话（863,618 FP8 KV tokens，默认 block_size=2112）
python3 -B serve_qwen4_vllm.py \
  --model "$QWEN4_MODEL_DIR" \
  --live-local \
  --families attn+ple \
  --batch 4232 --gpu-mem 0.68 \
  --host 127.0.0.1 --port 8131
```

> 也可显式指定固定 MoE 层数（如 `--moe-w13-layers 12`）。默认稳态保留水位 `--moe-reserve-gib = reserve_gib + 4.5`（默认 `12.5 GiB`）会自动阻止 MoE 挤占稠密缓存的 `8 GiB` 保留线。

### 3. 运行 `Qwen/Qwen3.8-27B-FP8`

```bash
# 终端 1：启动宿主机回环喂块与自动 ZK 出块守护进程
# 注意：launch_docker.py 默认写入 $PEARL_STATE_DIR/<tag>-<ts>/candidates，因此监听 $PEARL_STATE_DIR（或两边同时传相同的 --candidate-dir）
python3 -B live_solo_bridge.py feed \
  --profile qwen38 \
  --feed-dir "$PEARL_FEED_DIR" \
  --candidate-dir "$PEARL_STATE_DIR"

# 终端 2：只读沙箱 Docker 启动 Qwen3.8（推荐 mlp 128L 预设；也可用 --families all 开启全 256 融合层）
python3 -B launch_docker.py \
  --families mlp --batch 4102 --port 8130 \
  --tool-call-parser qwen3_coder --reasoning-parser qwen3
```

*(也可在宿主机环境中直接运行 `python3 -B serve_opt_vllm.py --model "$MODEL_DIR" --issued "$PEARL_ISSUED_JSON" --state-dir "$PEARL_STATE_DIR" --candidate-dir "$PEARL_STATE_DIR/candidates"`。若启用 `serve_qwen4_vllm.py --admin`，`/pearl/*` 控制接口默认仅允许绑定回环地址 `127.0.0.1` / `localhost`。)*

### 4. 本地 `regtest` 零难度出块自检 / Local Regtest Verification

```bash
export PEARL_NETWORK=regtest
export PEARL_RPC_URL=http://127.0.0.1:18443
export PEARL_RPC_USER=YOUR_REGTEST_USER
export PEARL_RPC_PASSWORD=YOUR_REGTEST_PASSWORD
export PEARL_PAYOUT_ADDRESS=YOUR_REGTEST_ADDRESS

python3 -B live_solo_bridge.py status
# 使用 --live-local 启动 serve_qwen4_vllm.py 后发送一条 >=4096 tokens 的请求即可触发真实 V4 ZK-STARK 出块与 submitblock
```

### 5. 离线自动化单测与提交前隐私自检 / Offline Tests & Privacy Audit

```bash
# 无需 GPU，运行全部 15 项单元测试、CLI fail-fast 守卫与静态契约检查
python3 -B -m unittest discover -s tests -v

# 通用零泄露扫描（零个人路径/IP/钱包/邮箱/Token/非 ASCII 代码/CRLF）
python3 -B privacy_audit.py

# 可选：附加仅存本地的正则黑名单（切勿提交该黑名单文件！）
python3 -B privacy_audit.py --extra-patterns-file /tmp/local_only_denylist.txt
```

---

## 详细实测数据 / Detailed Benchmarks (NVIDIA GB10, `sm_121`)

所有数据均在单张 NVIDIA GB10 (`sm_121`, 128 GB 统一内存) 上实测；`1 MAC` 计 1 次有效算力工作量。

### 1. `Qwen/Qwen4-35B-A3B-FP8` 路由 MoE `w13` 拉满配对基准（`50,950` tok prefill, `--kv-gib 2.5`, `180,588` FP8 KV）

使用固定真实 `testnet2` 模板快照消除中途出块轮换噪声，开启 `MoeWorkspacePool` 生命周期复用（3 桶合计 `287.79 MiB`）与默认 `reserve_gib + 4.5` 自动防抖封顶：

| 模式 / Mode | Prefill 用时 | 对比 `native_opt` | Prefill tok/s | 48-tok Decode | 有效 MAC (稠密 + MoE) | **Pearl V4 TH/s** | MoE 驻留 / `ws+ring` | 驱逐 / 最低内存 | 保真度 (`min_cos`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `native_opt` (pre / post) | 11.988 / 11.970 s | baseline *(0.15% 漂移)* | 4,250.1 / 4,256.3 | 25.7 / 29.6 | 0 | 0 | 0 / -- | 0 / 31.74 GiB | -- |
| `dense_81L` (`attn+ple`) | **11.935 s** | **-0.3% ~ -0.4%** | **4,268.9** | 28.8 | 65.86 T (65.86 + 0) | **5.518** | 0 / -- | 0 / 28.18 GiB | -- |
| `dense_81L + moe16` | **11.970 s** | **0.0% ~ -0.2%** | **4,256.3** | 29.4 | 79.22 T (65.86 + 13.36) | **6.618 (+19.9%)** | 16/16 / 0.484 GiB | 0 / 22.83 GiB | 16/16 (`0.998325`) |
| **`dense_81L + moe38`** *(auto-cap)* | **11.850 s** | **-1.0% ~ -1.2%** | **4,299.6** | 29.1 | **97.54 T** (65.86 + 31.68) | **8.231 (+49.2%)** | **38/40 / 0.756 GiB** | **0 / 10.11 GiB** | **38/38 (`0.997121`)** |
| **`dense_121L + moe37`** *(auto-cap)* | **11.928 s** | **-0.4% ~ -0.5%** | **4,271.3** | **29.8** | **100.91 T** (70.07 + 30.84) | **8.460 (+53.3%)** | **37/40 / 0.743 GiB** | **0 / 9.97 GiB** | **37/37 (`0.997006`)** |

*全部 arm 针词 100% 召回；同批 `dense_121L`（无 MoE）出现过一次 `16.558 s`（`70.07 T`, `4.232 TH/s`, `0` 驱逐）的冷抖动，随后全 121 稠密 + 37 MoE（158 层）热态稳定在 `11.928 s`。*

### 2. `Qwen/Qwen4-35B-A3B-FP8` 全 1M KV 下的 MoE 对比（`50,221` tok, `--gpu-mem 0.70`）

| 模式 / Mode | Prefill 用时 | 对比 `native_opt` | Prefill tok/s | 有效 MAC (稠密 + MoE) | **Pearl V4 TH/s** | 稠密驱逐 / 最低可用内存 | MoE 保真度 (`min_cos`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `native_opt` (pre / post) | 11.86–11.91 s | baseline | 4,215.7–4,235.8 | 0 | 0 | 0 / 19.45–20.07 GiB | -- |
| `dense_81L` (warm / cold) | 11.98–12.04 s *(cold 15.08 s)* | +0.6%–1.5% *(warm)* | ~4,171–4,192 | 65.87 T (65.87 + 0) | 5.47–5.50 *(cold 4.368)* | 0 / 17.46 GiB | -- |
| **`dense_81L + moe12`** | **11.71 s** | **-1.2% ~ -1.7%** | **4,289.0** | **75.89 T** (65.87 + 10.02) | **6.482 (+17.8%)** | **0 / 11.40 GiB** | **12/12 (`0.998367`)** |

*升级 `MoeWorkspacePool` 显存复用（省 `~677 MiB`）与自动防抖封顶后，在 `--gpu-mem 0.70` 下直接传 `--moe-w13-layers 40` 已验证可在零稠密驱逐前提下自动装入最高 `19/40` 层（`ws+ring = 0.521 GiB`，`minMem = 9.36 GiB`，`19/19` 保真度 `cos=0.997903`，总 MAC `+24.1%`），不再出现早期 `moe16/20` 跌破 `8 GiB` 保留线的抖动退化。*

#### 单层完整 MoE (`w13 + SiLU*mul + w2 + unpermute`) 延迟对比（Native `DeepGemm` vs Fused Pearl `w13` + `DeepGemm w2`）

| 批大小与路由分布 / Batch & Routing | Native `DeepGemm` | Fused Pearl `w13` | 变化 / Delta | 余弦相似度 vs FP32 |
| --- | ---: | ---: | ---: | ---: |
| `M=4096` uniform (`128`/expert) | 7.63 ms | **7.26 ms** | **-4.8%** | `0.99814` (nat `0.99849`) |
| `M=4096` Zipf (`0/13/874`) | 7.16 ms | 7.31 ms | +2.0% | `0.99809` (nat `0.99846`) |
| `M=2048` Zipf | 5.16 ms | **5.02 ms** | **-2.7%** | `0.99806` |
| `M=1024` Zipf | 4.25 ms | **3.78 ms** | **-11.3%** | `0.99807` |

### 3. `Qwen/Qwen4-35B-A3B-FP8` 稠密多轮服务与 1M 长上下文

- **Team36 (6 并发, 72 请求, 65K KV, `--batch 4232 --gpu-mem 0.68`)**: Native `161.54 s` (`61.70 tok/s`) vs `attn+ple` 81L **`163.70 s` (`+1.3%`, `61.41 tok/s`, `0.8511 TH/s`)** vs `all` 121L `168.62 s` (`+4.4%`, `0.8785 TH/s`)。
- **RAG18 (长上下文编程/检索, 36 请求)**: Native `96.90 s` vs `attn+ple` 81L **`94.02 s` (`-3.0%` 更快, `1.7527 TH/s`)** vs `all` 121L **`94.05 s` (`-2.9%` 更快, `1.8730 TH/s`)**。
- **Full 1M (`1,006,154` tokens, 3 深度大海捞针, `--block-size 4096 --batch 4102 --gpu-mem 0.70`)**:

| 模式 / Mode | Turn-1 TTFT | 对比 Stock / Opt | Prefill tok/s | Turn-2 TTFT (`99.7%` cached) | 2-Turn Wall | Needles | 平均功耗 / 能耗 | 有效 MAC | **Pearl V4 TH/s (T1 / 2T)** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock Native 1M | 357.79 s | baseline | 2,812.1 | 1.55 s | 360.82 s | 3/3 | 22.37 W / 8.07 kJ | 0 | 0 |
| Opt Native 1M (`+HC Triton`) | 344.58 s | -3.7% / base | 2,919.9 | 1.48 s | 347.55 s | 3/3 | 22.88 W / 7.95 kJ | 0 | 0 |
| **Pearl V4 `attn+ple` (81L)** | **329.44 s** | **-7.9% / -4.4%** | **3,054.1** | 1.98 s | **332.92 s** | **3/3** | 22.95 W / **7.64 kJ** | **1,320.65 T** | **3.997 / 3.967** |
| **Pearl V4 `all` (121L)** | **345.11 s** | -3.5% / +0.2% | 2,915.5 | 2.02 s | 348.63 s | 3/3 | **22.31 W** / 7.78 kJ | **1,405.01 T** | **4.060 / 4.030** |

### 4. `Qwen/Qwen3.8-27B-FP8` 多轮服务（`--batch 4102`）

| 负载 / Workload | 模式 / Mode | Wall Time | 对比 Stock / Opt (`b=2048`) | Output tok/s | Facts | 平均功耗 / 能耗 | **Pearl V4 TH/s** |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Team36 (6 并发, 72 请求) | Stock Native (`b=2048`) | 402.77 s | baseline | 19.24 | 156/180 | 24.01 W / 9.67 kJ | 0 |
| Team36 | Accelerated Native (`b=2048`) | 365.22 s | -9.3% / base | 21.07 | 155/180 | 25.27 W / 9.23 kJ | 0 |
| Team36 | **Pearl `mlp` (128L, `>=32G` res)** | **314.21 s** | **-22.0% / -14.0%** | **24.65** | 154/180 | **21.30 W / 6.69 kJ** | **5.778** |
| Team36 | **Pearl `all` (256/400)** | **326.42 s** | **-19.0% / -10.6%** | **23.89** | **158/180** | **21.17 W / 6.91 kJ** | **7.913** |
| RAG18 (36 请求) | Stock Native (`b=2048`) | 357.73 s | baseline | 10.34 | 73/90 | 27.84 W / 9.96 kJ | 0 |
| RAG18 | Accelerated Native (`b=2048`) | 312.10 s | -12.8% / base | 11.66 | 79/90 | 29.93 W / 9.34 kJ | 0 |
| RAG18 | **Pearl `mlp` (128L)** | **327.94 s** | **-8.3% / +5.1%** | **11.19** | 76/90 | **28.24 W / 9.26 kJ** | **6.611** |
| RAG18 | **Pearl `all` (256/400)** | 364.36 s | +1.9% / +16.7% | 9.99 | 77/90 | 26.45 W / 9.64 kJ | **8.523** |

### 5. 官方 V4 ZK-STARK 证明与 `pearld` 验收（`Fp8Prover(Device.B200)` + `v4_cache.bin`, 12 CPU 线程）

| 模型 / Model | 投影 / Projection | 形状 `[M, N, K]` | `pub / zk` Bytes (`<= 62,000`) | Prove 用时 | Verify 用时 | Peak RSS |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `Qwen4-35B-A3B-FP8` | `mlp.experts.w13` (**MoE, `E=256`**) | `[4096, 262144, 2048]` | `336 / 61,182` | 14.87 s | 40.3 ms | 9.67 GiB |
| `Qwen4-35B-A3B-FP8` | `self_attn.qkv_proj` | `[4096, 9856, 2048]` | `240 / 61,182` | 15.45 s | 7 ms | 10.04 GiB |
| `Qwen4-35B-A3B-FP8` | `ple.kv_proj` | `[2048, 10240, 2048]` | `240 / 61,182` | 15.33 s | 11 ms | 13.01 GiB |
| `Qwen4-35B-A3B-FP8` | `linear_attn.out_proj` | `[2048, 2048, 4096]` | `240 / 61,182` | 19.14 s | 10 ms | 13.01 GiB |
| `Qwen3.8-27B-FP8` | `mlp.gate_up_proj` | `[4096, 34816, 5120]` | `240 / 61,182` | 27.76 s | 15 ms | 19.15 GiB |
| `Qwen3.8-27B-FP8` | `linear_attn.out_proj` | `[1024, 5120, 6144]` | `240 / 61,182` | 28.67 s | 15 ms | 21.40 GiB |
| `Qwen3.8-27B-FP8` | `mlp.down_proj` | `[1024, 5120, 17408]` | `240 / 61,182` | 88.68 s | 28 ms | 63.60 GiB |

*`Qwen4` 稠密与 `mlp.experts.w13` 路由 MoE 均已在未修改的 `pearld --regtest` 上通过真实 vLLM 端到端 `submitblock` 验收（返回 `None` 接收，单比特篡改被拒绝）。`K = 17408` 在 128 GB 卡上证明需先释放 vLLM 内存，`live_solo_bridge.py` 通过 `required_prover_gib(k)` 与 `on_need_memory` 自动处理。*

---

## 目录文件说明 / Module Layout

- `serve_qwen4_vllm.py` / `worker_opt_qwen4.py` / `moe_pearl_qwen4.py` / `gb10_autotune_qwen4.py`: `Qwen4-35B-A3B-FP8` 服务端（含 `--kv-gib` 与 `--live-local`）、ModelRunner V2 worker、路由 MoE `w13` 融合引擎（含生命周期复用 `MoeWorkspacePool` 与防驱逐自动水位）与 SM121 autotune 表。
- `serve_opt_vllm.py` / `launch_docker.py` / `worker_opt.py` / `gb10_autotune.py`: `Qwen3.8-27B-FP8` 服务端、只读 Docker 启动器、ModelRunner V1 worker 与 SM121 autotune 表。
- `worker_common.py` / `fast_guard.py` / `fast_pipeline.py` / `worker_ledger_cpu.py`: 共享多窗口切片与 CPU decode 跳过、融合 Triton norm/SwiGLU 检查、零分配 `StageWorkspacePool`、批处理 CPU 账本。
- `compact_b.py` / `finite_guard.py` / `guard_rows.py` / `guard_rows_kernel.py` / `pearl_forward.py` / `worker_rows.py` / `worker_mixed.py`: 共享 `CompactB` 缓存、行级有限性守卫、Pearl V4 运行时辅助与混合批次准入校验。
- `live_solo_bridge.py`: 独立回环 `pearld` RPC 喂块、geometry 白名单校验（含 MoE `w13`）、ZK 证明与 `submitblock` 桥接器。
- `tests/test_vllm_offline.py` / `privacy_audit.py` / `.env.example` / `requirements.txt`: 免 GPU 离线自动化测试、发布前零泄露扫描器、环境变量模板与依赖清单。
