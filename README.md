# Cyberminer v0.9.8

开源 Pearl V4 FP8 矿工 · **0% 开发费 · MIT 许可**  
Open-source Pearl V4 FP8 miner · **0% developer fee · MIT licensed**

两大功能 / Two ways to mine:
1. **RTX 5060 Ti 8 GB 纯挖矿** — SM120a 双轨零-DRAM `L2-B` 持久核引擎：
   - **12-Warp `256×192` (`16×96` 票形)** 主力高吞吐/极限能效核（`eco-l2b`, `eco-l2b-k2`, `REG:168 STACK:0 LOCAL:0`、全寄存器 `m[16]` 早退 1T-BLAKE3、4-byte SWAR 在线 `A` 准备、零气泡重叠尾声、`mbarrier.try_wait` + `UR` 屏障、原生稳定版 `Rb.reuse + SPAN_FIX` `BRA=0` 补丁）；
   - **全新 8-Warp `256×224` (`16×112` 合法 Pearl V4 票形)** 低功耗超宽瓦片引擎（`eco-l2b-224`, `eco-l2b-k2-224`, `REG:255`, `69.2%–70.1% Rb.reuse`、`-8.16%` TMA 搬运/MAC、4×4 蝶形跨通道折叠、预计算 `s_tma[32]` 零同步循环、`4×uint4` 合并哈希与 `fold_buf[2]` 异步 `hash_stream` 重叠），同频同压下较 `192` 直降 **`-6.6 ~ -7.1 W`** 板耗（`2,580 MHz` 仅 **`82.3–84.5 W`**、`2,745 MHz vc=0` 仅 **`93.3 W`**），实卡通过 `pearl-fp8-open` 端到端四树 BLAKE3 Merkle 证明与 `9/9` 1-bit 篡改拒收验算；
   - **免 root 全维度实时硬件遥测 (`gpu_telemetry.py`)**：状态栏与 `fp8miner.py telemetry` / `oc-status` 默认零权限实时输出 **板耗 (`W`) / 实时能效 (`TH/W`) / 0.01 °C 核心温度 / GDDR7 显存结温 (`mem °C`) / 热点温度（硬件开放时）/ 风扇 (`%`) / SM & 显存频率 (`P-State`) / 实时核心电压 (`Vcore mV`) / `XBAR & SYS` 频率 / 节流标志**（`--no-telemetry` 可关）。
   - 实卡 2-Job 稳态实测：**`62.16 TH/s @ 37.41 W` (`1.6615 TH/W`, `650 mV` 0-RPM `40 °C / 40 °C mem`)**、**`84.90 TH/s @ 82.70 W` (`1.0265 TH/W`, `eco-l2b-k2-224`)**、**`92.02 TH/s @ 89.26 W` (`1.0309 TH/W`, 新稳态 `deep` `825 mV` 零 Xid)**、**`98.18–98.26 TH/s @ 100.45–101.47 W` (`sweet` `vc=0` 24/7)**、**`100.19 TH/s @ 107.57 W` (`vc=0` 零降压破百 T)**。内置驱动分支感知省电档 **`--eco-level`**、**Stratum V4 矿池**与 **Solo 本地网关**。
2. **vLLM 大模型推理双挖 (`vllm/`)** — 在 **NVIDIA GB10 (128 GB)** 上跑本地 Qwen 时顺手挖矿，几乎不降速（长文本常比原生更快）。

---

## 1. RTX 5060 Ti 8 GB 纯挖矿 / Standalone Miner

Linux x86_64（Windows 用 WSL2），支持 **Stratum V4 矿池**（流式边扫边交 + 换块即时中断 + 默认 `gzip` 压缩）与 **Solo 本地网关**。

### v0.9.8 核心升级 / What's New in v0.9.8
- **免 root 全维度实时硬件遥测 (`gpu_telemetry.py`, `hashrate.py`, `fp8miner.py`)**：纯 Python 标准库 + `ctypes` 融合三源只读采集——`NVML`（板耗、风扇、SM/显存频率、P-State、显存占用、节流原因）、Linux 非 root `libnvidia-api.so.1`（动态通道解析 **GDDR7 显存结温 `mem_temp_c`** 与 0.01 °C 核心温度，自动过滤 Blackwell 固件屏蔽的 `255 °C` 热点哨兵值）与非 root `/dev/nvidiactl` RM 只读 ioctl（**实时 `NVVDD` 核心电压 `vcore_mv`**、`XBAR/SYS` 实测频率）。实时挖矿/测速状态栏自动展示例如 `89.3W 1.03 TH/W | gpu 44C mem 34C | fan 35% | 2580/810MHz P5 | 825mV`，新增 `python3 -B fp8miner.py telemetry` 独立只读诊断子命令，并将遥测嵌入 `oc-status`，提供 `--no-telemetry` 关闭开关。
- **全新 8-Warp `256×224` (`16×112` 票形) 超宽 L2-B 生产引擎 (`src/wide_l2b_w8_224_sm120.cuh`, `src/direct_main.cuh`, `cuda_worker.py`)**：新增 `eco-l2b-224`（`1105920×537600×3840`, `S=3`, `pn=5376, gm=6, swz=4`）与 `eco-l2b-k2-224`（`1474560×580608×2048`, `S=2`, `pn=10752, gm=6, swz=4`, `~336 KB` 证明）。主核 `scan_wide_l2b_w8_224` 以纯 8-warp `REG:255` 释放全量 `QMMA.SF` 寄存器复用（**`69.2%–70.1% Rb.reuse`**、`BRA=0`、`SASS_BAD=0`），通过 4×4 蝶形跨通道折叠将 `SHFL` 由 `897` 压降至 `225`，借助预计算 `s_tma[32]` 彻底消除瓦片主循环内全部 `__syncthreads()`（折叠额外耗时压降至 `+0.97%–1.01%`），并采用 `4×uint4` 合并加载的 `hash_16x112_strip` 配合双缓冲 `fold_buf[2]` 在独立 `hash_stream` 上与下一条带 `prep_a` 异步重叠（哈希收尾仅 `0.004 ms`）。`gm=6` 将 `B+A+2*fold` 严格锁在 32 MiB L2 内部，同时更宽瓦片容忍大幅降频的 `XBAR (~1,000 MHz)` 与 `SYS (~735 MHz)`，同频同压下较 `256×192` 省电 **`-6.6 ~ -7.1 W`**。3 组最终实卡 `16×112` 证明均通过独立 CPU 四树 BLAKE3 Merkle + 精确 FP8 GEMM 折叠重算 + `9/9` 1-bit 篡改拒收核验。
- **`--eco-level deep` 温态稳定性加固 (`oc_ctrl.py`)**：连续温态多题验证发现上一代 `deep`（`2,580/+585, vc=-5 mV -> 815 mV`）在热机 `41–45 °C` 下靠近弱 SM 电压悬崖。`v0.9.8` 将 `3/deep` 加固至 **`2,580/+555, vc=-2.5 mV, XBAR -800, SYS -1000/+25 mV`**（`825 mV`，增加 `+10 mV` 热机裕度，全套 2-Job 温态复测 **0 新增 Xid**），默认 `eco-l2b-k2` 达成 **`92.02 TH/s @ 89.26/89.18 W = 1.0309 TH/W`**（`cnt`/`tail` 双低于 `90 W`，`44 °C` 核心 / `34 °C` GDDR7 显存）；搭配 `--preset eco-l2b-k2-224` 更可下探至 **`84.90 TH/s @ 82.70 W = 1.0265 TH/W`**。
- **`crown` 0-RPM 静音能效再破纪录**：`eco-l2b` + `--eco-level crown`（`1,740/+675, vc=-20 mV`, `650 mV`, `f=0%`）实卡 2-Job 稳态实测 **`62.16 TH/s @ 37.41/37.48 W = 1.6615 TH/W`**（核心 `40 °C`、GDDR7 显存 `40 °C`）。

### 实卡复测数据 / Verified RTX 5060 Ti 8 GB Benchmarks (`v0.9.8`, `615.71.09`)

*下表为单张 RTX 5060 Ti 8 GB 使用发货静态稳定版 `BRA=0` 二进制的实卡 2-Job 连续稳态复测结果（NVML 能量计数器 `ΔmJ / Δt` 记为 `cnt`，稳态尾部瞬时功率均值记为 `tail`；核心/GDDR7 显存温度与电压来自内置非 root `gpu_telemetry.py`；完整对比、微架构剖面与证明核验见 [`BENCHMARKS.md`](BENCHMARKS.md) 与 [`benchmarks.json`](benchmarks.json)）。*

| 档位 / 预设 | 显存 / 核心 / 偏移 | 算力 / Hashrate | 功耗 `cnt` / `tail` | 能效 (`cnt` / `tail`) | 温度 (核/显存) · 电压 | 证明大小 | 说明 / Pick when |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **`eco-l2b` + `--eco-level crown`** | `810 / 1,740 / +675` (`vc=-20`) | **62.16 TH/s** | **37.41 / 37.48 W** | **1.6615 / 1.6584** | `40 / 40 °C` · `650 mV` | `549,833 B` | **`650 mV` 0-RPM 静音能效总冠军**（`f=0%`, 12-warp `192`） |
| **`eco-l2b-224` (`650 mV` 0-RPM)** | `810 / 1,740 / +675` (`vc=-20`) | **57.34 TH/s** | **35.88 / 36.13 W** | **1.5980 / 1.5870** | `40 / 38 °C` · `650 mV` | `628,025 B` | 最低板耗 `35.9 W`（`650 mV` 下静态底座占比高，能效仍以 12-warp `192` 领跑） |
| **`eco-l2b-224` (8-warp 低功耗 `K=3840`)** | `810 / 2,580 / +555` (`vc=-2.5`) | **83.83 TH/s** | **82.27 / 82.40 W** | **1.0190 / 1.0173** | `45 / 36 °C` · `825 mV` | `628,025 B` | `2,580 MHz` 最低板耗 **`82.3 W`**（较 `192` 省 **`-7.0 W`**） |
| **`eco-l2b-k2-224` (8-warp 低功耗 `K=2048`)** | `810 / 2,580 / +555` (`vc=-2.5`) | **84.90 TH/s** | **82.70 / 83.00 W** | **1.0265 / 1.0228** | `44 / 34 °C` · `830 mV` | `336,505 B` | **82.7 W 超凉低温高效档**（较 `192` 省 **`-6.6 W`**，`XBAR 998 / SYS 736`） |
| **`eco-l2b-k2-224` (`2,580` 零降压)** | `810 / 2,580 / +560` (`vc=0`) | **85.53 TH/s** | **84.49 / 84.70 W** | **1.0123 / 1.0097** | `46 / 36 °C` · `830 mV` | `336,505 B` | **零降压 `vc=0` 仅 `84.5 W`**（较同频 `192` `91.1 W` 省 **`-6.6 W`**） |
| **`eco-l2b-k2` + `--eco-level deep`** | `810 / 2,580 / +555` (`vc=-2.5`) | **92.02 TH/s** | **89.26 / 89.18 W** | **1.0309 / 1.0318** | `44 / 34 °C` · `825 mV` | **`294,649 B`** | **新加固 `<90 W` 稳态黄金档**（`+10 mV` 热机裕度，0 Xid，双破 90 W） |
| **`eco-l2b-k2-224` (`2,745` 零降压)** | `810 / 2,745 / +510` (`vc=0`) | **90.36 TH/s** | **93.31 / 93.58 W** | **0.9684 / 0.9656** | `48 / 36 °C` · `845 mV` | `336,505 B` | `vc=0` **`90+ TH/s` 低于 `94 W`**（较 `192` 省 **`-7.1 W`**） |
| **`eco-l2b-k2` + `--eco-level sweet`** | `810 / 2,745 / +510` (`vc=0`) | **98.18 TH/s** | **100.45 / 100.64 W** | **0.9774 / 0.9756** | `49 / 36 °C` · `845 mV` | **`294,649 B`** | **`24/7` 零降压主力高算力甜点档**（12-warp `192`） |
| **`eco-l2b-k2` (`100+ TH/s` `vc=-5`)** | `810 / 2,790 / +505` (`vc=-5`) | **100.14 TH/s** | **105.10 / 105.26 W** | **0.9528 / 0.9514** | `51 °C` *(v0.9.7)* | **`294,649 B`** | 稳态零 DRAM 破百 T（`2,805/+510 vc=-5`: `100.67 TH/s @ 105.68 W`） |
| **`eco-l2b-k2` (`100+ TH/s` `vc=0`)** | `810 / 2,790 / +495` (`vc=0`) | **100.19 TH/s** | **107.57 / 107.42 W** | **0.9314 / 0.9327** | `53 °C` *(v0.9.7)* | **`294,649 B`** | **零核心降压 (`vc=0`) 2-Job 稳态破百 T** |
| **`eco-l2b-k15` / `eco-l2b-k1`** | `810 / 2,760 / +520` | **97.14 / 96.35 TH/s** | **101.91 / 102.50 W** | **0.9532 / 0.9399** | *(v0.9.5 保留)* | **`222 / 149 KB`** | 证明缩小 **`-59.5% ~ -72.9%`**，最小矿池带宽 |
| **`eco-k4` (`P3 7,001 MHz`)** | `7,001 / 2,745 / +520` | **97.54 TH/s** | **100.17 / 101.06 W** | **0.9737** | *(v0.9.5 保留)* | `585,977 B` | 2D TMA `LDS.128` 满速高能效 |

*默认**完全不修改**系统频率、电压或风扇；实时硬件遥测 (`telemetry` / 状态栏) **无需 root 权限**；`--eco-level` / `--apply-clocks` / `[overclock]` 均为显式 opt-in（需 Linux `root`，支持只读 `python3 -B fp8miner.py oc-status` 与 `python3 -B fp8miner.py telemetry` 预检）。*

👉 编译安装、矿池 / Solo 命令、遥测说明与完整技术细节见 **[`BENCHMARKS.md`](BENCHMARKS.md)** · Linux 预编译包见 **[Releases](https://github.com/CyberHighPing/Cyberminer/releases)**。

---

## 2. vLLM 推理双挖 / vLLM Dual-Mining (`vllm/`)

适合 **NVIDIA GB10 (`sm_121`, 128 GB)**：正常提供 OpenAI 兼容聊天/编程/RAG 接口，处理长输入时顺手产出 Pearl V4 算力，中奖后自动本地出块。**仅含源码，不含模型权重**（需自行从 Hugging Face 下载）。

For **NVIDIA GB10 (`sm_121`, 128 GB)**: serve local OpenAI-compatible chat/coding/RAG and mine Pearl V4 during prefill with near-zero overhead (often faster than native). **Source only — download model weights from Hugging Face.**

| 模型 / Model | 场景 / Workload | 对比无挖矿速度 / Speed vs Native | 等效算力 / Hashrate |
| --- | --- | ---: | ---: |
| `Qwen/Qwen4-35B-A3B-FP8` *(支持 1M 上下文 + MoE)* | 长文本 / Prefill (拉满 MoE) | **快 0.4%–1.7%** | **6.48 – 8.46 TH/s** |
| `Qwen/Qwen4-35B-A3B-FP8` | 编程 RAG / 多轮聊天 | **快 3.0% ~ 慢 1.3%** | **0.85 – 1.87 TH/s** |
| `Qwen/Qwen3.8-27B-FP8` | 多轮聊天 / 编程 RAG | **快 22% ~ 慢 1.9%** *(vs 原生)* | **5.78 – 8.52 TH/s** |

👉 安装与一键启动命令见 **[`vllm/README.md`](vllm/README.md)**（支持 `testnet2` 与本地 `regtest`）。

---

## 文档与许可 / Docs & License

- 快速开始、完整实测、内核规格与证明核验：**[`BENCHMARKS.md`](BENCHMARKS.md)** · **[`benchmarks.json`](benchmarks.json)**
- 形式化规范参考：**[`formal/README.md`](formal/README.md)**
- vLLM 双挖完整文档与配置：**[`vllm/README.md`](vllm/README.md)**
- 许可与第三方声明：[MIT](LICENSE) · [THIRD_PARTY.md](THIRD_PARTY.md) · [Testnet2 激活块 150,283](https://blockbook.testnet2.pearlnetwork.net/block/150283)

---

## 自愿打赏 / Optional donations

如果 Cyberminer 对你有帮助，欢迎使用 **Pearl 主网 PRL** 自愿打赏。qwq  
If Cyberminer has been useful to you, optional tips in **Pearl mainnet PRL** are welcome:

`prl1p9l5qhqsk67jsx7fgqx9mtvfgpgf2uhnhdcuznfm480wchyy9333qz4q67n`
