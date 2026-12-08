# Cyberminer v0.4.0

开源 Pearl V4 FP8 矿工 · **0% 开发费 · MIT 许可**  
Open-source Pearl V4 FP8 miner · **0% developer fee · MIT licensed**

两大功能 / Two ways to mine:
1. **vLLM 大模型推理双挖 (`vllm/`)** — 在 **NVIDIA GB10 (128 GB)** 上跑本地 Qwen 时顺手挖矿，几乎不降速（长文本常比原生更快）。
2. **RTX 5060 Ti 8 GB 纯挖矿** — **100 TH/s @ ~111–114 W**（`0.905–0.907 TH/W`）；新增 **零-DRAM `eco-l2b` 融合持久核（仅 ~23 MB 显存、`0%` 显存带宽占用）**，低压 `P5 810 MHz` 实测最高 **`1.495 TH/W` @ 43.1 W**。支持 **Stratum V4 矿池**、**Solo 本地网关**与可选 **Linux RM 降压/XBAR 调优 (`[overclock]`)**。

---

## 1. vLLM 推理双挖 / vLLM Dual-Mining (`vllm/`)

适合 **NVIDIA GB10 (`sm_121`, 128 GB)**：正常提供 OpenAI 兼容聊天/编程/RAG 接口，处理长输入时顺手产出 Pearl V4 算力，中奖后自动本地出块。**仅含源码，不含模型权重**（需自行从 Hugging Face 下载）。

For **NVIDIA GB10 (`sm_121`, 128 GB)**: serve local OpenAI-compatible chat/coding/RAG and mine Pearl V4 during prefill with near-zero overhead (often faster than native). **Source only — download model weights from Hugging Face.**

| 模型 / Model | 场景 / Workload | 对比无挖矿速度 / Speed vs Native | 等效算力 / Hashrate |
| --- | --- | ---: | ---: |
| `Qwen/Qwen4-35B-A3B-FP8` *(支持 1M 上下文 + MoE)* | 长文本 / Prefill (拉满 MoE) | **快 0.4%–1.7%** | **6.48 – 8.46 TH/s** |
| `Qwen/Qwen4-35B-A3B-FP8` | 编程 RAG / 多轮聊天 | **快 3.0% ~ 慢 1.3%** | **0.85 – 1.87 TH/s** |
| `Qwen/Qwen3.8-27B-FP8` | 多轮聊天 / 编程 RAG | **快 22% ~ 慢 1.9%** *(vs 原生)* | **5.78 – 8.52 TH/s** |

👉 安装与一键启动命令见 **[`vllm/README.md`](vllm/README.md)**（支持 `testnet2` 与本地 `regtest`）。

---

## 2. RTX 5060 Ti 8 GB 纯挖矿 / Standalone Miner

Linux x86_64（Windows 用 WSL2），支持 **Stratum V4 矿池**（流式边扫边交 + 换块即时中断 + 默认 `gzip` 压缩）与 **Solo 本地网关**。单卡连续烤机实测（**已手动锁频/拉偏置**：PL **180 W**、显存 **7,001 MHz**、固定风扇 **52%**）：

| 预设 / Preset | 算力 / Hashrate | 功耗 / Power | 实钟 / 核心偏移 | 温度 | 说明 / Pick when |
| --- | ---: | ---: | ---: | ---: | --- |
| **`eco`** *(推荐)* | **99.8 – 100.0 TH/s** | **111.2 – 114.2 W** | `2,745 / +520 MHz` | 58–61 °C | 100 TH/s 主力（`xbar -800 / vcore -5 mV` 降至 `111.2 W`） |
| **`eco-k4`** | **98.9 – 100.1 TH/s** | **108.7 – 115.3 W** | `2,745–2,760 MHz` | 56–62 °C | 满频最高能效 **`0.905–0.907 TH/W`**（`sw5`, `24 MiB` 条带） |
| **`eco-810`** / `eco-k3` | **97.1 – 97.7 TH/s** | **108.9 – 110.2 W** | `810` 显存 · `2,745` | 47–53 °C | 锁 `810 MHz` 显存高速（`kern 99.6 TMAC/s`）+ 2× 更小证明 |
| **`eco-l2b`** *(新 · 零 DRAM)* | **64.5 – 96.2 TH/s** | **43.1 – 108.5 W** | `810` 显存 · `1,845–2,745` | 39–55 °C | **~23 MB 显存 / `0%` DRAM**，最高 **`1.495 TH/W`**（`1,845 MHz`） |
| **`eco-k2`** | **53.5 – 96.5 TH/s** | **36.7 – 108.4 W** | `810` 显存 · `1,605–2,745` | 42–46 °C | 3× 更小证明（`~295 KB`） |
| **`speed`** | **101.0 TH/s** | **117.1 W** | `2,760 / +520 MHz` | 62 °C | 最高算力 |

*默认不修改系统频率、电压或风扇；可选 `--xbar-ratio` / `--msvdd-vmin-mv` / `--xbar-clock-offset-mhz` / `--vcore-offset-mv` / `--domain-volt-offset-mv`（及 `--oc-config` TOML）需 Linux `root`，退出/中断自动逐字节还原。已通过官方 [`11956cb`](https://github.com/pearl-research-labs/pearl/commit/11956cb9c42a1b22ba6301a724b6dace9a1384fd) 验证。*

👉 编译安装、矿池 / Solo 命令与技术细节见 **[`BENCHMARKS.md`](BENCHMARKS.md)** · Linux 预编译包见 **[Releases](https://github.com/CyberHighPing/Cyberminer/releases)**。

---

## 文档与许可 / Docs & License

- 快速开始、完整实测、内核规格与证明核验：**[`BENCHMARKS.md`](BENCHMARKS.md)** · **[`benchmarks.json`](benchmarks.json)**
- vLLM 双挖完整文档与配置：**[`vllm/README.md`](vllm/README.md)**
- 许可与第三方声明：[MIT](LICENSE) · [THIRD_PARTY.md](THIRD_PARTY.md) · [Testnet2 激活块 150,283](https://blockbook.testnet2.pearlnetwork.net/block/150283)

---

## 自愿打赏 / Optional donations

如果 Cyberminer 对你有帮助，欢迎使用 **Pearl 主网 PRL** 自愿打赏。qwq  
If Cyberminer has been useful to you, optional tips in **Pearl mainnet PRL** are welcome:

`prl1p9l5qhqsk67jsx7fgqx9mtvfgpgf2uhnhdcuznfm480wchyy9333qz4q67n`
