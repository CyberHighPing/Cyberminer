# Cyberminer v0.3.0

开源 Pearl V4 FP8 矿工 · **0% 开发费 · MIT 许可**  
Open-source Pearl V4 FP8 miner · **0% developer fee · MIT licensed**

两大功能 / Two ways to mine:
1. **vLLM 大模型推理双挖 (`vllm/`)** — 在 **NVIDIA GB10 (128 GB)** 上跑本地 Qwen 时顺手挖矿，几乎不降速（长文本常比原生更快）。
2. **RTX 5060 Ti 8 GB 纯挖矿** — **100+ TH/s @ ~114 W**（`0.88 TH/W`）。

---

## 1. vLLM 推理双挖（重点推荐）/ vLLM Dual-Mining (`vllm/`)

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

Linux x86_64（Windows 用 WSL2）。单卡连续烤机实测（**已手动锁频/拉偏置**：PL **180 W**、显存 **7,001 MHz**、固定风扇 **52%**）：

| 预设 / Preset | 算力 / Hashrate | 功耗 / Power | 实钟 / 核心偏移 | 温度 | 说明 / Pick when |
| --- | ---: | ---: | ---: | ---: | --- |
| **`eco`** *(推荐)* | **100.0 TH/s** | **114.2 W** | `2,745 / +520 MHz` | 61 °C | 最省电（2 题最低 `113.3 W` @ `+525 MHz`） |
| **`speed`** | **101.0 TH/s** | **117.1 W** | `2,760 / +520 MHz` | 62 °C | 最高算力 |
| **`eco-k4`** | **100.1 TH/s** | **115.3 W** | `2,760 / +515 MHz` | 62 °C | 短 `K` 备选 |
| `stock-k6` / `testnet2` | 标准模式 / Standard | ~130–135 W *(`stock-k6` 估)* | — | — | 标准兼容预设（每题随机生成矩阵） |

> **免责与提示 / Note**：以上功耗为**手动降压超频**（核心锁频 + 高正偏移 + 显存 `7,001 MHz`）结果，**默认未调频功耗会明显更高**；显卡体质因卡而异，`+515~+525 MHz` 并非每张卡都稳定，请按自身显卡逐步测试。矿工本身**不会**修改频率、电压或风扇。`eco`/`speed`/`eco-k4` 均为合法低功耗预设，已通过官方 [`11956cb`](https://github.com/pearl-research-labs/pearl/commit/11956cb9c42a1b22ba6301a724b6dace9a1384fd) 离线验证；商业矿池接受算力尚未实测。  
> *Power figures above use manual clock lock, core VF offset (`+515` to `+525 MHz`), `7,001 MHz` memory clock, `180 W` PL, and `52%` fixed fan. Stock settings draw higher power, and stable offsets vary by silicon. The miner never modifies clocks, voltage, or fan speed.*

### 快速开始 / Quick Start

需 Python 3.11+、CUDA Toolkit 13.0、CUTLASS 4.4.2、g++ (C++17 + OpenMP)、binutils、OpenSSL 3 开发包：

```sh
export CUTLASS_ROOT="$PWD/../cutlass"
export CUDA_VISIBLE_DEVICES=0
python3 -m venv .venv && . .venv/bin/activate
python3 -m pip install -r requirements.txt
bash build.sh

# 自检 & 测速 / Smoke test & benchmark
python3 -B fp8miner.py bench --quick
python3 -B fp8miner.py bench --preset eco --jobs 2
```

**Testnet2 Solo 挖矿**（当前支持本地官方网关 Unix socket；Stratum 矿池协议计划在后续版本支持 / *Stratum pool support planned*）：

```sh
python3 -B fp8miner.py mine --preset eco \
  --socket "$PEARL_GATEWAY_SOCKET" --native-dir "$PEARL_NATIVE_DIR" --work-dir runs
```

---

## 技术文档与数据（开发者 / Agent）/ Docs & Specs

- 完整实测、复现条件、内核规格、证明核验与技术说明：**[`BENCHMARKS.md`](BENCHMARKS.md)** · **[`benchmarks.json`](benchmarks.json)**
- vLLM 双挖完整文档与配置：**[`vllm/README.md`](vllm/README.md)**
- 许可与第三方声明：[MIT](LICENSE) · [THIRD_PARTY.md](THIRD_PARTY.md) · [Testnet2 激活块 150,283](https://blockbook.testnet2.pearlnetwork.net/block/150283)

---

## 自愿打赏 / Optional donations

如果 Cyberminer 对你有帮助，欢迎使用 **Pearl 主网 PRL** 自愿打赏。qwq  
If Cyberminer has been useful to you, optional tips in **Pearl mainnet PRL** are welcome:

`prl1p9l5qhqsk67jsx7fgqx9mtvfgpgf2uhnhdcuznfm480wchyy9333qz4q67n`
