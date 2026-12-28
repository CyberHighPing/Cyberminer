# Cyberminer v0.9.9

开源 Pearl V4 FP8 矿工 · **0% 开发费 · MIT 许可**  
Open-source Pearl V4 FP8 miner · **0% developer fee · MIT licensed**

---

## 核心功能 / Features

1. **RTX 5060 Ti 8 GB 纯挖矿**
   - **全档位高能效**：提供静音省电（`37.4 W`）、低温低功耗（`82–93 W`）到满速破百 T（`100+ TH/s`）多套预设；内置 SM120a 零冗余 BLAKE3 融合（`LEA.HI` + `PRMT`）、双倍占用噪声生成核与可选 Blackwell PDL 流水线。
   - **免 `root` 实时硬件监控**：终端实时显示算力、功耗、能效、核心温度、GDDR7 显存温度、风扇、频率与核心电压，支持 `fp8miner.py telemetry` 随时查看（`--no-telemetry` 可关）。
   - **内置一键省电档 (`--eco-level`)**：可选 `1/mild` ~ `5/extreme` 节能档，退出按安全逆序自动还原频率与电压（先清零 VF 偏置再还原域，不向未锁频核心重加正偏置）；默认不改动任何超频或风扇设置。
   - **矿池与官方 Gateway 开箱即用**：支持 Stratum V4 矿池（`tcp`/`ssl`/代理、自动压缩、`clean_jobs` 即时切块、300 s 断网去重）与官方 `pearl-gateway` Solo / Pool 双模式（Unix socket / 本机回环 TCP、多份额提交、`nbits_override` 份额校验、`0.1 s` 快速轮询与算力上报）。
2. **vLLM 大模型推理双挖 (`vllm/`)**
   - 适用于 **NVIDIA GB10 (128 GB)** 与消费级 Blackwell (`sm_120`)：在跑本地 Qwen 大模型聊天/编程/RAG 服务时顺手产出 Pearl V4 算力，内置编译并发限流、30 s OOM 熔断保护、架构感知 B 侧准备、MoE 冻结槽省显存与离线轮换压测。

---

## 常用预设与省电档 / Presets & Eco Tiers

| 预设 / Preset | 适用场景 / Best For | 证明大小 |
| --- | --- | ---: |
| **`eco-l2b-k2`** *(主力推荐)* | 综合算力与能效最优，适合 `24/7` 日常挖矿与 `100+ TH/s` 冲高 | `~295 KB` |
| **`eco-l2b`** | `650 mV` 0-RPM 静音极致能效冠军 | `~550 KB` |
| **`eco-l2b-k2-224`** *(低功耗新增)* | 同频较 `eco-l2b-k2` 直降 **`-6.6 ~ -7.1 W`**，适合控温/控功率墙多卡矿机 | `~336 KB` |
| **`eco-l2b-224`** *(低功耗新增)* | `2,580 MHz` 最低板耗档（`82.3 W`），低温低负载运行 | `~628 KB` |
| **`eco-l2b-k15` / `eco-l2b-k1`** | 超小证明（缩小 `60%–73%`），适合极低矿池带宽场景 | `149–222 KB` |

| `--eco-level` *(可选 Linux `root`)* | 推荐预设 | 定位 / Profile |
| --- | --- | --- |
| `1` / `mild` | `eco-l2b-k2` | 跨驱动通用安全节能档（零降压） |
| `2` / `sweet` | `eco-l2b-k2` | **`24/7` 零降压主力档**（`98.2 TH/s @ 100.5 W`；换 `eco-l2b-k2-224` 仅 `93.3 W`） |
| `3` / `deep` | `eco-l2b-k2` | **`<90 W` 稳态黄金档**（`92.0 TH/s @ 89.3 W = 1.031 TH/W`；换 `eco-l2b-k2-224` 仅 `82.7 W`） |
| `4` / `crown` | `eco-l2b` | **`650 mV` 0-RPM 静音能效冠军**（`62.2 TH/s @ 37.4 W = 1.662 TH/W`） |
| `5` / `extreme` | `eco-l2b` | `645 mV` 0-RPM 深降压档（仅限体质佳样本） |

---

## 实卡测试成绩 / Verified RTX 5060 Ti 8 GB Benchmarks

*单张 RTX 5060 Ti 8 GB 连续 2-Job 稳态实测（Linux `615.71.09`，0 新增 Xid；功耗为 NVML 能量计数均值 `cnt` / 尾部稳态均值 `tail`，温压由内置免 `root` 遥测实采）。*

| 档位 / 预设 | 显存 / 核心 / 偏移 | 算力 | 功耗 (`cnt` / `tail`) | 能效 (`cnt` / `tail`) | 核心 / 显存温度 · 电压 | 定位 |
| --- | --- | ---: | ---: | ---: | --- | --- |
| **`eco-l2b` + `crown`** | `810 / 1,740 / +675` (`vc=-20`) | **62.16 TH/s** | **37.41 / 37.48 W** | **1.6615 / 1.6584 TH/W** | `40 / 40 °C` · `650 mV` | **0-RPM 静音能效冠军** |
| **`eco-l2b-224`** | `810 / 1,740 / +675` (`vc=-20`) | 57.34 TH/s | **35.88 / 36.13 W** | 1.5980 / 1.5870 TH/W | `40 / 38 °C` · `650 mV` | 最低板耗 `35.9 W` |
| **`eco-l2b-224`** | `810 / 2,580 / +555` (`vc=-2.5`) | 83.83 TH/s | **82.27 / 82.40 W** | 1.0190 / 1.0173 TH/W | `45 / 36 °C` · `825 mV` | 低功耗 `2,580 MHz`（`-7.0 W`） |
| **`eco-l2b-k2-224`** | `810 / 2,580 / +555` (`vc=-2.5`) | **84.90 TH/s** | **82.70 / 83.00 W** | **1.0265 / 1.0228 TH/W** | `44 / 34 °C` · `830 mV` | **82.7 W 超凉低温高效档** |
| **`eco-l2b-k2-224`** | `810 / 2,580 / +560` (`vc=0`) | 85.53 TH/s | **84.49 / 84.70 W** | 1.0123 / 1.0097 TH/W | `46 / 36 °C` · `830 mV` | 零降压 `84.5 W`（`-6.6 W`） |
| **`eco-l2b-k2` + `deep`** | `810 / 2,580 / +555` (`vc=-2.5`) | **92.02 TH/s** | **89.26 / 89.18 W** | **1.0309 / 1.0318 TH/W** | `44 / 34 °C` · `825 mV` | **`<90 W` 稳态黄金档** |
| **`eco-l2b-k2-224`** | `810 / 2,745 / +510` (`vc=0`) | **90.36 TH/s** | **93.31 / 93.58 W** | 0.9684 / 0.9656 TH/W | `48 / 36 °C` · `845 mV` | 零降压 `<94 W` 破 90 T（`-7.1 W`） |
| **`eco-l2b-k2` + `sweet`** | `810 / 2,745 / +510` (`vc=0`) | **98.18 TH/s** | **100.45 / 100.64 W** | **0.9774 / 0.9756 TH/W** | `49 / 36 °C` · `845 mV` | **`24/7` 零降压主力高算力档** |
| **`eco-l2b-k2`** | `810 / 2,790 / +505` (`vc=-5`) | **100.14 TH/s** | **105.10 / 105.26 W** | 0.9528 / 0.9514 TH/W | `51 °C` | 稳态破百 T（`2,805`: `100.67 @ 105.68 W`） |
| **`eco-l2b-k2`** | `810 / 2,790 / +495` (`vc=0`) | **100.19 TH/s** | **107.57 / 107.42 W** | 0.9314 / 0.9327 TH/W | `53 °C` | **零降压 (`vc=0`) 稳态破百 T** |

---

## 快速开始 / Quick Start

从 [Releases](https://github.com/CyberHighPing/Cyberminer/releases) 下载 Linux 预编译包 `Cyberminer-v0.9.9-linux-x86_64.zip` 解压即可运行（矿池模式零第三方 Python 依赖）：

```sh
# 1. 查看实时功耗、核心/GDDR7 显存温度与电压（免 root）
python3 -B fp8miner.py telemetry

# 2. 快速测速（主力档 / 低功耗 224 档）
python3 -B fp8miner.py bench --preset eco-l2b-k2 --quick
python3 -B fp8miner.py bench --preset eco-l2b-k2-224 --quick

# 3. 连接 Stratum V4 矿池开挖
python3 -B fp8miner.py pool --preset eco-l2b-k2 \
  --url stratum+tcp://<pool-host>:<port> \
  --wallet <YOUR_ADDRESS> --worker rig1 --pass x
```

---

## vLLM 推理双挖 / vLLM Dual-Mining (`vllm/`)

适合 **NVIDIA GB10 (`sm_121`, 128 GB)**，提供 OpenAI 兼容本地大模型接口的同时顺手挖矿（**仅含源码，模型权重请自行从 Hugging Face 下载**）：

| 模型 / Model | 场景 / Workload | 对比无挖矿速度 | 等效算力 |
| --- | --- | ---: | ---: |
| `Qwen/Qwen4-35B-A3B-FP8` | 长文本 / Prefill (MoE) | **快 0.4%–1.7%** | **6.48 – 8.46 TH/s** |
| `Qwen/Qwen4-35B-A3B-FP8` | 编程 RAG / 多轮聊天 | **快 3.0% ~ 慢 1.3%** | **0.85 – 1.87 TH/s** |
| `Qwen/Qwen3.8-27B-FP8` | 多轮聊天 / 编程 RAG | **快 22% ~ 慢 1.9%** | **5.78 – 8.52 TH/s** |

👉 安装与一键启动见 **[`vllm/README.md`](vllm/README.md)**。

---

## 文档与许可 / Docs & License

- 源码编译、Solo 网关、完整参数、内核技术细节与证明核验：**[`BENCHMARKS.md`](BENCHMARKS.md)** · **[`benchmarks.json`](benchmarks.json)**
- 形式化规范参考：**[`formal/README.md`](formal/README.md)**
- 许可与第三方声明：[MIT](LICENSE) · [THIRD_PARTY.md](THIRD_PARTY.md) · [Testnet2 激活块 150,283](https://blockbook.testnet2.pearlnetwork.net/block/150283)

---

## 自愿打赏 / Optional donations

如果 Cyberminer 对你有帮助，欢迎使用 **Pearl 主网 PRL** 自愿打赏。qwq  
If Cyberminer has been useful to you, optional tips in **Pearl mainnet PRL** are welcome:

`prl1p9l5qhqsk67jsx7fgqx9mtvfgpgf2uhnhdcuznfm480wchyy9333qz4q67n`
