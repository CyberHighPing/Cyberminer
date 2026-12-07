# Cyberminer v0.3.2 技术说明与实测 / Technical Notes & Measurements

*本文件面向开发者、复测者与 Agent，集中记录编译安装、矿池 / Solo 启动命令、完整参数、测量口径、内核实现细节与证明验收；概览见根目录 [`README.md`](README.md)。*

*Quick start, detailed specs, test conditions, kernel architecture notes, and proof verification receipts. For the short overview, see [`README.md`](README.md).* [结构化数据 / JSON](benchmarks.json)

---

## 0. 快速开始 / Quick Start (RTX 5060 Ti 8 GB, Linux x86_64 / WSL2)

也可直接从 [Releases](https://github.com/CyberHighPing/Cyberminer/releases) 下载静态链接预编译包（`glibc 2.38+`，`pool` 模式支持零第三方依赖 `python3 -S -B` 运行）。源码编译需 Python 3.11+、CUDA Toolkit 13.0、CUTLASS 4.4.2、g++ (C++17 + OpenMP)、binutils、OpenSSL 3 开发包：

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

**矿池挖矿 / Stratum V4 Pool**（默认启用 strip 级流式边扫边交、换块即时中断、`gzip` 证明压缩 ~100×，无需本地 `pearl_mining` 扩展；支持 `stratum+tcp://`、`stratum+ssl://` 与可选 `--proxy`）：

```sh
python3 -B fp8miner.py pool --preset eco \
  --url stratum+tcp://<pool-host>:<port> \
  --wallet <YOUR_ADDRESS> --worker rig1 --pass x
```

*需要更短单题周期也可选 `--preset testnet2-eco`（`131,072×147,456×6,144`，单题 `~1.20 s`，`98.8 TH/s`）；`eco` / `speed` / `eco-k4` 全尺寸预设在 `pool` 模式下默认采用双槽流水线流式吐票（`--stream-hits` + `--cancel-file`），每完成一个行条带（`~124–130 ms` @ `7,001 MHz`）即异步纯 CPU 开叶提交，换块时在 `~1–2` 个条带内中断并保留 VRAM 缓冲池常驻（194 s 目标出块间隔下理论扫描 stale 约 `0.13%` + 网络传播延迟）。*

**Solo 挖矿 / Local Gateway**（本地官方网关 Unix socket）：

```sh
python3 -B fp8miner.py mine --preset eco \
  --socket "$PEARL_GATEWAY_SOCKET" --native-dir "$PEARL_NATIVE_DIR" --work-dir runs
```

---

## 1. RTX 5060 Ti 8 GB 连续热烤机 / Continuous Thermal Soak

每次稠密乘加计一次；全链路速率 = `sum(M * N * K) / total_wall_s / 1e12`（含输入生成、承诺、GEMM、折叠与筛票；开叶与提交另计）。功耗为 100 ms NVML 板卡采样梯形积分（`TBP`），商业矿池长期接受算力尚未实测。

条件：单张 RTX 5060 Ti 8 GB，功耗上限 **180 W**，负载显存 **7,001 MHz**，固定风扇 **52%**，全程 **0 个新增 Xid**，SHA-256 位精确参考核验 **`11/11`** 通过（矿工本身不写频率/电压/风扇）。

| 预设 / Preset | M × N × K (票形 / Tile) | 操作数 / 核 | 实钟 / 偏移 (MHz) | 连续题数 / 总耗时 | 全链路 / Full scan | 内核 / Kernel (% peak) | 板耗 TBP (tail15) | 能效 / Peak °C |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `eco` | 1,024,000 × 589,824 × 6,144 (`16×96`) | `eco-k6` / `s3` | 2,745 / +520 | 10 / 371.0 s | **100.0248 TH/s** | 100.2167 TMAC/s (99.04%) | **114.23 W** (114.68 W) | **0.876 TH/W** · 61 °C |
| `speed` | 1,024,000 × 589,824 × 6,144 (`16×96`) | `eco-k6` / `s3-zb` | 2,760 / +520 | 5 / 183.8 s | **100.9663 TH/s** | 101.1626 TMAC/s (99.43%) | 117.08 W (117.57 W) | 0.862 TH/W · 62 °C |
| `eco-k4` | 1,536,000 × 589,824 × 4,096 (`16×96`) | `eco-k4` / `s2` | 2,760 / +515 | 2 / 74.2 s | 100.0820 TH/s | 100.2529 TMAC/s (98.53%) | 115.34 W (115.74 W) | 0.868 TH/W · 62 °C |
| `testnet2-eco` | 131,072 × 147,456 × 6,144 (`16×96`) | `eco-k6` / `s3` | 2,760 / +515 | 4 / 4.805 s | 98.8435 TH/s | — | — | — |
| `stock-k6` | 1,024,000 × 589,824 × 6,144 (`16×96`) | `stock` / `s3` | — | — | 随机 XOF | 复用 `s3` | — | — |

- 另有一组 `2,745 / +525 MHz` 2 题稳态实测，`eco` 达到 **`113.28 W TBP @ 100.05 TH/s (0.883 TH/W)`**。
- `vllm/`（NVIDIA GB10 `sm_121`）完整指标、架构说明与 ZK-STARK 证明验收见 [`vllm/README.md`](vllm/README.md)。

---

## 2. 实现要点（开发者 / Agent 参考）/ Architecture Notes

- **SM120a 持久宽票核**：12-warp (384 线程) warp-specialized 内核（`setmaxnreg 232/32`、`src/wide_tickets_sm120.cuh`），无 bank 冲突共享内存转置尾声与 10/12 分块内联重叠；`s3-zb` 采用旋转 K 循环 + 零 beta 首步消除全部 97 条 `CS2R` 零初始化指令。
- **低开销承诺与准备**：`src/analytic_fast.cuh` 提供融合 6 层 Merkle 承诺与常量缓存行准备（单题开销 `~58–70 ms` / `< 0.20%`）。
- **256-bit 种子绑定的周期低功耗操作数 (`eco-k6` / `eco-k4`)**：将每题独立的 32 字节 `plan.seed` 映射为 `A`/`B` 双方 `col 192..447`（`±4`）上的保范数符号翻转，保持 `L2` 范数、`peak=122`、`col 0..191` 累加器锚点与 `A·B` 逐对符号抵消完全不变；即使网关或矿池在整块期间持续下发同一个 76 字节 `proposed_header`（无 extranonce），每次尝试仍生成完全独立的 `(H_A, H_B, seed_a, seed_b)` 与票面空间，无需同 header 空转等待，多卡/多矿工也不撞车（`getMiningInfo` 断线自动重连一次，`submitPlainProof` 严格只发一次）。若需传统每元素随机 XOF，仍可选用 `stock-k6` / `testnet2`。
- **纯 CPU `.cut` 检查点开叶**：`testnet2` 与全部 `16×96` 预设在 `mine` / `pool` 模式下默认开启 `PEARL_PROOF_CHECKPOINTS=1`（可设 `0` 关闭），生成 `PlainProofV4`（`0.56–0.84 MiB`，上限 `4 MiB`）仅需 **`23–40 ms`** 且零显存占用。
- **轻量 Stratum V4 矿池客户端 (`stratum_miner.py`)**：纯 Python 标准库实现（`fp8miner.py pool`，`TCP_NODELAY` + `SO_KEEPALIVE`），支持 `stratum+tcp://` / `stratum+ssl://`、`mining.set_target` 及 `--proxy`（`http://`、`socks5://`、`socks5h://`），按矿池下发 `target` / `share_bits` 筛票（保持 76 字节区块头原样不改）。在 `.cut` 纯 CPU 检查点模式下自动启用 `--stream-hits` + `--cancel-file`：GPU 侧通过双槽 `cudaEventBlockingSync` + 非阻塞 `copy_stream` + pinned host 缓冲零气泡流水线逐条带（`3,584`/`5,120` 行）吐出候选票并懒发布 `roots.bin.cut`，后台线程立即纯 CPU 开叶并 `gzip` 压缩提交（`eco-k6` / `eco-k4` 证明 `~878 KB -> ~8.3 KB` / `~586 KB -> ~6.9 KB`，可用 `--no-gzip` 关闭），GPU 不停顿且命中/中断后 VRAM 缓冲池保持常驻；仅在高度或 `prev_hash` 切换（或断线 / `code 21` / 达到 `--max-shares`）时写入取消文件即时中断，同高度 `job_id` 刷新不中断不丢单；断线指数退避重连且不重发未确认提交。
- **静态运行库构建**：`build.sh` 支持 `PEARL_STATIC_CXX=1` 静态链接 `libstdc++` / `libgcc`（CUDA Runtime 默认静态链接）。

### 内核资源占用 / `cuobjdump` (`w=96`)

| 内核 / Kernel | 寄存器 / REG | 栈 / STACK | 共享内存 / Static SMEM | `STL` / `LDL` | `CS2R` | `QMMA.SF` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `s3` (`scan_wide_tickets_s3_ovl10`) | 168 | 0 | 2,048 B | 0 / 0 | 97 | 480 |
| `s3-zb` (`scan_wide_tickets_s3_zb_ovl10`) | 168 | 0 | 2,048 B | 0 / 0 | 0 | 576 |
| `s2` (`scan_wide_tickets_s2_smem_ep`) | 168 | 0 | 2,048 B | 0 / 0 | 97 | 296 |

### 离线官方 V4 证明核验 / Offline Proof Verification (`11956cb`)

全部 5 份 `.cut` 纯 CPU `PlainProofV4` 均通过固定提交 [`11956cb9`](https://github.com/pearl-research-labs/pearl/commit/11956cb9c42a1b22ba6301a724b6dace9a1384fd) 官方 CPU 验证器离线验收，`5/5` 单比特篡改负控被拒收，并与 `gpu_proof.py` 逐字节源叶检查一致（未向公共网络提交）。

| 用例 / Case | 票索引 / Tile | 证明大小 / Bytes | CPU 开叶耗时 / ms | 官方验证 / Accepted | 1-bit 篡改拒收 / Neg Rejected |
| --- | ---: | ---: | ---: | :---: | :---: |
| `eco_s3_k6` | 1,213 | 877,497 | 32.1 | Yes | Yes |
| `speed_s3zb_k6` | 1,781 | 877,625 | 28.5 | Yes | Yes |
| `ecok4_s2_k4` | 15,915 | 586,041 | 23.2 | Yes | Yes |
| `stock_s3_k6` | 6,145 | 877,561 | 39.0 | Yes | Yes |
| `legacy_stock_w32` | 730 | 1,000,889 | 40.2 | Yes | Yes |
