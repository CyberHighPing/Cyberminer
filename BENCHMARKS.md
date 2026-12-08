# Cyberminer v0.4.0 技术说明与实测 / Technical Notes & Measurements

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

### 1.1 可选 Linux NVIDIA RM 底层调优 (`[overclock]`, `oc_ctrl.py`)

默认**完全不改**频率与电压。需要底层时钟域/电压偏移时，可在 `bench` / `mine` / `pool` 传入 CLI 参数或 `--oc-config oc.toml`（需 Linux `root`，通过 PCI Bus ID 精确解析 RM `deviceInstance`，写入前保存完整二进制控制块，要求精确回读，退出或 `SIGINT`/`SIGTERM` 自动逐字节还原）；支持只读诊断 `python3 -B fp8miner.py oc-status`：

| 命令行参数 | `[overclock]` 键 | 配置范围 | 说明 |
| --- | --- | --- | --- |
| `--xbar-ratio` | `xbar_ratio` | `0.05–1.00`（最多 4 位小数） | `GPC→XBAR` `U16.16` 传播比（仅 `type=3` 比例拓扑生效；单轨 `type=5` 电压耦合卡自动提示跳过） |
| `--msvdd-vmin-mv` | `msvdd_vmin_mv` | `-500–0 mV` | 双轨独立 `MSVDD` 最低电压偏移（单轨 `NVVDD` 卡如 RTX 5060 Ti 自动跳过；未验证驱动布局不盲写） |
| `--xbar-clock-offset-mhz` | `xbar_clock_offset_mhz` | `-1500–0 MHz` | XBAR 频率偏移（按驱动 `GET_INFO` 实报范围校验，GB206 为 `-1000..0`） |
| `--vcore-offset-mv` | `vcore_offset_mv` | `-200–0 mV` | 核心 `GPC` `NVVDD` 电压偏移（GB206 实测可实时拉低 `NVVDD`） |
| `--domain-volt-offset-mv` | `domain_volt_offset_mv` | `-250–0 mV` | 其余可调时钟域电压偏移（双轨卡写 `MSVDD` rail 1；单轨卡共享 `NVVDD`，负值会**提高**非 GPC 频率，建议保持 `0`） |
| `--sys-clock-offset-mhz` | `sys_clock_offset_mhz` | `-1500–0 MHz` | 可选 `SYS` 时钟域频率偏移 |
| `--aux-clock-offset-mhz` | `aux_clock_offset_mhz` | `-1500–0 MHz` | 可选其余可调辅助时钟域频率偏移 |

> **单轨 GB206 (RTX 5060 Ti, 驱动 `615.71.09`) 关键实测提示：**
> 1. RTX 5060 Ti 为**单轨 `NVVDD`**（`rail_mask=0x1`，无独立 `MSVDD` 供电轨，`GPC→XBAR` 为 `type=5` 电压耦合）。
> 2. **`P5 810 MHz` 最低频率地板**：P5 硬下限为 `XBAR >= 885 MHz`、`SYS >= 660 MHz`。低核心频率（`<= 2,200 MHz`）下若盲目设 `XBAR -800 / SYS -1000`，会撞地板反逼 `NVVDD` 抬升（实测 `1,800 MHz` 从 `680 mV / 46.7 W` 飙升至 `770 mV / 57.7 W`）；请保持降频后的 `XBAR > 885 MHz`、`SYS > 660 MHz`。

### 1.2 预热稳态 A/B 与 `P5 810 MHz` 低功耗能效曲线 (RTX 5060 Ti 8 GB, `615.71.09`)

*每项均为常驻 worker 预热后完整窗口实测；`cnt` 为 NVML 累计能量计数器均值（`ΔmJ / Δt`），`tail` 为稳态尾部瞬时功率均值，频率/电压取自 `CLK_MEASURE_FREQ` / `VOLT_RAILS_GET_STATUS` 硬件实测。*

| 场景 / Preset | 显存 / 核心 / 偏移 | RM 调优 (`xb/sy/vcore`) | 全链路 (内核) | 功耗 `tail` / `cnt` | 能效 (`cnt`) | 实测 `XBAR` / `NVVDD` | 温度 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `eco-k4` (基线) | `7001 / 2745 / +520` | `0 / 0 / 0` | 98.56 (99.03) | 110.77 / 110.88 W | 0.889 TH/W | 2025 MHz / 845 mV | 54 °C |
| **`eco-k4` (`s6144 sw5` 调优)** | `7001 / 2745 / +520` | `-800 / -1000 / -5` | **98.95** (99.30) | **109.60 / 109.34 W** | **0.905 TH/W** | 1215 MHz / 840 mV | 57 °C |
| `eco` (`k6` 基线) | `7001 / 2745 / +520` | `0 / 0 / 0` | 99.23 (99.84) | 113.90 / 113.93 W | 0.871 TH/W | 2032 MHz / 845 mV | 57 °C |
| **`eco` (`k6` 调优)** | `7001 / 2745 / +520` | `-800 / -1000 / -5` | **99.81** (**100.17**) | **111.72 / 111.18 W** | **0.898 TH/W** | 1215 MHz / 840 mV | 58 °C |
| `eco` (`110 TH/s` 上探) | `7001 / 3045 / +490` | `-1000 / -1000 / 0` | 107.11 (110.31) | 161.52 / 162.07 W | 0.661 TH/W | 1688 MHz / 955 mV | 65 °C |
| `eco-810` (`k3` `M=1.06M sw5`) | `810 / 2745 / +480` | `-800 / -1000 / -5` | **97.12** (98.92) | **110.60 / 108.91 W** | **0.892 TH/W** | ~1230 MHz / 850 mV | — |
| `eco-810` (`k3` `M=1.06M +500`) | `810 / 2745 / +500` | `-800 / -1000 / -5` | **97.67** (99.32) | — / 110.19 W | 0.886 TH/W | ~1230 MHz / 845 mV | — |
| `eco-k2` (`M=1.47M sw5`) | `810 / 2745 / +480` | `-800 / -1000 / -10` | **96.54** (97.84) | **109.26 / 108.41 W** | **0.891 TH/W** | 1230 MHz / 845 mV | 46 °C |
| **`eco-l2b` (`23 MB`, `mu=0%`)** | `810 / 2745 / +515` | `-800 / -1000 / -5` | **96.24** (96.55) | **108.81 / 108.52 W** | **0.887 TH/W** | 1214 MHz / **840 mV** | 55 °C |
| `eco-l2b` (边缘压测 `14 s`)* | `810 / 2745 / +530` | `-800 / -1000 / -5` | 95.31 (95.79) | 107.12 / **106.64 W** | 0.894 TH/W | 1192 MHz / 835 mV | 56 °C |
| **`eco-l2b` (低压冠军 `f35%`)** | **`810 / 1845 / +520`** | **`-350 / -550 / -20`** | **64.45** (65.12) | **43.68 / 43.11 W** | **1.495 TH/W** | 885 MHz / **665 mV** | **42 °C** |
| `eco-l2b` (低压复测 `f35%`) | `810 / 1845 / +520` | `-350 / -550 / -20` | 64.51 (65.12) | 43.54 / 43.48 W | **1.484 TH/W** | 885 MHz / 665 mV | 39 °C |
| `eco-l2b` (低功耗 `f35%`) | `810 / 1800 / +530` | `-350 / -550 / -20` | 63.07 (63.54) | 42.76 / 42.47 W | 1.485 TH/W | 885 MHz / 665 mV | 47 °C |
| `eco-k2` (低功耗 `f35%`) | `810 / 1605 / +450` | `0 / 0 / -20` | 53.52 (55.53) | 37.43 / 36.70 W | 1.458 TH/W | 1212 MHz / **650 mV** | 45 °C |
| `eco-l2b` (`P8 405 MHz` 硬件上限) | `405 / 885 / 0` | `0 / 0 / 0` | 29.31 | — / **23.35 W** | 1.255 TH/W | — / 650 mV | 41 °C |

*\*注：`eco-l2b` 在 `+530`（`835 mV`）下为当前样卡稳定边界，长时间高温建议 `+515`（`840 mV`）；`eco-k3 s8192 s3-zb` 纯内核可达 `99.64 TMAC/s`；`P8 405 MHz` 在驱动/固件层锁死 GPC 上限 `885 MHz`。此前 `eco-k4` `s5120` 调优亦实测 `98.63 TH/s @ 108.72 W (0.907 TH/W)`。*

*注：`eco` `110 TH/s` 上探项为 `262,144×49,152×6,144` 短窗 7 题均值（风扇 `75%`、`PL 180 W`）；在 36-SM 单轨 GB206 上受 `P ∝ f·V²` 限制（`3,045 MHz` 需 `955 mV`），`110 TH/s` 约需 `162 W`。*

---

## 2. 实现要点（开发者 / Agent 参考）/ Architecture Notes

- **SM120a 持久宽票核**：12-warp (384 线程) warp-specialized 内核（`setmaxnreg 232/32`、`src/wide_tickets_sm120.cuh`），无 bank 冲突共享内存转置尾声与 10/12 分块内联重叠；`s3` / `s3-zb` 同步支持 `PEARL_B_PREFETCH` TMA `B` 预取（`REG:168 STACK:0`），配合 `PEARL_TILE_SWIZZLE=5`（`g=2`）与 `24 MiB` 行条带使 `P5 810 MHz` 锁显存算力提升至 `97.1–97.7 TH/s`（纯核 `99.64 TMAC/s`）。`s3-zb` 采用旋转 K 循环 + 零 beta 首步消除全部 97 条 `CS2R` 零初始化指令。
- **融合持久化零-DRAM 2D 宏分块 `L2-B` 核 (`src/wide_l2b_sm120.cuh`, `--preset eco-l2b`)**：外层按 `panel_n=6912` 切分列宏面板，`B_panel`（`20.25 MiB`、`st.global.wb` 写回 L2 + `CacheWindow` 驻留）与 3 槽 `A_ring`（`2.25 MiB`）完全驻留 32 MiB L2，空闲 **`warps 10 & 11`** 在寄存器内实时生成 `E_A[row]`、通过 `__constant__ float2 g_arow_a`（`LDC.64`）与写回 `STG.U16` 在线量化 `A` 微条带，跨 CTA 以 128B 对齐 L2 原子 + `nanosleep` 同步（`REG:168 STACK:0 LOCAL:0`）。整卡显存占用仅 **`~23 MB`**（相对 `eco-k4`/`eco-k6` 缩小 109×–156×），DRAM 利用率 **`0%`**，矿池模式按 `~20 TMAC`（`~200 ms`）分段支持 `--stream-hits` 与 `--cancel-file`。
- **64× 压缩低开销承诺 (`src/analytic_fast.cuh`, `src/panel_b.cuh`)**：融合 6 层 Merkle 承诺支持 `K=1024 / 2048 / 3072 / 4096 / 6144 / 8192`（新增 `Leaves=1/3` 奇数叶核与紧凑暂存区，commit 显存缩小 64×，`eco-k3` commit `121 ms → 9 ms`）。
- **256-bit 种子绑定的周期低功耗操作数 (`eco-k6` / `eco-k4` / `eco-k3` / `eco-k2`)**：将每题独立的 32 字节 `plan.seed` 映射为 `A`/`B` 双方 `col 192..447`（`±4`）上的保范数符号翻转，保持 `L2` 范数（`6.125`、`s=19.7148`、`hi=14`）、`peak=122`、累加器锚点与 `A·B` 逐对符号抵消完全不变；新增 `eco-k3`（`K=3,072`, `n_pos=5`, `bulk_end=92`, 证明 `~441 KB`）与 `eco-k2`（`K=2,048`, `n_pos=5`, `bulk_end=64`, 零尾部块, 证明 `~295 KB`）。即使网关或矿池在整块期间持续下发同一个 76 字节 `proposed_header`（无 extranonce），每次尝试仍生成完全独立的 `(H_A, H_B, seed_a, seed_b)` 与票面空间，无需同 header 空转等待，多卡/多矿工也不撞车（`getMiningInfo` 断线自动重连一次，`submitPlainProof` 严格只发一次）。若需传统每元素随机 XOF，仍可选用 `stock-k6` / `testnet2`。
- **纯 CPU `.cut` 检查点开叶**：`testnet2` 与全部 `16×96` 预设在 `mine` / `pool` 模式下默认开启 `PEARL_PROOF_CHECKPOINTS=1`（可设 `0` 关闭），生成 `PlainProofV4`（`0.56–0.84 MiB`，上限 `4 MiB`）仅需 **`23–40 ms`** 且零显存占用。
- **轻量 Stratum V4 矿池客户端 (`stratum_miner.py`)**：纯 Python 标准库实现（`fp8miner.py pool`，`TCP_NODELAY` + `SO_KEEPALIVE`），支持 `stratum+tcp://` / `stratum+ssl://`、`mining.set_target` 及 `--proxy`（`http://`、`socks5://`、`socks5h://`），按矿池下发 `target` / `share_bits` 筛票（保持 76 字节区块头原样不改）。在 `.cut` 纯 CPU 检查点模式下自动启用 `--stream-hits` + `--cancel-file`：GPU 侧通过双槽 `cudaEventBlockingSync` + 非阻塞 `copy_stream` + pinned host 缓冲零气泡流水线逐条带（`3,584`/`5,120` 行）吐出候选票并懒发布 `roots.bin.cut`，后台线程立即纯 CPU 开叶并 `gzip` 压缩提交（`eco-k6` / `eco-k4` 证明 `~878 KB -> ~8.3 KB` / `~586 KB -> ~6.9 KB`，可用 `--no-gzip` 关闭），GPU 不停顿且命中/中断后 VRAM 缓冲池保持常驻；仅在高度或 `prev_hash` 切换（或断线 / `code 21` / 达到 `--max-shares`）时写入取消文件即时中断，同高度 `job_id` 刷新不中断不丢单；断线指数退避重连且不重发未确认提交。
- **静态运行库构建**：`build.sh` 支持 `PEARL_STATIC_CXX=1` 静态链接 `libstdc++` / `libgcc`（CUDA Runtime 默认静态链接）。

### 内核资源占用 / `cuobjdump` (`w=96`)

| 内核 / Kernel | 寄存器 / REG | 栈 / STACK | 共享内存 / Static SMEM | `STL` / `LDL` | `CS2R` | `QMMA.SF` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `s3` (`scan_wide_tickets_s3_ovl10`) | 168 | 0 | 2,048 B | 0 / 0 | 97 | 480 |
| `s3-zb` (`scan_wide_tickets_s3_zb_ovl10`) | 168 | 0 | 2,048 B | 0 / 0 | 0 | 576 |
| `s2` (`scan_wide_tickets_s2_smem_ep`) | 168 | 0 | 2,048 B | 0 / 0 | 97 | 296 |
| `l2b-s3-zb` (`scan_wide_l2b_s3_zb`) | 168 | 0 | 2,048 B | 0 / 0 | 0 | 577 |

### 离线官方 V4 证明核验 / Offline Proof Verification (`11956cb`)

全部 9 份 `.cut` 纯 CPU `PlainProofV4`（含 `eco-l2b` 40 宏面板最末 tile）均通过固定提交 [`11956cb9`](https://github.com/pearl-research-labs/pearl/commit/11956cb9c42a1b22ba6301a724b6dace9a1384fd) 官方 CPU 验证器离线验收，`9/9` 单比特篡改负控被拒收（未向公共网络提交）。

| 用例 / Case | 票索引 / Tile | 证明大小 / Bytes | CPU 开叶耗时 / ms | 官方验证 / Accepted | 1-bit 篡改拒收 / Neg Rejected |
| --- | ---: | ---: | ---: | :---: | :---: |
| `eco_s3_k6` | 1,213 | 877,497 | 32.1 | Yes | Yes |
| `speed_s3zb_k6` | 1,781 | 877,625 | 28.5 | Yes | Yes |
| `ecok4_s2_k4` | 15,915 | 586,041 | 23.2 | Yes | Yes |
| `eco_k3` (`hi=14`, `s3-zb`) | 29,580 | 440,633 | — | Yes | Yes |
| `eco_k2` (`hi=14`, `s2`) | 27,665 | 294,777 | — | Yes | Yes |
| `l2b_k3_40p` (`131072×276480×3072`, 40 面板) | 23,475,437 | 440,761 | — | Yes | Yes |
| `l2b_k6_40p` (`131072×138240×6144`, 40 面板) | 11,389,004 | 877,753 | — | Yes | Yes |
| `stock_s3_k6` | 6,145 | 877,561 | 39.0 | Yes | Yes |
| `legacy_stock_w32` | 730 | 1,000,889 | 40.2 | Yes | Yes |
