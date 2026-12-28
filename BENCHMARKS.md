# Cyberminer v0.9.9 技术说明与实测 / Technical Notes & Measurements

*本文件面向开发者、复测者与 Agent，集中记录编译安装、矿池 / Solo 启动命令、免 root 硬件遥测、完整参数、测量口径、内核实现细节与证明验收；概览见根目录 [`README.md`](README.md)。*

*Quick start, non-root hardware telemetry, detailed specs, test conditions, kernel architecture notes, and proof verification receipts. For the short overview, see [`README.md`](README.md).* [结构化数据 / JSON](benchmarks.json)

---

## 0. 快速开始 / Quick Start (RTX 5060 Ti 8 GB, Linux x86_64 / WSL2)

也可直接从 [Releases](https://github.com/CyberHighPing/Cyberminer/releases) 下载静态链接预编译包（`glibc 2.38+`，零 `libstdc++` / `libgcc` 运行时依赖，`pool` 模式支持零第三方依赖 `python3 -S -B` 运行）。源码编译需 Python 3.11+、CUDA Toolkit 13.0、CUTLASS 4.4.2、g++ (C++17 + OpenMP)、binutils、OpenSSL 3 开发包：

```sh
export CUTLASS_ROOT="$PWD/../cutlass"
export CUDA_VISIBLE_DEVICES=0
python3 -m venv .venv && . .venv/bin/activate
python3 -m pip install -r requirements.txt
PEARL_STATIC_CXX=1 bash build.sh

# 免 root 实时硬件遥测预检 / Non-root hardware telemetry snapshot
python3 -B fp8miner.py telemetry

# 自检 & 测速 / Smoke test & benchmark (12-warp 192 或 8-warp 低功耗 224)
python3 -B fp8miner.py bench --preset eco-l2b-k2 --quick
python3 -B fp8miner.py bench --preset eco-l2b-k2-224 --quick
python3 -B fp8miner.py bench --preset eco-l2b-k2 --jobs 2
```

**矿池挖矿 / Stratum V4 Pool**（默认启用 strip 级流式边扫边交、换块即时中断、`gzip` 证明压缩 ~100×，无需本地 `pearl_mining` 扩展；支持 `stratum+tcp://`、`stratum+ssl://` 与可选 `--proxy`）：

```sh
python3 -B fp8miner.py pool --preset eco-l2b-k2 \
  --url stratum+tcp://<pool-host>:<port> \
  --wallet <YOUR_ADDRESS> --worker rig1 --pass x
```

*需要更低板耗与更凉显存/核心（同频省 `-6.6 ~ -7.1 W`）可选 `--preset eco-l2b-k2-224` 或 `eco-l2b-224`；需要更短单题周期可选 `--preset testnet2-eco`（`131,072×147,456×6,144`，单题 `~1.20 s`，`98.8 TH/s`）；`eco` / `speed` / `eco-k4` / `eco-l2b*` 全尺寸预设在 `pool` 模式下默认采用双槽流水线流式吐票（`--stream-hits` + `--cancel-file`），每完成一个行条带/宏面板即异步纯 CPU 开叶提交，换块时在 `~1–2` 个条带内中断并保留 VRAM 缓冲池常驻。*

**Solo / Pool 本地网关 (`pearl-gateway`)**（支持 Unix socket 或严格本机回环 TCP `127.0.0.1:PORT` / `[::1]:PORT`，自动兼容 Solo 与 Pool 模式多份额提交、`nbits_override` 份额级验证、`-32000` stale/队列满非致命续挖、`0.1 s` 轮询切块与 `incrementInnerHashCounter` 算力上报）：

```sh
python3 -B fp8miner.py mine --preset eco-l2b-k2 \
  --socket "$PEARL_GATEWAY_SOCKET" --native-dir "$PEARL_NATIVE_DIR" --work-dir runs
# 或本机回环 TCP（例如 pearl-gateway 监听 127.0.0.1:8765）
python3 -B fp8miner.py mine --preset eco-l2b-k2 \
  --socket 127.0.0.1:8765 --native-dir "$PEARL_NATIVE_DIR" --work-dir runs
```

### 0.1 免 root 实时硬件遥测 (`gpu_telemetry.py`)

`bench` / `pool` / `mine` 默认在 stderr 状态栏追加实时硬件指标（可用 `--no-telemetry` 关闭，`--no-status` 隐藏整行），**全程无需 `root` 权限**，仅通过只读系统接口绑定到当前可见单卡：

```text
Cyberminer | scan complete | last scan 92.02 TH/s | session avg 92.02 TH/s | scans 2 | elapsed 52.7s | 89.3W 1.03 TH/W | gpu 44C mem 34C | fan 35% | 2580/810MHz P5 | 825mV
```

- **三源只读数据融合**：
  1. **NVML (`libnvidia-ml.so.1` / `nvml.dll`)**：实时板耗 `power_w`、核心温度、风扇转速 `fan_pct`、SM / 显存频率、`P-State`、VRAM 占用与硬件/温控节流标志（`sw_power_cap`、`hw_thermal` 等）；
  2. **Linux NVAPI (`libnvidia-api.so.1`, 非 root)**：通过 `NvAPI_GPU_ThermChannelGetInfo` v2 动态识别当前卡的传感通道并调用 `NvAPI_GPU_ThermalGetSensors` 读取 **GDDR7/GDDR6X 显存结温 (`mem_temp_c`)**、0.01 °C 精度核心温度与热点温度（自动过滤 Blackwell 固件屏蔽的 `255 °C / 0xFF00` 哨兵值为 `null`）；
  3. **Linux RM 只读 ioctl (`/dev/nvidiactl`, 非 root)**：通过 `_VOLT_RAILS_GET_STATUS` 读取实时核心电压 `vcore_mv` / `vcore_sensed_mv` / `vcore_vmin_mv`，在 `fp8miner.py telemetry` 与 `fp8miner.py oc-status` 中同时输出实测 `xbar_mhz` 与 `sys_mhz`。
- **优雅降级**：在 Windows 或未安装 `libnvidia-api.so.1` / 非 R610+ 驱动的环境下，不可用字段静默回退为 `null` 并在状态栏省略，绝不阻塞挖矿。

---

## 1. RTX 5060 Ti 8 GB 连续热烤机与全档位能效演进 / Thermal Soak & Efficiency Frontier

每次稠密乘加计一次；全链路速率 = `sum(M * N * K) / total_wall_s / 1e12`（含输入生成、承诺、GEMM、折叠与筛票；开叶与提交另计）。功耗口径以 NVML 累计能量计数器 `ΔmJ / Δt`（`cnt`）与稳态尾部瞬时功率均值（`tail`）双轨记录；商业矿池长期接受算力尚未实测。

早期 `P3 7,001 MHz` 连续热烤机基线（单张 RTX 5060 Ti 8 GB，功耗上限 **180 W**，固定风扇 **52%**，全程 **0 个新增 Xid**，SHA-256 位精确核验 **`11/11`** 通过）：

| 预设 / Preset | M × N × K (票形 / Tile) | 操作数 / 核 | 实钟 / 偏移 (MHz) | 连续题数 / 总耗时 | 全链路 / Full scan | 内核 / Kernel (% peak) | 板耗 TBP (tail15) | 能效 / Peak °C |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `eco` | 1,024,000 × 589,824 × 6,144 (`16×96`) | `eco-k6` / `s3` | 2,745 / +520 | 10 / 371.0 s | **100.0248 TH/s** | 100.2167 TMAC/s (99.04%) | **114.23 W** (114.68 W) | **0.876 TH/W** · 61 °C |
| `speed` | 1,024,000 × 589,824 × 6,144 (`16×96`) | `eco-k6` / `s3-zb` | 2,760 / +520 | 5 / 183.8 s | **100.9663 TH/s** | 101.1626 TMAC/s (99.43%) | 117.08 W (117.57 W) | 0.862 TH/W · 62 °C |
| `eco-k4` | 1,536,000 × 589,824 × 4,096 (`16×96`) | `eco-k4` / `s2` | 2,760 / +515 | 2 / 74.2 s | 100.0820 TH/s | 100.2529 TMAC/s (98.53%) | 115.34 W (115.74 W) | 0.868 TH/W · 62 °C |
| `testnet2-eco` | 131,072 × 147,456 × 6,144 (`16×96`) | `eco-k6` / `s3` | 2,760 / +515 | 4 / 4.805 s | 98.8435 TH/s | — | — | — |
| `stock-k6` | 1,024,000 × 589,824 × 6,144 (`16×96`) | `stock` / `s3` | — | — | 随机 XOF | 复用 `s3` | — | — |

- `vllm/`（NVIDIA GB10 `sm_121`）完整指标、架构说明与 ZK-STARK 证明验收见 [`vllm/README.md`](vllm/README.md)。

### 1.1 可选 Linux NVIDIA RM 底层调优 (`--eco-level` / `[overclock]`, `oc_ctrl.py`)

默认**完全不改**频率与电压。支持驱动分支感知内置省电档 `--eco-level`（`0/off`, `1/mild`, `2/sweet`, `3/deep`, `4/crown`, `5/extreme`；`R615` 全功能、`R610/R620` 自动保守降级至 `1/mild`、`R580/R595` 自动阻断防 hang），可选 `--apply-clocks` 联动 NVML 锁频与 VF 偏置（内置高锁频 PMU Vmin 硬围栏，退出或 `SIGINT`/`SIGTERM` 按安全逆序自动逐字节还原）；支持只读诊断 `python3 -B fp8miner.py oc-status`：

| `--eco-level` | 推荐预设 | `XBAR` / `SYS` / `SYS.r0` | `vcore` | `--apply-clocks` 目标 | 适用场景 (`v0.9.8` 实卡稳态) |
| --- | --- | --- | ---: | --- | --- |
| `1` / `mild` | `eco-l2b-k2` | `-600 / -600 / 0` | `0 mV` | `810 / 2,520 / +500` | 跨驱动通用安全档（R610/R615/R620） |
| `2` / `sweet` | `eco-l2b-k2` | `-870 / -1000 / +40 mV` | `0 mV` | `810 / 2,745 / +510` | 24/7 零降压甜点档（`98.18 TH/s @ 100.45 W`；选 `eco-l2b-k2-224` 仅 `93.31 W`） |
| `3` / `deep` | `eco-l2b-k2` | `-800 / -1000 / +25 mV` | `-2.5 mV` | `810 / 2,580 / +555` | 加固 `<90 W` 温态稳健档（`825 mV`, **`92.02 TH/s @ 89.26 W = 1.0309 TH/W`**, 0 Xid；选 `eco-l2b-k2-224` 仅 `82.70 W`） |
| `4` / `crown` | `eco-l2b` | `-295 / -495 / 0` | `-20.0 mV` | `810 / 1,740 / +675` | `650 mV` 0-RPM 静音能效皇冠（**`62.16 TH/s @ 37.41 W = 1.6615 TH/W`**, `40 °C / 40 °C mem`） |
| `5` / `extreme` | `eco-l2b` | `-295 / -495 / 0` | `-25.0 mV` | `810 / 1,725 / +660` | `645 mV` 0-RPM 深降压档（仅限体质佳样本） |

> **单轨 GB206 (RTX 5060 Ti, 驱动 `615.71.09`) 关键实测物理规律：**
> 1. **`256×192` (12-Warp) vs `256×224` (8-Warp) 架构分工**：
>    - **`256×192` (`eco-l2b`, `eco-l2b-k2`)**：12-warp 角色特化（`232+40` 寄存器）全链路掩盖 `prep_a` / TMA / fold / hash，达成 `kpg = 35.81–36.08`，在 **`650 mV` `crown`**（静态底座 `~15 W` 占比高，高 `kpg` 优势决定 `1.6615 TH/W`）与 **最高算力 `sweet` (`98.2–100.7 TH/s`)** 保持统治；
>    - **`256×224` (`eco-l2b-224`, `eco-l2b-k2-224`)**：纯 8-warp `REG:255`（`69.2%–70.1% Rb.reuse`）、`-8.16%` TMA 字节/MAC，且允许大幅压低 `XBAR`（`~995–1,060 MHz` vs `1,140 MHz`）与 `SYS`（`~735–790 MHz` vs `810 MHz`），在 `2,580–2,745 MHz` 区间同频同压直降 **`-6.6 ~ -7.1 W`** 板耗（`82.3–84.5 W` @ `2,580 MHz`，`93.3 W` @ `2,745 MHz vc=0`），适合对功率墙、散热或供电裕度敏感的多卡矿机。
> 2. **温态电压悬崖与 `deep` 加固**：`v0.9.7` 的 `2,580/+585 vc=-5.0 mV`（实测 `Vcore = 815 mV`）在短测或低温下可通过，但温态 `41–45 °C` 连续多题会触碰弱 SM 电压悬崖；回退 `+10 mV` 至 **`2,580/+555 vc=-2.5 mV`（`825 mV`）** 或 `2,580/+560 vc=0.0 mV`（`830 mV`）后，12-warp `192` 与 8-warp `224` 全量 2-Job 温态测试均实现 **0 新增 Xid**。
> 3. **零卡顿 Uncore 地板与 P5 硬下限**：`192` 核在 `>= 790 mV` 下需 `XBAR >= 1,130 MHz`、`SYS >= 805 MHz` 避免 TMA 掉速；`224` 核因更低 L2 带宽密度可在 `XBAR ~1,000 MHz`、`SYS ~735 MHz` 零掉速运行。P5 三域硬下限为 `XBAR >= 885 MHz`、`SYS >= 660 MHz`、`AUX20 >= ~595 MHz`，低频区（`<= 2,265 MHz`）严禁过度压低或叠加 `SYS.r0 > 0`，否则触发地板反逼 `NVVDD` 抬升。
> 4. **32 MiB L2 工作集几何律**：`192` 核 `K=3840` 在 `gm=3, swz=3` 占 `30.94 MiB <= 32 MiB`；`224` 核在 `gm=6` 下 `B(19.69/21.00 MiB) + A(5.62/3.00 MiB) + 2*fold(1.125 MiB) = 25.1–26.4 MiB << 32 MiB`，彻底消除 `gm=12` 的非持久 L2 驱逐，端到端 `kpg` 跃升 `+50%` 以上。

### 1.2 `v0.9.8` 实卡 2-Job 稳态复测 (`615.71.09`, 12-Warp `192` vs 8-Warp `224`)

*每项均为单张 RTX 5060 Ti 8 GB 常驻 worker 预热后完整全尺寸 2-Job 稳态复测（NVML 能量计数器 `ΔmJ/Δt` 为 `cnt`，稳态尾部瞬时功率均值为 `tail`；温度 `T_gpu / T_mem`、核心电压 `Vcore` 与 `XBAR / SYS` 实测频率均由 `v0.9.8` 内置非 root `gpu_telemetry.py` 实时采集；所有点位 **0 新增 Xid**）。*

| 档位 / Tier | 配置 (`MCLK / GPC / Off / vc`, `XB / SY`) | 预设 & 核形 (`gm / swz`) | 全链路 (内核, `kpg`) | `cnt` / `tail` 功耗 | 能效 (`cnt` / `tail`) | 核温 / 显存温 · `Vcore` · `XB/SY` |
| --- | --- | --- | ---: | ---: | ---: | --- |
| **650 mV 0-RPM 总冠军 (`crown`)** | `810 / 1,740 / +675 / -20`, `-295 / -495` (`f=0%`) | `eco-l2b` `192` (`3 / 3`) | **62.16** (`35.81`) | **37.41 / 37.48 W** | **1.6615 / 1.6584** | `40 / 40 °C` · `650 mV` |
| **650 mV 0-RPM 超宽对比 (`224`)** | `810 / 1,740 / +675 / -20`, `-295 / -495` (`f=0%`) | `eco-l2b-224` `224` (`6 / 4`) | **57.34** | **35.88 / 36.13 W** | **1.5980 / 1.5870** | `40 / 38 °C` · `650 mV` (`-1.53 W`) |
| **Deep 稳态同场：`192` (`K=2048`)** | `810 / 2,580 / +555 / -2.5`, `-800 / -1000/+25` | `eco-l2b-k2` `192` (`3 / 4`) | **92.02** (92.03, `35.99`) | **89.26 / 89.18 W** | **1.0309 / 1.0318** | `44 / 34 °C` · `825 mV` · `1140 / 809` |
| **Deep 稳态同场：`224` (`K=2048`)** | `810 / 2,580 / +555 / -2.5`, `-940 / -1000/+40` | `eco-l2b-k2-224` `224` (`6 / 4`) | **84.90** (85.06, `33.36`) | **82.70 / 83.00 W** | **1.0265 / 1.0228** | `44 / 34 °C` · `830 mV` · `998 / 736` (`-6.56 W`) |
| **Deep 稳态同场：`224` (`K=3840`)** | `810 / 2,580 / +555 / -2.5`, `-940 / -1000/+40` | `eco-l2b-224` `224` (`6 / 4`) | **83.83** (83.95, `32.92`) | **82.27 / 82.40 W** | **1.0190 / 1.0173** | `45 / 36 °C` · `825 mV` · `996 / 733` (`-6.99 W`) |
| **Deep `vc=0` 零降压：`192` (`K=2048`)** | `810 / 2,580 / +560 / 0`, `-800 / -1000/+25` | `eco-l2b-k2` `192` (`3 / 4`) | **92.67** (`36.08`) | **91.11 / 91.03 W** | **1.0172 / 1.0180** | `45 / 35 °C` · `830 mV` · `1162 / 833` |
| **Deep `vc=0` 零降压：`224` (`K=2048`)** | `810 / 2,580 / +560 / 0`, `-940 / -1000/+40` | `eco-l2b-k2-224` `224` (`6 / 4`) | **85.53** (85.67, `33.31`) | **84.49 / 84.70 W** | **1.0123 / 1.0097** | `46 / 36 °C` · `830 mV` · `1019 / 793` (`-6.62 W`) |
| **Sweet `vc=0` 主力：`192` (`K=2048`)** | `810 / 2,745 / +510 / 0`, `-870 / -1000/+40` | `eco-l2b-k2` `192` (`3 / 4`) | **98.18** (`35.93`) | **100.45 / 100.64 W** | **0.9774 / 0.9756** | `49 / 36 °C` · `845 mV` |
| **Sweet `vc=0` 低功耗：`224` (`K=2048`)** | `810 / 2,745 / +510 / 0`, `-960 / -1000/+55` | `eco-l2b-k2-224` `224` (`6 / 4`) | **90.36** (90.50, `33.15`) | **93.31 / 93.58 W** | **0.9684 / 0.9656** | `48 / 36 °C` · `845 mV` · `1058 / 786` (`-7.14 W`) |
| **100+ TH/s (`vc=-5`, v0.9.7 复核)** | `810 / 2,790 / +505 / -5`, `-910 / -1000/+50` | `eco-l2b-k2` `192` (`3 / 4`) | **100.14** (100.27) | **105.10 / 105.26 W** | **0.9528 / 0.9514** | `51 °C` (`2,805/+510`: `100.67 @ 105.68 W`) |
| **100+ TH/s (`vc=0`, v0.9.7 复核)** | `810 / 2,790 / +495 / 0`, `-900 / -1000/+50` | `eco-l2b-k2` `192` (`3 / 4`) | **100.19** (100.32) | **107.57 / 107.42 W** | **0.9314 / 0.9327** | `53 °C` |
| **超小证明 `K=1536` / `K=1024`** | `810 / 2,760 / +520` | `eco-l2b-k15` / `k1` | **97.14 / 96.35** | **101.91 / 102.50 W** | **0.9532 / 0.9399** | 证明 `222,489 B` / `149,177 B` |
| **P3 7,001 MHz 满速 (`eco-k4`)** | `7,001 / 2,745 / +520` | `eco-k4` `k40-r133-e19` | **97.54** | **100.17 / 101.06 W** | **0.9737** | 证明 `585,977 B` |

#### SM120a 硬件微架构功耗瀑布（`2,737 MHz / 845 mV`, `P5 810 MHz`, `tail` 稳态功耗）

| 层级 / Stage | 隔离基准核 | 算力 (`TMAC/s`) | 稳态功耗 (`tail`) | 增量功耗 | 占比 |
| --- | --- | ---: | ---: | ---: | ---: |
| 1. 纯 Tensor Core `QMMA.SF` + RF + 静态底座 | `W0_RF_only` | 101.85 | **61.08 W** | 61.08 W | 59.0% |
| 2. + SMEM `LDS.128` 读带宽 | `W1_LDS128_Bsh` | 100.84 | **69.60 W** | **+8.52 W** | 8.2% |
| 3. + **TMA + L2 Cache 数据搬运** | `W6_TMA_L2_Bsh` | 98.52 | **97.68 W** | **+28.08 W** | **27.1%** |
| 4. + Epilogue / BLAKE3 / 在线 `A` 量化 | `SW0` 完整 `L2-B` | 98.30 | **103.45 W** | **+5.77 W** | 5.6% |

*SM120a (GB206) 硬件边界与操作数实证结论：(1) 单 SM `65,536` 寄存器允许 12-warp `256×192`（满流水掩盖，`kpg=36.0`）与纯 8-warp `256×224`（`REG:255`, `-8.16%` TMA 流量、更低 Uncore 功耗）；(2) `QMMA.SF` 硬件编码仅合法支持 bit 59 (`Rb.reuse`)；(3) 消费级 GB206 跨 SM DSMEM 带宽仅 `~4.5–5 GB/s/SM`（算力反降至 `23.8–34.8 TMAC/s`）；(4) 全局线性规划证明 Pearl `v1.6.3` 单位缩放规则下 `rowHD >= 2.6381`，纯匀质 `k32` 块 + 高 `e19%`（`k20-BLK148-AP` / `k38-saw5-b4-revP3`）消除 `span32` 扩张多耗并构成实卡帕累托前沿。*

---

## 2. 实现要点（开发者 / Agent 参考）/ Architecture Notes

- **12-Warp `256×192` L2-B 持久核 (`src/wide_l2b_sm120.cuh`, `src/wide_tickets_sm120.cuh`, `src/wide_lds128_sm120.cuh`, `REG:168 STACK:0 LOCAL:0`)**：`B_panel` 与 `A_ring` 驻留 32 MiB L2（硬件实测 `MAX_PERSISTING_L2_CACHE_SIZE = 20.00 MiB`）；全寄存器 `m[16]` 早退 1T-BLAKE3（`-85.7%` SMEM 读）、4-byte SWAR `finish_quad_e` 在线 `A` 准备（`-27%` WG2 指令）、无气泡重叠尾声、`mbarrier.try_wait`（10 ms 休眠）+ `UR` 屏障地址，以及 `gm=3, swz=3..4` 调度。
- **8-Warp `256×224` (`16×112`) 三阶段流水线引擎 (`src/wide_l2b_w8_224_sm120.cuh`, `src/direct_main.cuh`)**：
  1. `prep_a_strip_w8_lds128<CachedEa>`：`rg`-outer 布局、`__launch_bounds__(256, 4)`、`144 CTAs` 满占用（`REG:62–64 STACK:0 LOCAL:0`, `STL=0 LDL=0`），条带准备仅 `0.010–0.017 ms`；
  2. `scan_wide_l2b_w8_224<S, KSteps>`：纯 8-warp `REG:255`、预计算 `s_tma_a[32]/s_tma_b[32]/s_fold_base[32]` 消除主循环全部 `__syncthreads()`、4×4 蝶形跨通道 `w8_fold_16x112_to_global`（`SHFL` 从 `897` 降至 `225`，`st.global.wb.u32` 保热 L2，折叠额外开销仅 `+0.97%–1.01%`），`QMMA.Rb.reuse` 高达 **`69.2%–70.1%`**；
  3. `hash_16x112_strip`：`128` 线程 `4×uint4` (`LDG.128`) 合并读取（`REG:48 STACK:0`），借助 ping-pong 双缓冲 `fold_buf[2]` 在独立 `cudaStreamNonBlocking` `hash_stream` 上与下一条带 `prep_a` 异步重叠，哈希与收尾净开销压至 **`0.004 ms`**。
- **原生合法 SASS 静态补丁 (`patch_sass.py`, `build.sh`)**：16 指令前瞻 `QMMA.SF` `Rb.reuse`（bit 59）+ CUTLASS 校验 `SPAN_FIX` 泛化 stall 转移；发货二进制锁定 `BRA=0`、`SASS_BAD=0` 零异常策略。
- **纯匀质 `k32` 块零符号翻转操作数 (`src/job_generator.cuh`, `native_job.py`)**：`k20-BLK148-AP`（`case 309`, `pat=54`, 100% ALLPOS, `77% e19`, `18.2σ`）与 `k38-saw5-b4-revP3`（`case 253`, `pat=44`, `93.8% e19`, `11.1σ`）经 21 模式 × 3 种子 × A/B 共 `126/126` C++/Python 逐字节一致，且 `L2`/`peak`/`c4` 跨全部 $2^{256}$ 种子严格不变。
- **纯 CPU `.cut` 检查点开叶 & 轻量 Stratum V4 客户端 (`stratum_miner.py`)**：`pool` / `mine` 默认启用 `PEARL_PROOF_CHECKPOINTS=1`，`pearl-fp8-open` 仅耗时 **`16–24 ms`** 且峰值显存 **`0 B`**；`build.sh` 支持 `PEARL_STATIC_CXX=1` 静态链接 `libstdc++` / `libgcc` 并剥离构建路径与调试符号。

- **SM120a v0.9.9 底层指令与流水线升级**：
  - **零膨胀 BLAKE3 `LEA.HI` + 并行 `PRMT` 融合 (`src/ticket_filter.cuh`, `src/job_generator.cuh`)**：在保持 12 指令/G 严格零指令膨胀的前提下，将 `rotr16`/`rotr8` 融合为并行 `LEA.HI` + `PRMT`（`scan_wide_l2b_s2_zb_lds128` 实测 `-16` 条指令、`REG:168 STACK:0`）；
  - **高速噪声生成与原生 `PRMT` 规约 (`src/noise_math.cuh`, `src/prep_inputs.cuh`, `src/finite_mix.cuh`)**：`dp4a` + `sqrt.approx` + `bf16x2` + `cvt.rn.satfinite.e4m3x2.f32` 将 `pearl_noise::generate_kernel` 寄存器占用从 `79` 降至 **`38`（2× 占用率，`STACK:0`）**，并以原生 `prmt` + `max/min.s16x2` 取代软件模拟 `__vabs4`/`__vmaxu4`；
  - **可选 Blackwell PDL (`PEARL_W8_PDL`, `src/wide_l2b_w8_224_sm120.cuh`)**：支持 `griddepcontrol.wait` (`ACQBULK`) / `griddepcontrol.launch_dependents` (`PREEXIT`) 流水重叠；实卡配对 A-B 显示 `PDL=0` 在全部三档能效 (`TH/W`) 略胜（`-0.10 ~ -0.21 W`），故默认关闭以保能效，`PEARL_W8_PDL=1` 可按需开启（`+0.01 ~ +0.11 TH/s`）；
  - **安全逆序退场 (`oc_ctrl.py`)**：退出还原时强制先清零 NVML VF 偏置再恢复 RM 时钟/电压域，且在解锁核心频率后不再向未锁频 GPU 重加高正 VF 偏置，消除退场瞬间高偏置叠加风险。

### 内核资源占用 / `cuobjdump` (`v0.9.9`, `BRA=0`, `SASS_BAD=0`)

| 内核 / Kernel | 寄存器 / REG | 栈 / STACK | Static SMEM | `LOCAL` | `QMMA.SF` | `Rb.reuse` | `STL / LDL` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `scan_wide_l2b_w8_224<2, {32,48,60}, PDL>` (`256×224`, `16×112`) | **255** | 8 | 2,048 B | **0** | 896 | **628 (70.1%)** | `2 / 6` (`STL64=0`) |
| `scan_wide_l2b_w8_224<3, {48,60}, PDL>` (`256×224`, `16×112`) | **255** | 8 | 2,048 B | **0** | 1,344 | **929 (69.1%)** | `5 / 18` (`STL64=0`) |
| `prep_a_strip_w8_lds128<0/1, PDL>` (`256×224` Stage 1) | **64 / 63** | **0** | 1,024 B | **0** | — | — | **`0 / 0`** |
| `hash_16x112_strip` (`256×224` Stage 3, `4×uint4`) | **48** | **0** | 1,024 B | **0** | — | — | **`0 / 0`** |
| `scan_wide_l2b_s2_zb_lds128<96, 1, 2>` (`256×192`, `16×96`) | **168** | **0** | 2,048 B | **0** | 576 | 315 (54.7%) | **`0 / 0`** |
| `pearl_noise::generate_kernel` (噪声核, `v0.9.8: 79 REG`) | **38** | **0** | 1,024 B | **0** | — | — | **`0 / 0`** |

### `v0.9.9` 实卡逐比特差分与配对 A-B 验收（RTX 5060 Ti 8 GB, `615.71.09`, 0 新增 Xid）

- **全路径逐比特差分 (`v0.9.9` vs `v0.9.8`)**: `9/9` 扫描路径（`eco-l2b-k2-224` `PDL=1/0/CachedEa=0`、`eco-l2b-224` `PDL=1/0`、`eco-l2b-k2` `default/CachedEa=0`、`eco-l2b`、`stock-k6` 原生 `PRMT`）全部 `roots` 与 `hits`（含 `tile`/`fold`/`digest`）逐比特一致；`pearl-fp8-open` 实卡打开 `16×112`（`336,441 B`）与 `16×96`（`294,521 B`）证明与 `v0.9.8` 逐字节完全一致。
- **配对 2-Job 稳态实测摘要**（同机同卡三档 `--eco-level crown/deep/sweet --apply-clocks`，`0` 新增 Xid）：
  - `deep` (`2,580/+555 vc=-2.5`): `eco-l2b-k2` **`92.09 TH/s @ 90.82 / 90.52 W (1.0140 TH/W)`**（较同场 `v0.9.8` 省 `-1.47 W`）；`eco-l2b-k2-224` `PDL=0` **`85.10 TH/s @ 83.07 W (1.0245 TH/W)`**（`PDL=1`: `85.13 TH/s @ 83.17 W`）。
  - `sweet` (`2,745/+510 vc=0`): `eco-l2b-k2` **`98.34 TH/s @ 101.59 W`**（同场 `v0.9.8`: `98.23 TH/s @ 101.14 W`）；`eco-l2b-k2-224` `PDL=0` **`90.48 TH/s @ 93.86 W (0.9639 TH/W)`**（`PDL=1`: `90.59 TH/s @ 94.07 W`）。
  - `crown` (`1,740/+675 vc=-20`, 0-RPM): `eco-l2b` `62.02 TH/s @ 37.59 W (1.6497 TH/W)`；`eco-l2b-224` `PDL=0` `57.46 TH/s @ 36.17 W (1.5889 TH/W)`（`PDL=1`: `57.47 TH/s @ 36.31 W`）。

### 端到端真卡扫描 + 离线证明核验 / End-to-End GPU Proof Verification

`v0.9.8` 发货静态稳定版 `BRA=0` 二进制（`pearl-fp8-scan` + `pearl-fp8-open`）在 RTX 5060 Ti 实卡扫描（`PEARL_PROOF_CHECKPOINTS=1`，`peak_explicit_gpu_bytes=0`）并经独立四树 BLAKE3 内部树压缩多证明重建、CPU `b200_mm` FP8 GEMM 折叠重算与三位置（leaf / root / sibling）1-bit 篡改负控验收（全数通过、`9/9` + `6/6` 篡改拒收）：

| 用例 / Case (`v0.9.8` 静态发货二进制) | 票形 / 路径 | 票索引 / Hits | 证明大小 / Bytes | CPU 开叶 / ms | 四树 BLAKE3 Merkle + CPU 折叠 | 1-bit 篡改拒收 |
| --- | --- | ---: | ---: | ---: | :---: | :---: |
| `eco-l2b-224` (`k38-saw5-b4-revP3`, `s3-zb, gm=6`) | `16×112` (`w8_224`) | `tile 36,452` (62 hits) | **628,025** | **23.83** | Yes | Yes (3/3) |
| `eco-l2b-224` (`k38-saw5-b4-revP3`, `s2-zb, gm=6`) | `16×112` (`w8_224`) | `tile 36,452` (62 hits) | **628,025** | **23.68** | Yes | Yes (3/3) |
| `eco-l2b-k2-224` (`k20-BLK148-AP`, `s2-zb, gm=6`) | `16×112` (`w8_224`) | `tile 72,110` (52 hits) | **336,505** | **16.46** | Yes | Yes (3/3) |
| `eco-l2b-k2` (`k20-BLK148-AP`, `gm=3, swz=4`) *(v0.9.7 沿用核)* | `16×96` (`l2b_192`) | `tile 5,000` (33 hits) | **294,649** | **16.49** | Yes | Yes (3/3) |
| `eco-l2b` (`k38-saw5-b4-revP3`, `gm=3, swz=3`) *(v0.9.7 沿用核)* | `16×96` (`l2b_192`) | `tile 9,160` (10 hits) | **549,833** | **22.60** | Yes | Yes (3/3) |

*历史 `11956cb9` 官方 CPU 验证器全套 9 份离线 `PlainProofV4`（`eco`, `speed`, `eco-k4`, `eco-k3`, `eco-k2`, `l2b_k3_40p`, `l2b_k6_40p`, `stock_s3_k6`, `legacy_stock_w32`）均保留兼容并通过 `9/9` 验证与负控拒收。*
