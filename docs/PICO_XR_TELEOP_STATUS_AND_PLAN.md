# PICO 4 Ultra 遥操作 Isaac Sim 4.2 —— 现状与实施计划

> 记录日期：2026-12-04
> 目标：在**不升级现有 Isaac Sim 4.2 / Isaac Lab 1.2 环境**的前提下，用 PICO 4 Ultra 遥操作
> `Humanoid-Copy-Stack-Can-v0`（H1 + Inspire 双手）完成 LCD 面板 fixture → tray 的完整操作流程。
> 本文所有「已验证」条目都附原始日志或实测数据；「估算」条目是我的判断，不是实测。

---

## 0. 结论摘要

**链路验证（M1）已全部通过：手柄输入通、实时视频通、网络通。**
**但「用 XR 数据驱动 4.2 里的机器人」尚未写任何生产代码（M2 未开始）。**

当前唯一的生产代码产出是验证脚本
[`scripts/xr_display_probe.py`](scripts/xr_display_probe.py)（合成图案，非生产用途）。

选定路线：**B —— Isaac Capture sidecar 进程 + ZeroMQ + 复用 4.2 现有 IK**，
不迁移到 Isaac Lab 3.0（迁移需改整个 `omni.isaac.lab.*` 任务包，18 个任务目录）。

---

## 1. 已验证事实（M1）

### 1.1 输入链路：通

扣右手扳机后，`gripper_retargeting_example_simple` 的输出从默认 `1.00`（开）翻转为 `-1.00`（合）：

```
[ 80.1s] Right: -1.00     ← 15:32:57
[ 81.6s] Right: -1.00
[ 82.6s] Right: -1.00
[ 95.4s] Right: -1.00     ← 15:33:12
共 250 采样：-1.00 × 4，其余 1.00
```

配套证据：

| 检查项 | 结果 |
| --- | --- |
| 头显 TCP 会话 | `ESTAB 192.168.99.241:48322 ← 192.168.99.114:49356` |
| WebRTC 媒体端口 | UDP **47998 已绑定**（runtime 进程） |
| 消息通道 | runtime 日志 `Client message channel is ready (code: 226)` |
| 设备识别 | `xrGetSystem: Left 'Pico 4 Ultra Left' / Right 'Pico 4 Ultra Right'` |

### 1.2 视频链路：通

Televiz 原生 OpenXR quad 合成，头显内实际看到红/蓝两块测试面板，白色竖条扫动、底部绿块每秒右移一格
（说明画面在实时推进，不是静态贴图）。

```
[probe] t=220.8s frames=9920   fps=50.2  avg=19.94ms  missed=0  stale=0
[probe] t=401.6s frames=20210  fps=56.3  avg=17.75ms  missed=0  stale=0
编码器: PRESET_LOW_LATENCY_HP, multi-reference encoding enabled
分辨率: 4096x1792（packed stereo，每眼 2048x1792）
```

**20210 帧 / 400 秒，0 丢帧、0 陈旧层。** 两块 quad 时约 50~56fps，单块时 60fps。

> 注意：这是**合成图案**的负载。接真实相机帧后编码负载更高，需重测。

### 1.3 网络：通（但走过弯路）

| 设备 | 地址 | 说明 |
| --- | --- | --- |
| 4090 主网口 `enp6s0` | `10.120.200.61/24`，网关 `10.120.200.254` | 办公网，默认路由 metric 100 |
| 4090 第二网口 `enp0s31f6` | **`192.168.99.241/24`**，网关 `192.168.99.1` | 后接的本地路由器，metric 20101（不抢默认路由） |
| PICO 4 Ultra | **`192.168.99.114`** | 与第二网口同二层 |
| 开发机 | `10.144.223.95` | 经网关可达，但 **avg 55ms / max 161ms / 10% 丢包**，不可用于串流 |
| tailscale0 | `100.96.224.31` | 已在 tailnet，未用于本方案 |

**关键教训**：头显最初挂在开发机那台路由器的 NAT 内网（`192.168.99.102`，当时办公网完全路由不到，
`ping 192.168.99.1` 100% 丢包）。把 4090 的空闲主板网口接进同一台路由器后，问题一次性解决。
**沉浸式遥操要求头显与渲染机同二层**，跨路由即使打通也会因抖动/丢包不可用。

### 1.4 版本与环境清单

| 组件 | 版本 / 位置 |
| --- | --- |
| GPU | NVIDIA GeForce **RTX 4090 D** 24GB，device ID `0x2685`（9861） |
| 驱动 | 580.126.09（≥ Isaac Capture 要求的 580.95.05） |
| OS | Ubuntu 22.04.5 LTS |
| Isaac Sim | **4.2.0.2**（pip 用户站点，Python 3.10） |
| Isaac Lab | **1.2.0**（`/mnt/data/guojing/GitRepo/IsaacLab`） |
| 任务包 | `humanoid_suite 0.7.5` editable → `Ego_Humanoid_Manipulation_Benchmark/source/extensions/humanoid.tasks` |
| demo 运行环境 | `/usr/bin/python3` = **3.10.12** + `~/.local/lib/python3.10/site-packages` |
| XR sidecar 环境 | `/mnt/data/guojing/GitRepo/IsaacCapture/.venv-xr` = **Python 3.11.15**（uv 管理，6.4G） |
| isaaccapture | **1.8.9a1** `[cloudxr,retargeters,ui]`（来自 `pypi.nvidia.com`；PyPI 只有 1.6.152） |
| CloudXR Runtime | **6.4.0**（`uses: Monado`），`backendMode: nvst-webrtc` |
| torch / cupy | 2.15.0+cu132（GPU 可用） / cupy_cuda12x 14.2.0 |
| pyzmq | 27.3.0（libzmq 4.3.5），**3.10 与 3.11 两侧都已装** |
| adb | 37.0.3（Google platform-tools，装在 `~/.local/share/platform-tools`，软链到 `~/.local/bin/adb`，**未用 root**） |
| 其他可用栈 | `IsaacLab-robodojo` 2.3.2；Isaac Sim 5.1 standalone 在 `/data/robot/isaac_sim_standalone/` |

---

## 2. 踩坑记录（都已定位，别再重复）

| # | 现象 | 真因 | 处置 |
| --- | --- | --- | --- |
| 1 | `Unsupported GPU detected! RTX 4090 D (0x2685)` | CloudXR 6.4 白名单只列 `RTX 4090 (0x2684)` 等 7 款；国行 D 版 ID 不同 | **仅 WARN，非硬阻断**。编码器正常完成 SPS/PPS 初始化，CUDA 正常。换 CloudXR 版本时可能变硬阻断 |
| 2 | `nvstSetRemoteSdp: The server[2] has not yet been created` + `Failed to apply answer SDP` | 点 Connect 的瞬间，持有会话的示例进程正好 `--duration` 到点退出（14:18+30min=14:48，与报错同秒） | **启动顺序**：先起应用持有会话，再让头显 Connect |
| 3 | 头显只有透传、看不到画面 | 当时**根本没有客户端会话**（`ss` 无来自头显的连接），runtime 报 `nvstPushStreamData() failed: NVST_R_BUSY` | **每次重启 sidecar/示例，头显必须重新点 Connect**。PICO 客户端会在会话结束后自动刷新回连接页 |
| 4 | `openxr_composition=False` 时全黑 | 该路径把 quad 画进共享 render target，需要 projection layer 才有东西呈现；只加 quad 层时无输出 | **用默认 `openxr_composition=True`**（原生 `XrCompositionLayerQuad`，CloudXR 有 fast path，带宽更低） |
| 5 | quad 朝向 | identity `(1,0,0,0)` 正对操作者；180° yaw `(0,1,0,0)` 显示背面（黑） | **固定用 identity** |
| 6 | 误判防火墙必须放行 | `systemctl is-active ufw` 返回 active 只代表 ufw 服务在跑；`sudo ufw status` 实为 **inactive** | 已加的 3 条 allow 规则无害但非必需 |
| 7 | `service start --host-client` 报 `did not come up within 30s` | 首次要从 GitHub Pages 拉 3.5MB bundle，实测 21.9s，超过 30s 自检窗口；进程其实继续跑，约 110s 后就绪 | **用 `service status` 复查，不要重复 start**。客户端现已缓存在 `~/.cloudxr/static-client/`，后续启动很快 |
| 8 | `mediaPort: 0` 且看不到 UDP 监听 | 0 = 随机分配，媒体端口按需绑定 | 已用 `NV_CXR_MEDIA_PORT=47998` 固化 |
| 9 | `ClientControl took ~900ms` / `No packets seen on control channel` | headless 会话没有任何图层 → 没有画面就没有客户端帧请求 | 属正常伴生现象，**不能据此判定网络故障** |
| 10 | `pkill -f "gripper_retargeting..."` 把自己杀了（exit 143） | 模式匹配到了执行该命令的 bash 自身 | 用 `pgrep` 取 PID 后校验 `/proc/<pid>/comm == python` 再 kill |

---

## 3. 架构定案（路线 B）

### 3.1 数据流

```
PICO 4 Ultra（浏览器 WebXR 客户端，本地托管）
   │  CloudXR over WiFi：48322/tcp 信令+页面，47998/udp 媒体，49100/tcp runtime
   ▼
sidecar 进程（.venv-xr / Python 3.11）
   ├─ Televiz VizSession(kXr)  ← 持有 graphics-bound OpenXR 会话
   ├─ TeleopSession(oxr_handles=…) ← 复用同一会话拿手柄/手势
   │     HandsSource / ControllersSource
   │       ├─ 2× Se3RelRetargeter   → 双臂 EE 增量
   │       └─ 2× GripperRetargeter  → 开合（M3 换 DexHandRetargeter）
   │     → ZeroMQ PUB  tcp://127.0.0.1:5555
   └─ QuadLayer ← ZeroMQ/共享内存 收 4.2 的相机帧 → 画进头显
   ▲
   │  相机帧（共享内存环形缓冲，先）/ CUDA IPC（后）
   ▼
Isaac Sim 4.2 进程（/usr/bin/python3 = 3.10）
   SUB 取最新帧 → anchor/离合/超时冻结 → 复用 ik_step_pose → env.step(action)
```

### 3.2 官方依据（为什么必须这样组织）

Isaac Capture `docs/source/development/televiz.rst` 的 *Sharing the XR session* 明确写：

> 每进程只允许一个 OpenXR 会话。XR 模式下 `VizSession` 建的是 **graphics-bound** 会话
> （Isaac Teleop 自己的 `OpenXRSession` 是 headless、不能渲染）。两者一起用时，
> **让 Televiz 持有会话，把 handles 交给 `TeleopSession`**，tracker 挂在同一会话上——
> 一条 CloudXR 连接、时序同步。

```python
viz_cfg.required_extensions = DeviceIOSession.get_required_extensions(trackers)
viz_session = televiz.VizSession.create(viz_cfg)
teleop_cfg = TeleopSessionConfig(
    app_name="EgoVLA-XR", pipeline=pipeline,
    oxr_handles=OpenXRSessionHandles(*viz_session.get_oxr_handles()))
with TeleopSession(teleop_cfg) as s:
    while running:
        action = s.step()          # 输入
        cam_layer.submit(frame)    # 显示
        viz_session.render()
```

### 3.3 为什么不选其他路线

| 路线 | 否决理由 |
| --- | --- |
| 升级到 Isaac Lab 3.0 + Isaac Sim 5.x | 官方最正规，但要把整个 `omni.isaac.lab.*` 任务包迁到 `isaaclab`（18 个任务目录），且 `isaaccapture` 要求 Python ≥3.11，与现有 3.10 环境冲突 |
| Isaac Sim 4.2 自带 `omni.kit.xr.system.cloudxr41`（CloudXR 4.0/4.1 原生协议） | 扩展确实在 `extscache` 里，但需要头显侧载**原生 CloudXR APK**，与 WebXR 是两套协议；PICO 4 Ultra 上无官方验证 |
| 把 4.2 的 Kit XR 用 `XR_RUNTIME_JSON` 指向 CloudXR runtime | 未被官方验证的组合，可能白干 |
| Tailscale 打通网络 | 4090 已在 tailnet，但物理路径不变（55ms/10% 丢包），媒体大概率走 DERP 中继，100Mbps 视频流不可用 |
| 头显接开发机 / 跨网段路由 | 开发机链路质量不可用；且 CloudXR runtime 必须与仿真同机 |

---

## 4. 待办清单

### C. 控制环频率（先做，10 分钟）

- **问题**：`decimation = 4` × 默认 `dt = 1/60` → **控制环仅 15Hz**，遥操作会明显发涩。
- **位置**：
  [`Ego_Humanoid_Manipulation_Benchmark/.../base_env/base_env.py:119`](../Ego_Humanoid_Manipulation_Benchmark/source/extensions/humanoid.tasks/humanoid/tasks/base_env/base_env.py)
  （`decimation = 4`、`action_scale = 1`、`num_actions = 50`）；
  `dt` 默认值在 `IsaacLab/source/extensions/omni.isaac.lab/omni/isaac/lab/sim/simulation_cfg.py:172`（`1.0/60.0`）。
- **动作**：`decimation` 降到 1~2，或 `dt` 提到 1/120。
- **验收**：现有脚本轨迹跑一遍，物理行为（抓取/搬运/释放）不退化；确认 CCD 仍生效
  （`base_env.py:216` 用 `set_joint_position_target` 而非 `write_joint_state_to_sim`，注释说明是为了 CCD 防隧穿）。
- **量级**：10 分钟 + 一次回归跑。

### A. 输入 → 动作桥（核心，估算 1~2 天）

**A1. sidecar：`EgoVLA_Release/scripts/xr_teleop_sidecar.py`（新建，跑在 `.venv-xr`）**

- 按 §3.2 的统一会话模式组织：Televiz 持会话 + `TeleopSession(oxr_handles=…)`。
- 流水线：`HandsSource`（或 `ControllersSource`）→ 2× `Se3RelRetargeter` + 2× `GripperRetargeter`
  → `TensorReorderer` / `OutputCombiner`。
- 参照实现（已存在，可直接抄结构）：
  - `IsaacCapture/examples/teleop/python/isaaccapture_examples/teleop/se3_retargeting_example.py`
  - `IsaacCapture/examples/teleop/python/isaaccapture_examples/teleop/full_bimanual_reordering_example.py:187`（`TensorReorderer` 用法）
- 输出经 **ZeroMQ PUB** 发布：`{seq, t, l_arm, r_arm, l_grip, r_grip}`。
- **用相对增量（`Se3RelRetargeter`）而非绝对位姿**，可基本绕开「XR 原点 ≠ 仿真世界系」的对齐问题。

**A2. 接收端：`EgoVLA_Release/scripts/xr_input_sink.py`（新建，跑在 3.10）**

必须实现的语义件（这是本项的主要工作量，不是收发本身）：

| 语义件 | 要求 |
| --- | --- |
| 最新帧优先 | `sub.poll(0, zmq.POLLIN)` 非阻塞排空，只保留最新，**绝不排队** |
| anchor / 世界系对齐 | 进入遥操时以当前 EE 位姿为基准建立映射；朝向基准需显式定义 |
| 离合（clutch） | 按住 grip 冻结目标；松开时以当前 EE 重锚，防止手臂飘 |
| 失速保护 | 超过 ~200ms 无新帧 → 冻结目标，不能沿用最后一帧猛冲 |
| 限位 / 限速 | IK 目标限工作空间；`base_env` 已有 clamp，但 dls 仍可能解出怪异构型 |

可参考 Isaac Capture 已有的同类概念实现：
`IsaacCapture/src/python/isaaccapture/viz/robot/{anchor,clutch_phase,engage_gate}.py`。

**A3. 改 demo：`EgoVLA_Release/scripts/demo_lcd_bimanual_physics_fixture_to_tray.py`**

- 加 `--teleop` 分支；**默认仍走原脚本轨迹**（可回退）。
- 复用现成入口，不要重写 IK：
  - `ik_step_pose(...)` — 第 **169** 行，签名 `(env_unwrapped, left_ik, right_ik, l_pos, l_quat, r_pos, r_quat, l_hand, r_hand, action)`
  - `DifferentialIKController` 构造 — 第 **248** 行（`command_type="pose"`, `use_relative_mode=False`, `ik_method="dls"`）
  - `step_and_record(label)` — 第 **305** 行（录制入口，E 项复用）
  - `switch_to_main_camera(...)` — 第 **106** 行（B 项取相机用）
- 替换的只是脚本生成的 `lp/lq/rp/rq/hl/hr`；`action` 本身就是关节位置目标（`action_scale = 1`）。
- 手部第一阶段：用 pinch 值在脚本已有的 `h_open / h_pinch / h_flat_rel` 之间插值，**不上 DexHandRetargeter**。

**验收**：戴头显、手柄控制双臂 + 扳机开合，完成一次 fixture → tray；断开/超时不失控；`--teleop` 关掉后原轨迹仍正常。

### B. 相机帧跨进程传输（估算 0.5~1 天）

- **约束**：Isaac Sim 是 Python 3.10，sidecar 是 3.11，**不能同进程**，必须跨进程传帧。
- **先用共享内存环形缓冲**：`1280×720×3 ≈ 2.7MB/帧`，30fps ≈ 83MB/s，额外延迟约 1~2ms（估算）。
  Isaac Lab 相机本来就有 CPU readback 路径（现有录 mp4 就在用），代价可接受。
- **不够快再换 CUDA IPC**（同机同卡可行；但两侧 torch 版本不同——3.10 侧 vs venv 的 2.15——handle 格式兼容性需实测）。
- sidecar 侧把帧转成 **RGBA8 CuPy 数组**后 `layer.submit(frame)`。
  硬性要求（Televiz 文档）：**必须 GPU 常驻**（`__cuda_array_interface__` 或 `VizBuffer`），host buffer 会被拒；
  **尺寸必须与 layer resolution 完全一致**（不缩放）；**每层只能有一个生产者线程**。
- `submit()` 是 **latest-wins 邮箱**，不是队列：生产者快于显示率会丢帧而非阻塞；慢于显示率会重复上一帧。
- 建议先只放**一块** `main_camera` quad（单块时 60fps），腕相机后续再加。

**验收**：头显里看到 4.2 的实时仿真画面，`missed_frames` / `stale_layers` 保持 0，红条类运动无明显抖动。

### D. H1-Inspire 手指重定向（M3，估算 0.5~1 天）

- **不匹配点（已核实）**：
  - Isaac Capture 自带 `examples/teleop/python/isaaccapture_examples/teleop/config/dex_retargeting/hand_left_config.yml`
    是 **Unitree G1 Inspire 手，10 个 target joint**，命名用 `*_distal_joint`，`wrist_link_name: L_hand_base_link`。
  - 本任务是 **H1 + Inspire，每手 12 关节**，命名用 `*_intermediate_joint`，另含
    `L_thumb_intermediate_joint` / `L_thumb_distal_joint`：
    [`h1_inspire.py:153`](../Ego_Humanoid_Manipulation_Benchmark/source/extensions/humanoid.tasks/humanoid/tasks/data/h1/h1_inspire.py)
    （`H1_INSPIRE_LEFT_HAND_CFG` / `RIGHT`，`body_names` 为 `L_thumb_tip / L_index_tip / …`）。
- **动作**：新建 `EgoVLA_Release/configs/xr_teleop/h1_inspire_{left,right}.yml` + 对应 URDF；
  改 `target_joint_names`（10→12、distal→intermediate）、`finger_tip_link_names`、`urdf_path`。
- **官方警告**：用于重定向的连杆必须定义在**真实指尖**，而非手指中部，否则优化结果偏。
- 输出维度随之从 10 变 12，`TensorReorderer` 的 `output_order` 要同步改。
- 调参窗口 `--enable-tuning` 需要 `ui` extra；**imgui 2.0.0 只有 cp311 轮子**（这也是 venv 选 3.11 而非 3.12 的原因）。

### E. 数据录制对齐（估算 0.5 天）

- 两条路，二选一：
  1. **复用现有管线**：teleop 分支继续走 `step_and_record()`，与 EgoVLA 现有数据格式一致（推荐，改动最小）。
  2. **用 Isaac Capture 内置录制**：`TeleopSessionConfig` 已有 **`mcap_config`** 与 `joint_publisher` 字段（已核实），
     官方 Isaac Lab 3.0 侧对应 `scripts/tools/record_demos.py` / `teleop_replay_agent.py`。
     但 MCAP 格式与现有 EgoVLA 训练管线的对接需额外转换。
- 若目标是采 VLA 训练数据，**先确认格式再动手**，别录完才发现对不上。

### F. 运维小项

- 路由器上给 `192.168.99.241`（4090 第二网口，MAC `d4:a2:cd:a1:4e:ed`）和 `192.168.99.114`（PICO）做 **DHCP 保留**。
- 确认 PICO 连的是 **5GHz/6GHz** SSID（早期 ping 抖动 avg 51ms / mdev 44ms 疑似 2.4G 或省电；连上后实测已降到 ~18ms 帧时间、0 丢帧）。
- 若将来要用 USB 自动化（`--setup-oob`）：需要 PICO 开发者模式 + USB 调试，且本机**没有 PICO 的 udev 规则**
  （厂商 ID `2359`），插上会报 no permissions，需 root 加规则。**纯 WiFi 路线完全不需要 adb。**
- probe 脚本用完可删；`~/.cloudxr/static-client/` 的客户端缓存**保留**（避免再走 GitHub Pages）。

---

## 5. 已核实的 API 速查（别再凭记忆猜）

以下签名均在 `.venv-xr` 里用 `inspect.signature` 实测确认。

```python
# 会话与启动器
from isaaccapture.cloudxr import CloudXRLauncher
CloudXRLauncher.add_launcher_arguments(parser)      # 注册 --cloudxr-* / --accept-eula / --host-client 等
with CloudXRLauncher.launch_context(args): ...      # 已有服务则 attach，不会重复起

from isaaccapture.teleop_session_manager import TeleopSession, TeleopSessionConfig, SessionMode
TeleopSessionConfig(
    app_name: str, pipeline: GraphExecutable,
    mode: SessionMode = SessionMode.LIVE,           # LIVE / REPLAY
    teleop_control_pipeline=None, sinks=[], trackers=[], plugins=[],
    verbose=True, oxr_handles: Optional[OpenXRSessionHandles] = None,
    mcap_config=None, ...)
# TeleopSession 实例方法：step / get_elapsed_time / get_status / get_device_status /
#   get_provider_status / last_step_info / last_context / oxr_session /
#   twin_head_pose / twin_rendering / twin_resolution / take_twin_recentered
# 注意：没有 is_running()；用 viz_session.should_close() 或自己的计时控制循环

from isaaccapture.oxr import OpenXRSessionHandles
from isaaccapture.deviceio import DeviceIOSession
DeviceIOSession.get_required_extensions(trackers)   # 聚合 tracker 所需的 XR 扩展

# 数据源（键名是字符串常量）
from isaaccapture.retargeting_engine.deviceio_source_nodes import HandsSource, ControllersSource
HandsSource.LEFT == "hand_left";  HandsSource.RIGHT == "hand_right"
ControllersSource.LEFT == "controller_left";  ControllersSource.RIGHT == "controller_right"

# 重定向器
from isaaccapture.retargeters import (
    Se3AbsRetargeter, Se3RelRetargeter, Se3RetargeterConfig,
    DexHandRetargeter, DexHandRetargeterConfig,
    GripperRetargeter, GripperRetargeterConfig, TensorReorderer)
Se3RetargeterConfig(
    input_device="hand_right", zero_out_xy_rotation=True,
    use_wrist_rotation=False, use_wrist_position=True,
    target_offset_x/y/z=0.0, target_offset_roll=90.0, target_offset_pitch/yaw=0.0,
    delta_pos_scale_factor=10.0, delta_rot_scale_factor=10.0,   # 默认 10，不是 1！
    alpha_pos=0.5, alpha_rot=0.5, parameter_config_path=None)
GripperRetargeterConfig(hand_side="right", gripper_close_meters=0.03,
                        gripper_open_meters=0.05, controller_threshold=0.5)
GripperRetargeter(config, name)      # ← config 是必需位置参数
# Se3 输出格式：[x, y, z, qx, qy, qz, qw]
# Gripper 输出：+1.00 = 开，-1.00 = 合（trigger > 0.5 判合）

from isaaccapture.retargeting_engine.interface import OutputCombiner

# Televiz（isaaccapture.viz，wheel 自带，无需源码构建）
import isaaccapture.viz as viz
viz.VizSessionConfig()   # mode / app_name / required_extensions / xr_near_z / xr_far_z /
                         # xr_system_wait_seconds（-1 = 等头显，0 = 无头显立即失败）/
                         # clear_color / gpu_timing / window_width / window_height
viz.DisplayMode.kXr      # kOffscreen=0, kWindow=1, kXr=2
session = viz.VizSession.create(cfg)          # 必须用工厂，不能直接构造
session.get_recommended_resolution()          # → Resolution(width, height)
session.get_oxr_handles()                     # → (instance, session, space, proc_addr) uint64
session.head_pose_now()                       # → Optional[Pose3D]，跟踪丢失时 None
session.should_close(); session.get_state(); session.is_xr_mode()
session.get_frame_timing_stats()              # render_fps / target_fps / missed_frames /
                                              # avg_frame_time_ms / gpu_time_ms / stale_layers
session.render()                              # wait + composite + present → FrameInfo
session.begin_frame() / end_frame()           # 需要先读 FrameInfo 时用
session.readback_to_host()                    # 仅 kOffscreen
session.destroy()                             # 幂等

viz.QuadLayerConfig()    # name / resolution / format / placement / stereo /
                         # stereo_baseline_mm / alpha_blend / generate_mipmaps / openxr_composition
viz.QuadLayerPlacement(viz.Pose3D(position, orientation_wxyz), size_meters)
viz.PixelFormat.kRGBA8   # 纹理层只接受这一个
layer = session.add_quad_layer(cfg)           # 返回非 owning handle，别活过 session
layer.submit(frame)                           # GPU 常驻、RGBA8、尺寸必须完全匹配
layer.set_placement(p); layer.set_visible(b)  # 线程安全，可在帧循环外调用
```

---

## 6. 运行手册

### 6.1 启动（顺序很重要）

```bash
# 1) CloudXR 服务（常驻，重启应用时不用动它）
cd /mnt/data/guojing/GitRepo/IsaacCapture
source .venv-xr/bin/activate
python -m isaaccapture.cloudxr.service start --accept-eula --host-client \
       --cloudxr-env-config ~/.cloudxr/custom.env
python -m isaaccapture.cloudxr.service status      # 确认 running；首启可能报 30s 超时但实际会起来

# 2) 应用（sidecar / 示例 / probe）——必须先于头显 Connect
python -u /mnt/data/guojing/GitRepo/EgoVLA_Release/scripts/xr_display_probe.py --duration 600

# 3) 头显浏览器
#    先 https://192.168.99.241:48322/        → 看到 Certificate Accepted
#    再 https://192.168.99.241:48322/client/ → serverIP=192.168.99.241, port=48322 → Connect
```

`~/.cloudxr/custom.env` 当前内容：

```
NV_CXR_SERVER_LOG=info
NV_CXR_MEDIA_PORT=47998
```

> 服务 banner 里打印的 `web client: https://10.120.200.61:48322/client/` 是**旧网口 IP**，
> 但 proxy 监听 `0.0.0.0`，**用 `192.168.99.241` 访问同样有效**（已实测 HTTP 200）。

### 6.2 停止

```bash
python -m isaaccapture.cloudxr.service stop      # 停服务（会连带拆 runtime）
# 停应用：取 PID 后校验 comm 再 kill，别用 pkill -f（会匹配到自己的 shell）
for p in $(pgrep -f "xr_display_probe.py"); do
  [ "$(cat /proc/$p/comm 2>/dev/null)" = "python" ] && kill "$p"
done
```

### 6.3 日志位置

| 文件 | 内容 |
| --- | --- |
| `~/.cloudxr/logs/service.log` | 服务生命周期、客户端同步 |
| `~/.cloudxr/logs/cxr_server.*.log` | runtime：启动配置全量 dump、GPU 白名单、设备选择、信令事件码 |
| `~/.cloudxr/logs/cxr_streamsdk.*.log` | **媒体/编码器真相在这里**：SDP、`nvstCreateServer`、NvEnc 预设与分辨率 |
| `~/.cloudxr/logs/wss.*.log` | 代理：`/sign_in`、心跳、client↔backend 报文 |
| `/tmp/xr_probe.log` | probe 的 fps / missed / stale |
| `~/.cloudxr/run/cloudxr.env` | `XR_RUNTIME_JSON` 等；给非 Isaac Capture 的 OpenXR 应用用时才 source |
| `~/.cloudxr/run/eula_accepted` | EULA 已接受标记 |
| `~/.cloudxr/static-client/` | 本地托管的客户端（index.html 31.5KB / bundle.js 3.55MB / bundle.emulator.js 6.69MB） |

### 6.4 排障速查

| 症状 | 先查 |
| --- | --- |
| 头显只有透传 | `ss -tn \| grep 192.168.99.114` —— 没有会话就是没连上，重新点 Connect |
| 连上秒断 | `cxr_streamsdk` 里 `nvstSetRemoteSdp` / `server[2] has not yet been created` → 应用侧会话是否已退出 |
| 有画面但卡 | `get_frame_timing_stats()` 的 `missed_frames` / `stale_layers`；`stale_layers>0` 指向上游生产者，不是合成器 |
| 扳机无反应 | 示例日志是否出现 `-1.00`；`Client message channel is ready (code: 226)` 是否出现 |
| 端口不通 | `ufw status`（本机实为 inactive）；`ss -lunp \| grep 47998` 确认媒体端口已绑定 |
| 启动报 30s 超时 | `service status` 复查，别重复 start |

---

## 7. 风险与限制

1. **4090 D 不在 CloudXR GPU 白名单**：当前仅 WARN、功能正常；**升级/更换 CloudXR 版本时可能变成硬阻断**，届时需重新验证。
2. **视频指标是合成图案测的**：真实相机帧编码负载更高，B 项完成后必须重测 fps / missed / stale。
3. **控制环 15Hz 未改前手感差**：C 项是 A 项的前置。
4. **精细操作会丢细节**：任务里的拇指对齐、双指捏合、双手同步阶段，纯手柄 + 开合近似不足以复现；
   建议粗动作用手柄、精细段保留脚本，或等 D 项（手部追踪 + DexHandRetargeter）完成。
5. **每次重启应用，头显必须重新 Connect**：这是已踩两次的坑，写进 sidecar 的启动提示里。
6. **双默认路由共存**：`enp6s0` metric 100 优先，办公网出口未被抢；若将来给第二网口配了 `never-default` 之外的设置，需复查回程路由（WebRTC 双向必须走同一接口）。
7. **跨 Python 版本传帧**：3.10 ↔ 3.11 无法同进程；CUDA IPC 方案受两侧 torch 版本差异影响，需实测后再选。
8. **显存**：24GB 上同时跑 Isaac Sim 渲染 + CloudXR 编码，官方推荐配置其实是 RTX 6000 级别；建议单 env、必要时降渲染分辨率。

---

## 8. 推进顺序与验收

**C → A → B → D → E**

| 里程碑 | 内容 | 验收标准 |
| --- | --- | --- |
| M1 ✅ | 链路验证 | 扳机出 `-1.00`；头显看到动画图案；`missed=0 stale=0` |
| M1.5 | C 项 | 控制环 ≥30Hz，原脚本轨迹物理不退化 |
| **M2** | A + B | 戴头显、手柄控双臂 + 扳机开合、头显内看到实时仿真画面，**完成一次 fixture → tray** |
| M3 | D | 手部追踪驱动 12 关节 Inspire 手，精细捏合阶段可人工完成 |
| M4 | E | teleop 轨迹进入现有 EgoVLA 数据管线，格式可被训练脚本直接读取 |

---

## 9. 时间线（本次会话）

| 时间 | 事件 |
| --- | --- |
| 12-03 14:13 | 首次 `service start --accept-eula`，CloudXR 6.4.0 起来；发现 GPU 白名单 WARN |
| 12-03 14:14 | 切 `--host-client`，报 30s 超时（实为 GitHub Pages 慢），110s 后就绪 |
| 12-03 14:48 | 头显首次 Connect 失败：`nvstSetRemoteSdp` 撞上示例 `--duration` 到点退出 |
| 12-04 15:29 | 网络改造完成（第二网口进 192.168.99.0/24）；头显 sign_in 成功但未建媒体会话 |
| 12-04 15:31 | 重启服务，固化 `mediaPort=47998` / `serverLogLevel=info` |
| 12-04 15:32–15:33 | **输入验证通过**：扳机 `-1.00` × 4 |
| 12-04 15:36 | Televiz probe 首跑：CuPy 四元组赋值报错；会话已认到 `Pico 4 Ultra Left/Right` |
| 12-04 15:37 | 修好 probe，`openxr_composition=False` → 头显只有透传 |
| 12-04 15:38 | 改 `openxr_composition=True` + 双朝向 quad；发现当时头显已断开 |
| 12-04 15:44 | 重新 Connect 后**两块面板可见**，红块白条/绿块动画正常 → **视频验证通过** |
| 12-04 15:48 | 累计 20210 帧、fps 52~56、missed=0、stale=0 |
