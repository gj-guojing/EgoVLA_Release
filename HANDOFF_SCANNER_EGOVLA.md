# EgoVLA 扫码枪质检任务交接文档（Handoff）

> **最终目标**：完成 **100 条**高质量仿真数据生成 → 参考历史成功经验完成 **EgoVLA 后训练（Post-training）** → 在仿真中完成 **自主扫码任务全流程评测**。

---

## 1. 任务背景与演进（前因后果）
1. **任务设定**：桌面右侧底座上直立放置一把手持扫码枪（D01 资产），桌面居中治具（Fixture）上放置 **背面朝外** 的 LCD 屏幕，桌面左侧放置料盘（Tray）。
2. **全流程动作**：机器人右手从底座抓取扫码枪 → 抬起并调整手腕姿态将枪头对准 LCD 屏幕背面中心近距离扫码 → 将扫码枪**侧放**到桌面右侧空处（避开底座）→ 完全张开手指并等扫码枪落稳桌面后，**先垂直抬起手腕再向后撤回**（避免挂带手柄）。
3. **前期已解决的核心物理与控制问题**：
   - **穿模/抖动/飞出**：关闭了原资产 `instances_physx.usda` 中网格自带的 SDF 碰撞体（避免与 `HandleSolidCollider` / `HeadSolidCollider` 盒体冲突），调优了 `max_depenetration_velocity`、`max_contact_impulse` 与手部柔顺 PD 参数（`stiffness=18.0, damping=3.0, effort_limit=1.2`）。
   - **白模材质问题**：移除了 `instances_physx.usda` 中材质 prim 的 `instanceable = true`，恢复了扫码枪真实材质。
   - **屏幕位姿**：`can` 对应 LCD 屏幕，已按 VR 示教 `scanner_demo_0007.npz` 中的 `panel_pose` 固定到治具背面朝外位姿 `(0.4315, 0.0, 1.2684)`、`(-0.291, 0.6445, -0.6445, 0.291)`。
   - **自然下落与撤回**：将扫码枪刚体 `linear_damping` 从 `0.4` 恢复为 `0.05`（`angular_damping=0.1`），并参考最新 VR 示教 `scanner_demo_0010.npz` 更新了侧放位姿，张开手等待 40 步后**先垂直抬起 12 cm (`rp_lift_clear`) 再向后撤回 (`rp_retract`)**。

---

## 2. 关键文件与目录索引

### A. 数据生成与遥操脚本
- **批量数据生成脚本（当前主力）**：
  `/home/guojing/GitRepo/EgoVLA_Release/scripts/generate_scanner_egovla_dataset.py`
  - 直接输出 EgoVLA 训练所需的 `.hdf5` 格式（与 `episode_0000_ok.hdf5` 字段/shape/dtype 完全对齐：`action (T,50)`、`observations/images/main (T,384,384,3) uint8`、`qpos`、`qvel`、`left/right_ee_pose`、`left/right_target_ee_pose`、`left/right_finger_tip_pos`）。
- **VR 遥操主程序 & 示教录制**：
  `/home/guojing/GitRepo/EgoVLA_Release/scripts/demo_lcd_scanner_scan_task.py`
- **XR Sidecar & 输入接收器**：
  - `/home/guojing/GitRepo/EgoVLA_Release/scripts/xr_teleop_sidecar.py`
  - `/home/guojing/GitRepo/EgoVLA_Release/scripts/xr_input_sink.py`

### B. 资产文件（已修复碰撞与材质）
- **扫码枪刚体 USD**：`/home/guojing/GitRepo/lcd_panel_inspection_sim/assets/scanners/scanner_d01_only.usda`
- **扫码枪底座 USD**：`/home/guojing/GitRepo/lcd_panel_inspection_sim/assets/scanners/scanner_d01_stand.usda`
- **扫码枪实例与材质**：`/home/guojing/GitRepo/lcd_panel_inspection_sim/assets/scanners/computer_scanner_barcode_d01/simready_usd/payloads/instances_physx.usda`

### C. 数据与预览目录
- **VR 人工示教历史记录（全部保留）**：
  `/home/guojing/GitRepo/EgoVLA_Release/teleop_demos/scanner_demos/`（`scanner_demo_0000` ~ `scanner_demo_0010` 的 `.npz` 与 `.mp4`）
- **最新生成的单条验证数据（待用户确认）**：
  - `.hdf5`：`/home/guojing/GitRepo/EgoVLA_Release/data/scanner_egovla_h5/episode_0000.hdf5`（`490` 帧，`z_rise=0.169m, scan_dist=0.170m`）
  - 预览 `.mp4`：`/home/guojing/GitRepo/EgoVLA_Release/data/scanner_egovla_previews/episode_0000.mp4`
  - 生成日志：`/home/guojing/GitRepo/EgoVLA_Release/data/scanner_egovla_gen.log`
- **历史成功训练参考 HDF5**：
  `/home/guojing/GitRepo/EgoVLA_Release/data/mode1_h5/episode_0000_ok.hdf5`

---

## 3. 当前进度与下一步待办（Next Steps）

1. **确认单条预览效果**：
   - 用户正在/即将确认 `/home/guojing/GitRepo/EgoVLA_Release/data/scanner_egovla_previews/episode_0000.mp4` 中“放回扫码枪 → 先垂直抬手再撤回”的效果。
   - 若用户要求微调，直接修改 `generate_scanner_egovla_dataset.py` 中 `rp_side_down` / `rp_lift_clear` / `rp_retract` 即可。
2. **批量生成 100 条训练数据**：
   ```bash
   rm -f /home/guojing/GitRepo/EgoVLA_Release/data/scanner_egovla_h5/*.hdf5
   PYTHONUNBUFFERED=1 /home/guojing/miniconda3/envs/vila/bin/python \
     /home/guojing/GitRepo/EgoVLA_Release/scripts/generate_scanner_egovla_dataset.py \
     --num-episodes 100 > /home/guojing/GitRepo/EgoVLA_Release/data/scanner_egovla_gen.log 2>&1
   ```
   - 建议随机抽取几条导出 `.mp4` 抽检。
3. **EgoVLA 后训练（Post-training）**：
   - 推荐语言指令：`"Pick up the barcode scanner with the right hand, scan the back of the LCD panel, and place it back on the table."`
   - 查阅仓库内之前的成功训练文档/脚本，将 `data/scanner_egovla_h5/` 的 100 条 `.hdf5` 注册到训练数据集中（`action_dim=50`, `qpos_dim=50`, `384x384` RGB），在云服务器或本地启动微调。
4. **闭环评测**：
   - 加载微调后的 EgoVLA checkpoint，在仿真环境中（与 `generate_scanner_egovla_dataset.py` 相同场景配置）评测自主完成“抓枪 → 扫码 → 侧放回桌面 → 撤回”全流程的成功率与视频录制。

---

## 4. Brain 历史重要文档索引（EgoVLA 训练 / 格式 / 云端部署 / 评测经验）
所有历史文档均位于 `/home/guojing/.gemini/antigravity-cli/brain/d5e70229-49b3-40c5-b86c-5372bc5d14b6/`，其中与本次任务最直接相关的核心文档如下：

- **数据格式与端到端训练流程**：
  - `egovla_dataset_format_specification.md`（EgoVLA 数据集格式规范）
  - `egovla_end_to_end_pipeline_summary.md`（端到端训练与评测管线总结）
  - `egovla_scheme_b_sim_training_workflow.md`（仿真数据训练工作流）
  - `final_parquet_verification.md`（Parquet 转换校验）
- **云端 H20 训练部署与排错**：
  - `egovla_cloud_h20_deployment_report.md`（云服务器 H20 部署报告）
  - `egovla_cloud_training_issues.md`（云端训练常见问题与解法）
- **成功训练与评测基准报告**：
  - `stack_can_full_finetune_benchmark_report.md`（Stack-Can 全量微调基准）
  - `stack_can_retraining_and_comparative_benchmark_report.md`（重训与对比基准）
  - `stack_can_10_eval_benchmark_report.md`（10 条评测基准）
  - `mix4data_20epoch_eval_report.md`（混合数据 20 epoch 评测报告）
  - `custom_scene_defect_resolution_report.md`（自定义场景问题排查记录）
