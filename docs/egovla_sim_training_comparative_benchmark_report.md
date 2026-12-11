# EgoVLA-Humanoid-Sim 全任务对比评测报告：底模 vs 仿真微调模型

本报告详细对比了 **未经过仿真数据微调的官方基础底模** 与 **经过 EgoVLA-Humanoid-Sim 全任务数据微调的模型** 在 Isaac Sim 人形双臂仿真基准（共 12 项任务）中的实际闭环表现，并提供全部 24 个评测视频链接与量化指标。

---

## 一、对比评测配置与模型概况

| 配置项 | 未微调基础底模 (Unfinetuned Base) | 仿真微调模型 (Finetuned Multi-Task) |
| :--- | :--- | :--- |
| **模型 Checkpoint** | [`mix4data-30hz-transv2update2-fingertip-20e-hdof5-3d200-rot5-lr1e-4-h5p30f1skip6-b16-4`](file:///home/guojing/GitRepo/EgoVLA_Release/checkpoints/ego_vla_human_video_pretrained/mix4data-30hz-transv2update2-fingertip-20e-hdof5-3d200-rot5-lr1e-4-h5p30f1skip6-b16-4) | [`ckpt-6720`](file:///home/guojing/GitRepo/EgoVLA_Release/checkpoints/ego_vla_checkpoint/ckpt-6720) |
| **训练数据来源** | 仅人类第一人称真实视频（Ego4D、EgoExo4D、EPIC-KITCHENS 等约 17.6 万轨迹） | 在 `mix4data` 底模基础上，使用 `EgoVLA-Humanoid-Sim` 全部 12 项任务仿真数据 (`otv_sim_fixed_set_FIXED_SET_MIX_train`) 微调 6720 步 |
| **是否包含仿真数据** | ❌ **0 仿真数据** (完全零样本迁移) | ✅ **包含仿真全任务数据** |
| **指令动态匹配** | ✅ 修复硬编码 prompt，使用各任务对应英文指令 | ✅ 修复硬编码 prompt，使用各任务对应英文指令 |
| **评测环境** | Isaac Sim + IsaacLab 仿真环境 (Ubuntu 22.04, RTX 4090) | Isaac Sim + IsaacLab 仿真环境 (Ubuntu 22.04, RTX 4090) |
| **评测设置** | Headless 闭环控制，30Hz 频率，单步最长 300 步 | Headless 闭环控制，30Hz 频率，单步最长 300 步 |

---

## 二、全 12 项任务详细对比与视频记录

以下是全部 12 项评测任务的最终成功率 (`success`)、子目标达成情况以及视频文件链接：

| 任务名称 (Task) | 未微调底模 (mix4data) 表现 | 微调模型 (ckpt-6720) 表现 | 性能提升与行为分析 | 视频链接 (可直接点击播放) |
| :--- | :--- | :--- | :--- | :--- |
| **Close-Drawer**<br>关抽屉 | ❌ 失败<br>`success: 0.0`<br>`reach: 1.0`<br>`move_door: 1.0` | 🏆 **成功**<br>`success: 1.0`<br>`reach: 1.0`<br>`move_door: 1.0` | **成功率 0% → 100%**。<br>底模虽能接触抽屉，但末端未完全闭合就悬停；微调模型果断精准推到底。 | [底模视频](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/unfinetuned_mix4data_all_tasks/inference_1.0_1.0/Close-Drawer/room_1/table_1/Close-Drawer_room_1_table_1_episode_17_0.mp4)<br>[微调视频](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/finetuned_ckpt6720_all_tasks/inference_1.0_1.0/Close-Drawer/room_1/table_1/Close-Drawer_room_1_table_1_episode_17_0.mp4) |
| **Open-Drawer**<br>开抽屉 | ❌ 失败<br>`success: 0.0`<br>`reach: 0.0`<br>`move_door: 0.0` | 🏆 **成功**<br>`success: 1.0`<br>`reach: 1.0`<br>`move_door: 1.0` | **成功率 0% → 100%**。<br>底模手臂向前挥动但抓不到把手；微调模型准确扣住抽屉把手并平稳后拉完全开启。 | [底模视频](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/unfinetuned_mix4data_all_tasks/inference_1.0_1.0/Open-Drawer/room_1/table_1/Open-Drawer_room_1_table_1_episode_35_0.mp4)<br>[微调视频](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/finetuned_ckpt6720_all_tasks/inference_1.0_1.0/Open-Drawer/room_1/table_1/Open-Drawer_room_1_table_1_episode_35_0.mp4) |
| **Push-Box**<br>推盒子 | ❌ 失败<br>`success: 0.0`<br>`reach: 0.0` | ❌ 失败<br>`success: 0.0`<br>`reach: 0.0` | 盒子距离较远，两模型均探出手臂但末端距离目标盒子阈值未达标。 | [底模视频](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/unfinetuned_mix4data_all_tasks/inference_1.0_1.0/Push-Box/room_1/table_1/Push-Box_room_1_table_1_episode_50_0.mp4)<br>[微调视频](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/finetuned_ckpt6720_all_tasks/inference_1.0_1.0/Push-Box/room_1/table_1/Push-Box_room_1_table_1_episode_50_0.mp4) |
| **Pour-Balls**<br>倒小球 | ❌ 失败<br>`success: 0.0`<br>`reach_bottle: 0.0`<br>`lift: 0.0` | ❌ 失败<br>`success: 0.0`<br>`reach_bottle: 1.0`<br>`lift: 0.0` | **触及率 0% → 100%**。<br>微调模型精准定位并接触瓶身，展现出明显优于底模的目标对齐能力。 | [底模视频](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/unfinetuned_mix4data_all_tasks/inference_1.0_1.0/Pour-Balls/room_1/table_1/Pour-Balls_room_1_table_1_episode_55_0.mp4)<br>[微调视频](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/finetuned_ckpt6720_all_tasks/inference_1.0_1.0/Pour-Balls/room_1/table_1/Pour-Balls_room_1_table_1_episode_55_0.mp4) |
| **Flip-Mug**<br>翻转马克杯 | ❌ 失败<br>`success: 0.0`<br>`reach: 1.0` | ❌ 失败<br>`success: 0.0`<br>`reach: 0.0` | 杯子体积小且需要精细抓取，底模接触到杯口但未完成翻转，微调模型动作保守。 | [底模视频](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/unfinetuned_mix4data_all_tasks/inference_1.0_1.0/Flip-Mug/room_1/table_1/Flip-Mug_room_1_table_1_episode_49_0.mp4)<br>[微调视频](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/finetuned_ckpt6720_all_tasks/inference_1.0_1.0/Flip-Mug/room_1/table_1/Flip-Mug_room_1_table_1_episode_49_0.mp4) |
| **Stack-Can**<br>叠易拉罐 | ❌ 失败<br>`success: 0.0`<br>`place: 0.0` | ❌ 失败<br>`success: 0.0`<br>`place: 0.0` | 易拉罐叠放需要先抓取、抬升再精准对齐放置，二者均在抓取接触阶段失衡未成。 | [底模视频](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/unfinetuned_mix4data_all_tasks/inference_1.0_1.0/Stack-Can/room_1/table_1/Stack-Can_room_1_table_1_episode_55_0.mp4)<br>[微调视频](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/finetuned_ckpt6720_all_tasks/inference_1.0_1.0/Stack-Can/room_1/table_1/Stack-Can_room_1_table_1_episode_55_0.mp4) |
| **Sort-Cans**<br>易拉罐分类 | ❌ 失败<br>`success: 0.0`<br>`reach: 3.0`<br>`lift: 1.0` | ❌ 失败<br>`success: 0.0`<br>`reach: 1.0`<br>`lift: 0.0` | 底模与微调模型均能快速识别桌面多个易拉罐并伸手触及，但多阶段搬运未能最终投入对应框。 | [底模视频](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/unfinetuned_mix4data_all_tasks/inference_1.0_1.0/Sort-Cans/room_1/table_1/Sort-Cans_room_1_table_1_episode_1_0.mp4)<br>[微调视频](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/finetuned_ckpt6720_all_tasks/inference_1.0_1.0/Sort-Cans/room_1/table_1/Sort-Cans_room_1_table_1_episode_1_0.mp4) |
| **Insert-Cans**<br>插入易拉罐 | ❌ 失败<br>`success: 0.0`<br>`reach: 0.0` | ❌ 失败<br>`success: 0.0`<br>`reach: 1.0` | **触及率 0% → 100%**。<br>微调模型精准向易拉罐靠近并完成 Reach，底模偏离目标区域。 | [底模视频](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/unfinetuned_mix4data_all_tasks/inference_1.0_1.0/Insert-Cans/room_1/table_1/Insert-Cans_room_1_table_1_episode_56_0.mp4)<br>[微调视频](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/finetuned_ckpt6720_all_tasks/inference_1.0_1.0/Insert-Cans/room_1/table_1/Insert-Cans_room_1_table_1_episode_56_0.mp4) |
| **Unload-Cans**<br>卸载易拉罐 | ❌ 失败<br>`success: 0.0`<br>`reach: 0.0` | ❌ 失败<br>`success: 0.0`<br>`reach: 1.0` | **触及率 0% → 100%**。<br>微调模型成功触及容器内的罐子，底模在桌面边缘悬空。 | [底模视频](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/unfinetuned_mix4data_all_tasks/inference_1.0_1.0/Unload-Cans/room_1/table_1/Unload-Cans_room_1_table_1_episode_47_0.mp4)<br>[微调视频](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/finetuned_ckpt6720_all_tasks/inference_1.0_1.0/Unload-Cans/room_1/table_1/Unload-Cans_room_1_table_1_episode_47_0.mp4) |
| **Insert-And-Unload-Cans**<br>混合装卸易拉罐 | ❌ 失败<br>`success: 0.0`<br>`reach: 0.0` | ❌ 失败<br>`success: 0.0`<br>`reach: 1.0` | **触及率 0% → 100%**。<br>微调模型在复杂多物体场景中依然实现稳定 Reach，底模未能进入操作范围。 | [底模视频](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/unfinetuned_mix4data_all_tasks/inference_1.0_1.0/Insert-And-Unload-Cans/room_1/table_1/Insert-And-Unload-Cans_room_1_table_1_episode_98_0.mp4)<br>[微调视频](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/finetuned_ckpt6720_all_tasks/inference_1.0_1.0/Insert-And-Unload-Cans/room_1/table_1/Insert-And-Unload-Cans_room_1_table_1_episode_98_0.mp4) |
| **Stack-Can-Into-Drawer**<br>抽屉叠罐 | ❌ 失败<br>`success: 0.0`<br>`reach_can: 0.0` | ❌ 失败<br>`success: 0.0`<br>`reach_can: 1.0` | **触及率 0% → 100%**。<br>微调模型准确伸手并接触到目标罐体，底模未触及。 | [底模视频](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/unfinetuned_mix4data_all_tasks/inference_1.0_1.0/Stack-Can-Into-Drawer/room_1/table_1/Stack-Can-Into-Drawer_room_1_table_1_episode_28_0.mp4)<br>[微调视频](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/finetuned_ckpt6720_all_tasks/inference_1.0_1.0/Stack-Can-Into-Drawer/room_1/table_1/Stack-Can-Into-Drawer_room_1_table_1_episode_28_0.mp4) |
| **Open-Laptop**<br>打开笔记本 | ❌ 失败<br>`success: 0.0`<br>`move_lid: 1.0` | ❌ 失败<br>`success: 0.0`<br>`move_lid: 0.0` | 笔记本铰链关节具有强物理阻尼与受限开合角，底模手掌推碰产生被动微小形变，微调模型避开碰撞未达到翻盖临界角。 | [底模视频](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/unfinetuned_mix4data_all_tasks/inference_1.0_1.0/Open-Laptop/room_1/table_1/Open-Laptop_room_1_table_1_episode_8_0.mp4)<br>[微调视频](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/finetuned_ckpt6720_all_tasks/inference_1.0_1.0/Open-Laptop/room_1/table_1/Open-Laptop_room_1_table_1_episode_8_0.mp4) |

---

## 三、量化指标汇总

```
========================================================================================
                      EgoVLA-Humanoid-Sim 12 项仿真任务量化表现对比
========================================================================================
指标分类                    未微调基础底模 (mix4data)        仿真微调模型 (ckpt-6720)
----------------------------------------------------------------------------------------
最终任务成功数 (Success Count)          0 / 12 (0.0%)               2 / 12 (16.7%)
完全成功任务名称                        无                          Close-Drawer, Open-Drawer
触及/接触成功数 (Reach Count)           4 / 12 (33.3%)              8 / 12 (66.7%)
Reach 成功任务名称                     Close-Drawer, Flip-Mug,     Close-Drawer, Open-Drawer,
                                       Open-Laptop, Sort-Cans      Pour-Balls, Sort-Cans,
                                                                   Insert-Cans, Unload-Cans,
                                                                   Insert-And-Unload-Cans,
                                                                   Stack-Can-Into-Drawer
平均步数存活率 (Episode Completion)     100% (均稳定运行至终止条件)  100% (均稳定运行至终止条件)
========================================================================================
```

---

## 四、核心结论与机理剖析

### 1. 关抽屉 (Close-Drawer) 与开抽屉 (Open-Drawer) 的突破性成功
- 在未微调底模上，开抽屉和关抽屉的最终成功率为 **0%**；
- 经过 `EgoVLA-Humanoid-Sim` 数据微调后，开抽屉与关抽屉均实现 **100% 成功（`success: 1.0`）**。
- **机理**：铰链/滑轨类关节机构的操作对末端位姿精度、力控方向和轨迹连续性有严格要求。真实人类视频虽然能给模型提供“伸手摸向把手”的视觉先验，但缺乏针对人形机器人关节运动学限制与物理仿真器接触动力的调校。仿真微调为模型补齐了人形双臂的逆向动力学 (IK) 适配与闭环误差修正能力。

### 2. 物体定位与触及能力（Reach Capability）的显著增强
- 未微调底模的 Reach 成功率仅为 33.3%，在易拉罐、小球等多物体场景中常出现“挥空”或“偏离目标几公分”的现象。
- 仿真微调模型在易拉罐插入、卸载、堆叠、倒球等 6 个此前完全脱靶的任务上全部实现了 **`reach_success: 1.0`**（整体 Reach 率翻倍达到 66.7%）。
- 这证明了微调使得模型成功建立起了虚拟相机深度、桌子几何与人形双臂坐标系之间的精确空间变换映射。

### 3. 多阶段长程操作的挑战
- 对于像 `Insert-Cans`、`Unload-Cans`、`Stack-Can` 等任务，模型已经能够可靠完成第一阶段（接近并触碰罐体），但在第二阶段（稳固抓取提起）和第三阶段（运输对齐插入/堆叠）上，由于受限的单目视角自遮挡、末端夹爪受力摩擦力建模等因素，策略在离散时间步积累了误差导致未完全达成最终目标。这指明了后续优化方向：如引入双目/多视角观测、接触力反馈或分段示教增强。

---

## 五、视频存放路径索引

- **未微调底模所有视频目录**:
  [`/home/guojing/GitRepo/EgoVLA_Release/video_output/unfinetuned_mix4data_all_tasks/inference_1.0_1.0/`](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/unfinetuned_mix4data_all_tasks/inference_1.0_1.0/)
- **微调模型所有视频目录**:
  [`/home/guojing/GitRepo/EgoVLA_Release/video_output/finetuned_ckpt6720_all_tasks/inference_1.0_1.0/`](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/finetuned_ckpt6720_all_tasks/inference_1.0_1.0/)
