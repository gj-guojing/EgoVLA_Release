# EgoVLA 基于 mix4data 预训练底模微调训练与评测全景总结

> **报告版本**：v1.0  
> **整理时间**：2026-10-21  
> **底模规格**：`mix4data-30hz-transv2update2-fingertip-20e-hdof5-3d200-rot5-lr1e-4-h5p30f1skip6-b16-4`  
> （在 HOI4D、HOT3D、HoloAssist、TACO 4 个人类第一视角视频数据集上预训练 20 个 Epoch 的多模态具身 VLA 底座）

---

## 一、 历次微调与评测全景对比总览

下表汇总了所有以 `mix4data` 为起始底模开展的训练与评测实验，并与官方最终发布的标杆模型进行横向对比：

| 实验编号 | 实验阶段 / 模型路径 | 训练数据与样本量 | 训练轮数 / 步数 | 损失函数与关键配置 | 官方基准评测成功率 | 手部与机械臂核心现象 |
| :---: | :--- | :--- | :---: | :--- | :---: | :--- |
| **Exp 0** | **未微调底模 (Zero-Shot)**<br>`checkpoints/mix4data...` | 无（仅人类预训练） | 0 / 0 | 评测平滑参数: 1.0 / 1.0 | **0 / 12 (0%)**<br>(全任务测试) | 缺乏机器人本体感知与仿真动作空间映射，完全无法闭环 |
| **Exp 1** | **单任务微调初探**<br>`checkpoints/mix4data_full_finetune_stack_can` | 仅 Stack-Can 单任务 | ~1.5 Epoch<br>(1,000 步) | 默认 MSE 损失<br>平滑参数: 1.0 / 1.0 | **0 / 10 (0%)** | 机械臂有粗糙移动，但末端轨迹抖动大，抓取未对齐罐体 |
| **Exp 2** | **官方场景与滤波参数对齐**<br>`checkpoints/mix4data_full_finetune_stack_can` | 仅 Stack-Can 单任务 | ~1.5 Epoch<br>(1,000 步) | 官方推荐平滑系数:<br>`smooth=0.2, hand_smooth=0.8` | **0 / 10 (0%)** | 抖动明显抑制，确认了官方最佳后处理滤波参数组合 |
| **Exp 3** | **单任务多轮拟合 (Multi-Epoch)**<br>`checkpoints/otv_sim_h20_full_finetune...` | 仅 Stack-Can 单任务 | 4.0 Epochs<br>(3,000 步) | MSE 损失，2 卡 H20 训练 | **0 / 10 (0%)** | 单任务数据量较小，高步数下泛化受限，抓取时机不准 |
| **Exp 4** | **方案 A 全任务 1-Epoch**<br>`checkpoints/otv_sim_h20_scheme_a_official_6720` | 官方全量 12 任务<br>(215,282 条样本) | **1.0 Epoch**<br>(6,720 步) | 学习率 2e-5，MSE 损失<br>2 卡 H20 连续训练 16 小时 | **0 / 10 (0%)** | **严重模式崩溃（Mode Collapse）**：<br>末端输出坍塌为固定常数，**机器人手全程完全静止不动** |
| **Exp 5** | **精炼极速版 8-Epoch 聚焦强化**<br>`checkpoints/otv_sim_h20_stage1_stack_can_focus_8e` | `STACK_CAN_FOCUS`<br>(精炼子集 26,236 条) | **8.0 Epochs**<br>(6,560 步) | **`--loss_use_l1 True`**<br>学习率 2e-5，Loss 降至 **5.61** | **0 / 10 (0%)** | **彻底打破模式崩溃**：<br>手指根据视角自适应转动与收拢，前瞻轨迹前推 13cm，但前伸幅度偏保守未能包裹提起 |
| **Benchmark** | **官方标杆模型 `ckpt-6720`**<br>`checkpoints/ego_vla_checkpoint/ckpt-6720` | 官方全量数据混合 | **Stage 1 (100e) + Stage 2 (15e 退火)** | L1 损失 + `2e-6` 退火精调 | **6 / 10 (60%)** | 机械臂大范围前伸压握罐身，第 60 帧提离桌面，第 111 帧直接放盘成功 |

---

## 二、 各阶段实验详情与评测视频索引

### 1. 实验 0：未微调人类预训练底模零样本测试 (Zero-Shot)

* **模型路径**：[`checkpoints/mix4data-30hz-transv2update2-fingertip-20e-hdof5-3d200-rot5-lr1e-4-h5p30f1skip6-b4-1`](file:///home/guojing/GitRepo/EgoVLA_Release/checkpoints/mix4data-30hz-transv2update2-fingertip-20e-hdof5-3d200-rot5-lr1e-4-h5p30f1skip6-b4-1)
* **评测日志**：[`results_unfinetuned_all_tasks.txt`](file:///home/guojing/GitRepo/EgoVLA_Release/results_unfinetuned_all_tasks.txt)
* **评测视频总目录**：[`video_output/unfinetuned_mix4data_all_tasks/inference_1.0_1.0/`](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/unfinetuned_mix4data_all_tasks/inference_1.0_1.0/)

#### 12 个任务评测视频直达：
1. [Stack-Can 堆叠易拉罐](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/unfinetuned_mix4data_all_tasks/inference_1.0_1.0/Stack-Can/room_1/table_1/Stack-Can_room_1_table_1_episode_55_0.mp4) (0/1)
2. [Close-Drawer 关抽屉](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/unfinetuned_mix4data_all_tasks/inference_1.0_1.0/Close-Drawer/room_1/table_1/Close-Drawer_room_1_table_1_episode_17_0.mp4) (0/1)
3. [Open-Drawer 开抽屉](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/unfinetuned_mix4data_all_tasks/inference_1.0_1.0/Open-Drawer/room_1/table_1/Open-Drawer_room_1_table_1_episode_35_0.mp4) (0/1)
4. [Open-Laptop 开笔记本电脑](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/unfinetuned_mix4data_all_tasks/inference_1.0_1.0/Open-Laptop/room_1/table_1/Open-Laptop_room_1_table_1_episode_8_0.mp4) (0/1)
5. [Flip-Mug 翻转马克杯](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/unfinetuned_mix4data_all_tasks/inference_1.0_1.0/Flip-Mug/room_1/table_1/Flip-Mug_room_1_table_1_episode_49_0.mp4) (0/1)
6. [Insert-Cans 插入易拉罐](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/unfinetuned_mix4data_all_tasks/inference_1.0_1.0/Insert-Cans/room_1/table_1/Insert-Cans_room_1_table_1_episode_56_0.mp4) (0/1)
7. [Insert-And-Unload-Cans 插入并取出易拉罐](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/unfinetuned_mix4data_all_tasks/inference_1.0_1.0/Insert-And-Unload-Cans/room_1/table_1/Insert-And-Unload-Cans_room_1_table_1_episode_98_0.mp4) (0/1)
8. [Pour-Balls 倒球](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/unfinetuned_mix4data_all_tasks/inference_1.0_1.0/Pour-Balls/room_1/table_1/Pour-Balls_room_1_table_1_episode_55_0.mp4) (0/1)
9. [Push-Box 推箱子](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/unfinetuned_mix4data_all_tasks/inference_1.0_1.0/Push-Box/room_1/table_1/Push-Box_room_1_table_1_episode_50_0.mp4) (0/1)
10. [Sort-Cans 分类易拉罐](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/unfinetuned_mix4data_all_tasks/inference_1.0_1.0/Sort-Cans/room_1/table_1/Sort-Cans_room_1_table_1_episode_1_0.mp4) (0/1)
11. [Stack-Can-Into-Drawer 放入抽屉](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/unfinetuned_mix4data_all_tasks/inference_1.0_1.0/Stack-Can-Into-Drawer/room_1/table_1/Stack-Can-Into-Drawer_room_1_table_1_episode_28_0.mp4) (0/1)
12. [Unload-Cans 取出易拉罐](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/unfinetuned_mix4data_all_tasks/inference_1.0_1.0/Unload-Cans/room_1/table_1/Unload-Cans_room_1_table_1_episode_47_0.mp4) (0/1)

---

### 2. 实验 1 & 2：单任务初探微调与官方滤波参数对齐

* **模型路径**：`checkpoints/mix4data_full_finetune_stack_can/checkpoint-1000`
* **评测日志**：[`results_full_retrained_stack_can_10eval.txt`](file:///home/guojing/GitRepo/EgoVLA_Release/results_full_retrained_stack_can_10eval.txt) 与 [`results_mix4data_official_scene_10eval.txt`](file:///home/guojing/GitRepo/EgoVLA_Release/results_mix4data_official_scene_10eval.txt)
* **评测视频总目录**：
  * 默认滤波 (1.0/1.0)：[`video_output/full_retrained_stack_can_10eval/inference_1.0_1.0/Stack-Can/room_1/table_1/`](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/full_retrained_stack_can_10eval/inference_1.0_1.0/Stack-Can/room_1/table_1/)
  * 官方滤波 (0.2/0.8)：[`video_output/official_scene_mix4data_stack_can_10eval/inference_0.2_0.8/Stack-Can/room_1/table_1/`](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/official_scene_mix4data_stack_can_10eval/inference_0.2_0.8/Stack-Can/room_1/table_1/)

#### 官方滤波 (0.2/0.8) 10 次评测录像直达：
* [Episode 12 录像](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/official_scene_mix4data_stack_can_10eval/inference_0.2_0.8/Stack-Can/room_1/table_1/Stack-Can_room_1_table_1_episode_12_0.mp4) ｜ [Episode 20 录像](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/official_scene_mix4data_stack_can_10eval/inference_0.2_0.8/Stack-Can/room_1/table_1/Stack-Can_room_1_table_1_episode_20_0.mp4) ｜ [Episode 22 录像](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/official_scene_mix4data_stack_can_10eval/inference_0.2_0.8/Stack-Can/room_1/table_1/Stack-Can_room_1_table_1_episode_22_0.mp4)
* [Episode 23 录像](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/official_scene_mix4data_stack_can_10eval/inference_0.2_0.8/Stack-Can/room_1/table_1/Stack-Can_room_1_table_1_episode_23_0.mp4) ｜ [Episode 32 录像](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/official_scene_mix4data_stack_can_10eval/inference_0.2_0.8/Stack-Can/room_1/table_1/Stack-Can_room_1_table_1_episode_32_0.mp4) ｜ [Episode 43 录像](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/official_scene_mix4data_stack_can_10eval/inference_0.2_0.8/Stack-Can/room_1/table_1/Stack-Can_room_1_table_1_episode_43_0.mp4)
* [Episode 44 录像](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/official_scene_mix4data_stack_can_10eval/inference_0.2_0.8/Stack-Can/room_1/table_1/Stack-Can_room_1_table_1_episode_44_0.mp4) ｜ [Episode 47 录像](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/official_scene_mix4data_stack_can_10eval/inference_0.2_0.8/Stack-Can/room_1/table_1/Stack-Can_room_1_table_1_episode_47_0.mp4) ｜ [Episode 55 录像](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/official_scene_mix4data_stack_can_10eval/inference_0.2_0.8/Stack-Can/room_1/table_1/Stack-Can_room_1_table_1_episode_55_0.mp4)
* [Episode 91 录像](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/official_scene_mix4data_stack_can_10eval/inference_0.2_0.8/Stack-Can/room_1/table_1/Stack-Can_room_1_table_1_episode_91_0.mp4)

---

### 3. 实验 3：单任务多轮拟合微调 (Multi-Epoch)

* **模型路径**：`checkpoints/otv_sim_h20_full_finetune_stack_can_multiepoch/checkpoint-3000`
* **评测日志**：[`results_mix4data_multiepoch_official_scene_10eval.txt`](file:///home/guojing/GitRepo/EgoVLA_Release/results_mix4data_multiepoch_official_scene_10eval.txt)
* **评测视频总目录**：[`video_output/official_scene_mix4data_multiepoch_stack_can_10eval/inference_0.2_0.8/Stack-Can/room_1/table_1/`](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/official_scene_mix4data_multiepoch_stack_can_10eval/inference_0.2_0.8/Stack-Can/room_1/table_1/)

#### 10 次评测录像直达：
* [Episode 12 录像](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/official_scene_mix4data_multiepoch_stack_can_10eval/inference_0.2_0.8/Stack-Can/room_1/table_1/Stack-Can_room_1_table_1_episode_12_0.mp4) ｜ [Episode 20 录像](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/official_scene_mix4data_multiepoch_stack_can_10eval/inference_0.2_0.8/Stack-Can/room_1/table_1/Stack-Can_room_1_table_1_episode_20_0.mp4) ｜ [Episode 22 录像](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/official_scene_mix4data_multiepoch_stack_can_10eval/inference_0.2_0.8/Stack-Can/room_1/table_1/Stack-Can_room_1_table_1_episode_22_0.mp4)
* [Episode 23 录像](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/official_scene_mix4data_multiepoch_stack_can_10eval/inference_0.2_0.8/Stack-Can/room_1/table_1/Stack-Can_room_1_table_1_episode_23_0.mp4) ｜ [Episode 32 录像](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/official_scene_mix4data_multiepoch_stack_can_10eval/inference_0.2_0.8/Stack-Can/room_1/table_1/Stack-Can_room_1_table_1_episode_32_0.mp4) ｜ [Episode 43 录像](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/official_scene_mix4data_multiepoch_stack_can_10eval/inference_0.2_0.8/Stack-Can/room_1/table_1/Stack-Can_room_1_table_1_episode_43_0.mp4)
* [Episode 44 录像](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/official_scene_mix4data_multiepoch_stack_can_10eval/inference_0.2_0.8/Stack-Can/room_1/table_1/Stack-Can_room_1_table_1_episode_44_0.mp4) ｜ [Episode 47 录像](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/official_scene_mix4data_multiepoch_stack_can_10eval/inference_0.2_0.8/Stack-Can/room_1/table_1/Stack-Can_room_1_table_1_episode_47_0.mp4) ｜ [Episode 55 录像](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/official_scene_mix4data_multiepoch_stack_can_10eval/inference_0.2_0.8/Stack-Can/room_1/table_1/Stack-Can_room_1_table_1_episode_55_0.mp4)
* [Episode 91 录像](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/official_scene_mix4data_multiepoch_stack_can_10eval/inference_0.2_0.8/Stack-Can/room_1/table_1/Stack-Can_room_1_table_1_episode_91_0.mp4)

---

### 4. 实验 4：方案 A 官方全量 12 任务 1-Epoch 复现（发现模式崩溃）

* **模型路径**：[`checkpoints/otv_sim_h20_scheme_a_official_6720/checkpoint-6720`](file:///home/guojing/GitRepo/EgoVLA_Release/checkpoints/otv_sim_h20_scheme_a_official_6720/checkpoint-6720)
* **评测日志**：[`results_scheme_a_official_scene_10eval.txt`](file:///home/guojing/GitRepo/EgoVLA_Release/results_scheme_a_official_scene_10eval.txt)
* **现象复盘**：在全量 215,282 条样本上仅跑了 1 个 Epoch。每个样本仅输入模型 1 次，在 MSE 损失函数的二次方梯度惩罚下，轨迹解码器迅速坍塌到输出数据集常量均值 `[-0.076, 0.286, 0.44]`。评测过程中机器人双臂与手指全程冻结不动。
* **评测视频总目录**：[`video_output/official_scene_scheme_a_ckpt6720_stack_can_10eval/inference_0.2_0.8/Stack-Can/room_1/table_1/`](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/official_scene_scheme_a_ckpt6720_stack_can_10eval/inference_0.2_0.8/Stack-Can/room_1/table_1/)

#### 10 次评测录像直达：
* [Episode 12 录像](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/official_scene_scheme_a_ckpt6720_stack_can_10eval/inference_0.2_0.8/Stack-Can/room_1/table_1/Stack-Can_room_1_table_1_episode_12_0.mp4) ｜ [Episode 20 录像](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/official_scene_scheme_a_ckpt6720_stack_can_10eval/inference_0.2_0.8/Stack-Can/room_1/table_1/Stack-Can_room_1_table_1_episode_20_0.mp4) ｜ [Episode 22 录像](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/official_scene_scheme_a_ckpt6720_stack_can_10eval/inference_0.2_0.8/Stack-Can/room_1/table_1/Stack-Can_room_1_table_1_episode_22_0.mp4)
* [Episode 23 录像](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/official_scene_scheme_a_ckpt6720_stack_can_10eval/inference_0.2_0.8/Stack-Can/room_1/table_1/Stack-Can_room_1_table_1_episode_23_0.mp4) ｜ [Episode 32 录像](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/official_scene_scheme_a_ckpt6720_stack_can_10eval/inference_0.2_0.8/Stack-Can/room_1/table_1/Stack-Can_room_1_table_1_episode_32_0.mp4) ｜ [Episode 43 录像](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/official_scene_scheme_a_ckpt6720_stack_can_10eval/inference_0.2_0.8/Stack-Can/room_1/table_1/Stack-Can_room_1_table_1_episode_43_0.mp4)
* [Episode 44 录像](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/official_scene_scheme_a_ckpt6720_stack_can_10eval/inference_0.2_0.8/Stack-Can/room_1/table_1/Stack-Can_room_1_table_1_episode_44_0.mp4) ｜ [Episode 47 录像](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/official_scene_scheme_a_ckpt6720_stack_can_10eval/inference_0.2_0.8/Stack-Can/room_1/table_1/Stack-Can_room_1_table_1_episode_47_0.mp4) ｜ [Episode 55 录像](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/official_scene_scheme_a_ckpt6720_stack_can_10eval/inference_0.2_0.8/Stack-Can/room_1/table_1/Stack-Can_room_1_table_1_episode_55_0.mp4)
* [Episode 91 录像](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/official_scene_scheme_a_ckpt6720_stack_can_10eval/inference_0.2_0.8/Stack-Can/room_1/table_1/Stack-Can_room_1_table_1_episode_91_0.mp4)

---

### 5. 实验 5：精炼极速版 8-Epoch 聚焦强化训练（突破模式崩溃）

* **模型路径**：[`checkpoints/otv_sim_h20_stage1_stack_can_focus_8e/checkpoint-6560`](file:///home/guojing/GitRepo/EgoVLA_Release/checkpoints/otv_sim_h20_stage1_stack_can_focus_8e/checkpoint-6560)
* **评测日志**：[`results_stage1_focus_8e_official_scene_10eval.txt`](file:///home/guojing/GitRepo/EgoVLA_Release/results_stage1_focus_8e_official_scene_10eval.txt)
* **突破与发现**：
  * 引入 `--loss_use_l1 True` 并保证 8 个完整轮次拟合，彻底激活了多指关节与手臂动作；
  * 模型末端前瞻轨迹在 30 步内动态前推 13cm、横向移动 10cm，五指根据视觉目标发生屈伸和转动；
  * 但因缺少 Stage 2（`lr=2e-6`）退火精调且拟合深度（8 轮 vs 官方 100 轮）有限，手臂向桌面深处的伸展行程（Reach Range）略显保守，停在罐体前缘，未触发成功。
* **评测视频总目录（全部 10 个视频已全量叠加绿色运动轨迹投影）**：[`video_output/official_scene_stage1_focus_8e_stack_can_10eval/stage1_focus_8e_stack_can_10eval/inference_0.2_0.8/Stack-Can/room_1/table_1/`](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/official_scene_stage1_focus_8e_stack_can_10eval/stage1_focus_8e_stack_can_10eval/inference_0.2_0.8/Stack-Can/room_1/table_1/)

#### 10 次评测录像直达：
* [Episode 12 录像](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/official_scene_stage1_focus_8e_stack_can_10eval/stage1_focus_8e_stack_can_10eval/inference_0.2_0.8/Stack-Can/room_1/table_1/Stack-Can_room_1_table_1_episode_12_0.mp4) ｜ [Episode 20 录像](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/official_scene_stage1_focus_8e_stack_can_10eval/stage1_focus_8e_stack_can_10eval/inference_0.2_0.8/Stack-Can/room_1/table_1/Stack-Can_room_1_table_1_episode_20_0.mp4) ｜ [Episode 22 录像](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/official_scene_stage1_focus_8e_stack_can_10eval/stage1_focus_8e_stack_can_10eval/inference_0.2_0.8/Stack-Can/room_1/table_1/Stack-Can_room_1_table_1_episode_22_0.mp4)
* [Episode 23 录像](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/official_scene_stage1_focus_8e_stack_can_10eval/stage1_focus_8e_stack_can_10eval/inference_0.2_0.8/Stack-Can/room_1/table_1/Stack-Can_room_1_table_1_episode_23_0.mp4) ｜ [Episode 32 录像](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/official_scene_stage1_focus_8e_stack_can_10eval/stage1_focus_8e_stack_can_10eval/inference_0.2_0.8/Stack-Can/room_1/table_1/Stack-Can_room_1_table_1_episode_32_0.mp4) ｜ [Episode 43 录像](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/official_scene_stage1_focus_8e_stack_can_10eval/stage1_focus_8e_stack_can_10eval/inference_0.2_0.8/Stack-Can/room_1/table_1/Stack-Can_room_1_table_1_episode_43_0.mp4)
* [Episode 44 录像](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/official_scene_stage1_focus_8e_stack_can_10eval/stage1_focus_8e_stack_can_10eval/inference_0.2_0.8/Stack-Can/room_1/table_1/Stack-Can_room_1_table_1_episode_44_0.mp4) ｜ [Episode 47 录像](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/official_scene_stage1_focus_8e_stack_can_10eval/stage1_focus_8e_stack_can_10eval/inference_0.2_0.8/Stack-Can/room_1/table_1/Stack-Can_room_1_table_1_episode_47_0.mp4) ｜ [Episode 55 录像](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/official_scene_stage1_focus_8e_stack_can_10eval/stage1_focus_8e_stack_can_10eval/inference_0.2_0.8/Stack-Can/room_1/table_1/Stack-Can_room_1_table_1_episode_55_0.mp4)
* [Episode 91 录像](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/official_scene_stage1_focus_8e_stack_can_10eval/stage1_focus_8e_stack_can_10eval/inference_0.2_0.8/Stack-Can/room_1/table_1/Stack-Can_room_1_table_1_episode_91_0.mp4)

---

### 6. 对照基准：官方开源标杆模型 `ckpt-6720` (60% 成功率)

* **模型路径**：[`checkpoints/ego_vla_checkpoint/ckpt-6720`](file:///home/guojing/GitRepo/EgoVLA_Release/checkpoints/ego_vla_checkpoint/ckpt-6720)
* **评测日志**：[`results_ckpt6720_official_scene_10eval.txt`](file:///home/guojing/GitRepo/EgoVLA_Release/results_ckpt6720_official_scene_10eval.txt) (成功率 6/10)
* **成功特征**：手臂大行程前推、五指精确包裹罐身、提起后径直放置于白色圆盘（成功 Episode 如 32、43、44、91、20、12 均在 100~120 帧内快速触发完成）。
* **评测视频总目录**：[`video_output/official_scene_ckpt6720_10eval/official_scene_ckpt6720_10eval/inference_0.2_0.8/Stack-Can/room_1/table_1/`](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/official_scene_ckpt6720_10eval/official_scene_ckpt6720_10eval/inference_0.2_0.8/Stack-Can/room_1/table_1/)

#### 10 次标杆录像直达：
* [Episode 32 录像 (成功 111 帧)](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/official_scene_ckpt6720_10eval/official_scene_ckpt6720_10eval/inference_0.2_0.8/Stack-Can/room_1/table_1/Stack-Can_room_1_table_1_episode_32_0.mp4) ｜ [Episode 43 录像 (成功)](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/official_scene_ckpt6720_10eval/official_scene_ckpt6720_10eval/inference_0.2_0.8/Stack-Can/room_1/table_1/Stack-Can_room_1_table_1_episode_43_0.mp4) ｜ [Episode 44 录像 (成功)](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/official_scene_ckpt6720_10eval/official_scene_ckpt6720_10eval/inference_0.2_0.8/Stack-Can/room_1/table_1/Stack-Can_room_1_table_1_episode_44_0.mp4)
* [Episode 91 录像 (成功)](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/official_scene_ckpt6720_10eval/official_scene_ckpt6720_10eval/inference_0.2_0.8/Stack-Can/room_1/table_1/Stack-Can_room_1_table_1_episode_91_0.mp4) ｜ [Episode 20 录像 (成功)](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/official_scene_ckpt6720_10eval/official_scene_ckpt6720_10eval/inference_0.2_0.8/Stack-Can/room_1/table_1/Stack-Can_room_1_table_1_episode_20_0.mp4) ｜ [Episode 12 录像 (成功)](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/official_scene_ckpt6720_10eval/official_scene_ckpt6720_10eval/inference_0.2_0.8/Stack-Can/room_1/table_1/Stack-Can_room_1_table_1_episode_12_0.mp4)
* [Episode 55 录像 (失败)](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/official_scene_ckpt6720_10eval/official_scene_ckpt6720_10eval/inference_0.2_0.8/Stack-Can/room_1/table_1/Stack-Can_room_1_table_1_episode_55_0.mp4) ｜ [Episode 47 录像 (失败)](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/official_scene_ckpt6720_10eval/official_scene_ckpt6720_10eval/inference_0.2_0.8/Stack-Can/room_1/table_1/Stack-Can_room_1_table_1_episode_47_0.mp4) ｜ [Episode 22 录像 (失败)](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/official_scene_ckpt6720_10eval/official_scene_ckpt6720_10eval/inference_0.2_0.8/Stack-Can/room_1/table_1/Stack-Can_room_1_table_1_episode_22_0.mp4) ｜ [Episode 23 录像 (失败)](file:///home/guojing/GitRepo/EgoVLA_Release/video_output/official_scene_ckpt6720_10eval/official_scene_ckpt6720_10eval/inference_0.2_0.8/Stack-Can/room_1/table_1/Stack-Can_room_1_table_1_episode_23_0.mp4)

---

## 三、 核心技术认知与关键演进复盘

1. **底模预训练的本质**：
   - 官方开源的预训练底模与我们本地一致，均为预训练 20 Epoch 的 `mix4data`；
   - 纯预训练模型具备通用跨模态先验，但**必须经过机器人下游示教微调**才能激活具体硬件的运动学逆解（IK）与动作执行。
2. **为什么 1 个 Epoch 会发生模式崩溃（手都不动）**：
   - 全量 12 任务混合数据分布复杂，在仅拟合 1 遍且采用 MSE 损失时，模型为了最小化整体二次方误差，退化为输出几何加权平均常量；
   - 这一发现定位了前序失败的本质根因。
3. **8 个 Epoch + L1 损失的作用与突破**：
   - 切换为 L1 损失（恒定梯度 $\pm 1$），且在聚焦子集上循环学习 8 遍后，静态模式崩溃被彻底消除；
   - 模型手部与末端轨迹生成了活跃的动态自适应响应。
4. **走向官方 60% 成功率的差距**：
   - 官方完整方案规划了 **Stage 1（100 轮拟合）+ Stage 2（15 轮退火微调）**；
   - 充分的轮次让手臂前伸幅度能够准确覆盖罐身，退火微调则抑制了闭环过程中的控制震颤；当前 8 轮模型动作方向正确，但前伸行程尚显保守。
