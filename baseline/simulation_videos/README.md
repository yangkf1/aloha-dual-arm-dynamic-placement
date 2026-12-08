# ALOHA 双臂仿真录像

从 [逐条播放与验收清单](catalog.md) 打开 17 个阶段的 127 段 MP4。每段从仿真开始录到放置或退出后，按实时时间播放，左侧是主侧视，右侧是同步俯视和端视。录像使用 H.264，无旁白。索引中的阶段名和部分文件名沿用历史编号，便于对应旧任务。

## 统一场景与控制器

- 历史第 1、2 组保留原协议。第 3～17 组按下述视觉与电机反馈协议复录。搬运候选需通过双臂逆运动学及箱体、双臂的预测净空检查。
- 常规移动托盘沿横向独立往返，行程约 244 mm，巡航速度按固定种子在 25–32 mm/s 内变化。第 14 组增加快速横移和低速对接区间，第 15 组使用连续横移。两组三个球独立运动，黄色球升降约 130 mm。机器人释放后继续录制，目标和障碍在仿真侧持续驱动。
- 模型移除了挡视线的外框，保留操作台、承重托盘和对放置有约束的托盘导向边。静态工况用于检验基础动作。关节延迟、失观、冲击等对照可以在统一场景里观察到保护行为。
- 历史编号、种子和相应的扰动或策略限制保留用于追踪。部分历史策略和事件时序已随复录调整。例如 `ignore` 现在也执行碰撞检查，`wait` 将选路限制在直行候选，`frozen` 和 `frozen_target` 保持控制目标冻结而实体托盘继续移动。旧统计实验和图表仍对应各自原始协议。

## 视觉与电机反馈协议

第 3～17 组的控制器使用 RGB-D 和机械臂自身的关节、夹爪电机数据。箱体、把手、托盘和障碍的几何由渲染画面拟合，短时速度由最近的观测估计。表面颜色用于识别物体类别。场景的移动计划、扰动、接触和真实位置由仿真侧保存，控制器从独立的机械臂模型求取运动学和预测净空。

搬运期间，后台规划器并行比较 Ruckig 候选。新候选从当前轨迹的预计接入状态出发，最小化预计剩余时间、路段长度、偏航误差、净空惩罚及换路代价之和。最优性以当次可行候选和短时预测为限。局部候选全部不可行时，受限 RRT* 搜索补充绕行候选。视觉失效和预测净空不足记录为保护事件。规划耗时为录制环境测得的实时时间，视频时间为仿真时间。三球场景采用青色导向边，便于从画面区分黄色球与托盘导向面。

第 17 组固定六个环境种子。托盘的速度和方向、球体沿各轴的运动速度由仿真环境分别更新。控制器根据最近画面估计短时运动。六轮全部列入验收。接触和放置误差由仿真侧独立核对。

```bash
MUJOCO_GL=egl python -B simulation_videos/remake.py --output replay_advanced --stages 11 12 13 14 15 16 17 --jobs 4
```

## 第 16 阶段扩大障碍运动范围

黄球球心在 25.0 mm 至 375.24 mm 之间平滑升降，同时持续水平运动。峰值高度比双臂初始夹爪末端高 50 mm。紫球的 X、Y、Z 行程为 250 × 72 × 0 mm，红球为 104 × 60 × 0 mm。相较第 15 阶段，紫球的 Y 行程和红球的 X 行程采用 2 倍，其余行程按 2.5 倍计算。两球原来的 Z 行程为 0。三个小球保留此前各轴的峰值速度，托盘继续以原来的驱动往返。

双臂从开始搬运就瞄准移动托盘的预计落点，同时检查绕行路径对小球、箱体和双臂的净空。搬运途中根据视觉更新落点，一旦满足对位条件便转入对准和下放。遇到不可达或观测缺失时，日志会记录保护退让或制动。三轮采用同一种子与水平初始位置，黄球球心的初始高度分别为 25.0、200.12 和 375.24 mm。

- [黄球从底部开始](16_expanded_obstacle_motion/expanded_obstacle_motion__yellow_bottom.mp4) · [验收数据](16_expanded_obstacle_motion/expanded_obstacle_motion__yellow_bottom.json)
- [黄球从中部开始](16_expanded_obstacle_motion/expanded_obstacle_motion__yellow_middle.mp4) · [验收数据](16_expanded_obstacle_motion/expanded_obstacle_motion__yellow_middle.json)
- [黄球从顶部开始](16_expanded_obstacle_motion/expanded_obstacle_motion__yellow_top.mp4) · [验收数据](16_expanded_obstacle_motion/expanded_obstacle_motion__yellow_top.json)

```bash
MUJOCO_GL=egl python -B simulation_videos/remake.py --output replay_stage16 --stages 16 --jobs 1
```

## 逐条复查

每个 MP4 旁的 JSON 提供该轮结果和参数。[CSV 索引](index.csv)汇总关键数据，[整体复审结果](audit.json)记录通过数、保护退出和路径核对次数。`trials/` 内存放每轮的候选代价、短时碰撞检查、逐帧位姿与接触记录。`success=false` 表示该轮退出或未达到放置判据，具体阶段和原因查看同名 JSON。移动托盘按相对位姿和接触检查放置结果。`legacy_static_seat_check` 含相对于地面的静止阈值，供追溯旧记录。验收脚本逐段解码，并依据逐帧日志复算选路和测量结尾运动。搬运停顿按箱体速度连续至少 0.15 秒低于 5 mm/s 统计。

本页命令从 `baseline/` 目录运行。环境见[部署说明](../README.md)，另需带 `libx264` 的 FFmpeg。Linux 无桌面时设置 `MUJOCO_GL=egl`。可用 `--stages 13 14 15 16` 筛选阶段，或以 `--clip 阶段目录/文件名` 生成一条（文件名省略 `.mp4`）。资源有限时可降低 `--jobs`。

```bash
python -B simulation_videos/remake.py --output replays --jobs 4
python -B simulation_videos/remake.py --output replays --audit-only --jobs 4
```
