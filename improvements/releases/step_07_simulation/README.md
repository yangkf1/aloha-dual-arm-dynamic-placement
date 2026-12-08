# 第七步录像与验收

冻结版正式盲测通过 11/12。此次从 23 个录像候选中收录 21 段重新评分通过的仿真。
同一目录保存 MP4、逐帧数据、碰撞记录、选路决策和放置评分。视频按仿真时间 30 帧每秒播放。
逐轮仿真使用相同工况的种子和初态。控制器在线读取 RGB-D 和电机反馈来估计目标、预测障碍并滚动规划。

## 各组进展

- 第 15 组让托盘持续横移，并在搬运中同时朝托盘推进和避让三颗移动小球。
- 第 16 组扩大障碍运动范围，覆盖黄球从底部、中部和顶部起步。评分文件记录黄球峰值及各球实际行程。
- 第 17 组按随机种子改变障碍和托盘运动，覆盖固定回归与独立盲测。控制器从相机和电机在线获得信息。

## 录像索引

| 工况 | 来源 | 录像 | 同轮评分 | 最终平面误差 | 开爪期托盘移动 |
|---|---|---|---|---:|---:|
| 15_continuous_lateral_three_views/continuous_lateral_tray__adaptive__trial_01 | 固定回归 | [播放](cases/15_continuous_lateral_three_views/continuous_lateral_tray__adaptive__trial_01/placement.mp4) | [结果](cases/15_continuous_lateral_three_views/continuous_lateral_tray__adaptive__trial_01/summary.json) | 3.42 mm | 9.48 mm |
| 15_continuous_lateral_three_views/continuous_lateral_tray__adaptive__trial_02 | 固定回归 | [播放](cases/15_continuous_lateral_three_views/continuous_lateral_tray__adaptive__trial_02/placement.mp4) | [结果](cases/15_continuous_lateral_three_views/continuous_lateral_tray__adaptive__trial_02/summary.json) | 5.66 mm | 15.53 mm |
| 15_continuous_lateral_three_views/continuous_lateral_tray__adaptive__trial_03 | 固定回归 | [播放](cases/15_continuous_lateral_three_views/continuous_lateral_tray__adaptive__trial_03/placement.mp4) | [结果](cases/15_continuous_lateral_three_views/continuous_lateral_tray__adaptive__trial_03/summary.json) | 3.80 mm | 16.56 mm |
| 16_expanded_obstacle_motion/expanded_obstacle_motion__yellow_bottom | 固定回归 | [播放](cases/16_expanded_obstacle_motion/expanded_obstacle_motion__yellow_bottom/placement.mp4) | [结果](cases/16_expanded_obstacle_motion/expanded_obstacle_motion__yellow_bottom/summary.json) | 3.07 mm | 11.85 mm |
| 16_expanded_obstacle_motion/expanded_obstacle_motion__yellow_middle | 固定回归 | [播放](cases/16_expanded_obstacle_motion/expanded_obstacle_motion__yellow_middle/placement.mp4) | [结果](cases/16_expanded_obstacle_motion/expanded_obstacle_motion__yellow_middle/summary.json) | 2.06 mm | 14.80 mm |
| 17_unseen_motion_validation/formal__trial_02 | 正式盲测 | [播放](cases/17_unseen_motion_validation/formal__trial_02/placement.mp4) | [结果](cases/17_unseen_motion_validation/formal__trial_02/summary.json) | 9.03 mm | 8.09 mm |
| 17_unseen_motion_validation/formal__trial_03 | 正式盲测 | [播放](cases/17_unseen_motion_validation/formal__trial_03/placement.mp4) | [结果](cases/17_unseen_motion_validation/formal__trial_03/summary.json) | 0.60 mm | 2.37 mm |
| 17_unseen_motion_validation/formal__trial_04 | 正式盲测 | [播放](cases/17_unseen_motion_validation/formal__trial_04/placement.mp4) | [结果](cases/17_unseen_motion_validation/formal__trial_04/summary.json) | 8.72 mm | 5.22 mm |
| 17_unseen_motion_validation/formal__trial_05 | 正式盲测 | [播放](cases/17_unseen_motion_validation/formal__trial_05/placement.mp4) | [结果](cases/17_unseen_motion_validation/formal__trial_05/summary.json) | 5.17 mm | 10.92 mm |
| 17_unseen_motion_validation/formal__trial_06 | 正式盲测 | [播放](cases/17_unseen_motion_validation/formal__trial_06/placement.mp4) | [结果](cases/17_unseen_motion_validation/formal__trial_06/summary.json) | 3.46 mm | 4.00 mm |
| 17_unseen_motion_validation/formal__trial_07 | 正式盲测 | [播放](cases/17_unseen_motion_validation/formal__trial_07/placement.mp4) | [结果](cases/17_unseen_motion_validation/formal__trial_07/summary.json) | 2.49 mm | 10.84 mm |
| 17_unseen_motion_validation/formal__trial_08 | 正式盲测 | [播放](cases/17_unseen_motion_validation/formal__trial_08/placement.mp4) | [结果](cases/17_unseen_motion_validation/formal__trial_08/summary.json) | 7.57 mm | 5.51 mm |
| 17_unseen_motion_validation/formal__trial_09 | 正式盲测 | [播放](cases/17_unseen_motion_validation/formal__trial_09/placement.mp4) | [结果](cases/17_unseen_motion_validation/formal__trial_09/summary.json) | 7.35 mm | 16.57 mm |
| 17_unseen_motion_validation/formal__trial_10 | 正式盲测 | [播放](cases/17_unseen_motion_validation/formal__trial_10/placement.mp4) | [结果](cases/17_unseen_motion_validation/formal__trial_10/summary.json) | 5.20 mm | 4.98 mm |
| 17_unseen_motion_validation/formal__trial_11 | 正式盲测 | [播放](cases/17_unseen_motion_validation/formal__trial_11/placement.mp4) | [结果](cases/17_unseen_motion_validation/formal__trial_11/summary.json) | 4.52 mm | 6.67 mm |
| 17_unseen_motion_validation/formal__trial_12 | 正式盲测 | [播放](cases/17_unseen_motion_validation/formal__trial_12/placement.mp4) | [结果](cases/17_unseen_motion_validation/formal__trial_12/summary.json) | 3.59 mm | 3.78 mm |
| 17_unseen_motion_validation/unseen_motion__trial_01 | 固定回归 | [播放](cases/17_unseen_motion_validation/unseen_motion__trial_01/placement.mp4) | [结果](cases/17_unseen_motion_validation/unseen_motion__trial_01/summary.json) | 4.13 mm | 5.35 mm |
| 17_unseen_motion_validation/unseen_motion__trial_03 | 固定回归 | [播放](cases/17_unseen_motion_validation/unseen_motion__trial_03/placement.mp4) | [结果](cases/17_unseen_motion_validation/unseen_motion__trial_03/summary.json) | 4.36 mm | 2.66 mm |
| 17_unseen_motion_validation/unseen_motion__trial_04 | 固定回归 | [播放](cases/17_unseen_motion_validation/unseen_motion__trial_04/placement.mp4) | [结果](cases/17_unseen_motion_validation/unseen_motion__trial_04/summary.json) | 5.66 mm | 3.16 mm |
| 17_unseen_motion_validation/unseen_motion__trial_05 | 固定回归 | [播放](cases/17_unseen_motion_validation/unseen_motion__trial_05/placement.mp4) | [结果](cases/17_unseen_motion_validation/unseen_motion__trial_05/summary.json) | 2.05 mm | 10.77 mm |
| 17_unseen_motion_validation/unseen_motion__trial_06 | 固定回归 | [播放](cases/17_unseen_motion_validation/unseen_motion__trial_06/placement.mp4) | [结果](cases/17_unseen_motion_validation/unseen_motion__trial_06/summary.json) | 3.28 mm | 8.44 mm |

## 未收录的工况

- 16_expanded_obstacle_motion/expanded_obstacle_motion__yellow_top，placement was not verified within the execution budget，接触步数 0。
- 17_unseen_motion_validation/unseen_motion__trial_02，placement was not verified within the execution budget，接触步数 3912。
- 17_unseen_motion_validation/formal__trial_01 正式盲测未通过，placement was not verified within the execution budget，接触步数 0。

## 录制复跑失败日志

- 16_expanded_obstacle_motion/expanded_obstacle_motion__yellow_top · step_07_recording · 接触步数 0。 [同轮评分](recording_failures/step_07_recording/16_expanded_obstacle_motion/expanded_obstacle_motion__yellow_top/summary.json) · [保护日志](recording_failures/step_07_recording/16_expanded_obstacle_motion/expanded_obstacle_motion__yellow_top/safety.csv)
- 17_unseen_motion_validation/unseen_motion__trial_02 · step_07_recording · 接触步数 3912。 [同轮评分](recording_failures/step_07_recording/17_unseen_motion_validation/unseen_motion__trial_02/summary.json) · [保护日志](recording_failures/step_07_recording/17_unseen_motion_validation/unseen_motion__trial_02/safety.csv)
- 16_expanded_obstacle_motion/expanded_obstacle_motion__yellow_top · step_07_top_repeat · 接触步数 0。 [同轮评分](recording_failures/step_07_top_repeat/16_expanded_obstacle_motion/expanded_obstacle_motion__yellow_top/summary.json) · [保护日志](recording_failures/step_07_top_repeat/16_expanded_obstacle_motion/expanded_obstacle_motion__yellow_top/safety.csv)
- 17_unseen_motion_validation/unseen_motion__trial_02 · step_07_fixed17_repeat · 接触步数 3912。 [同轮评分](recording_failures/step_07_fixed17_repeat/17_unseen_motion_validation/unseen_motion__trial_02/summary.json) · [保护日志](recording_failures/step_07_fixed17_repeat/17_unseen_motion_validation/unseen_motion__trial_02/safety.csv)

## 证据

录像清单记录搬运和对位阶段中持续至少 0.15 秒、箱体速度低于 5 mm/s 的最长时段。
[正式验收报告](acceptance/report.json) · [失败阶段](acceptance/failure_analysis.json) · [冻结协议](acceptance/protocol.json) · [录像和复跑清单](catalog.json)
