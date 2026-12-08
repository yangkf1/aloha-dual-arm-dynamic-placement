# 双臂搬运改进工作区

这里用于开发和验收下一版。现有第 1～17 组录像、工况和控制器提供对照基线。 [当前基线与复跑说明](../baseline/simulation_videos/README.md)

| 目录 | 内容 |
|---|---|
| [`controller/`](controller/README.md) | 实时感知、跟踪、运动规划和动作控制。输入是 RGB-D 和机械臂电机数据。 |
| [`simulation/`](simulation/README.md) | MuJoCo 场景、相机和电机接口，以及试验环境的扰动。 |
| [`experiments/`](experiments/README.md) | 配对工况、策略配置、回归种子和正式验收的试验定义。 |
| [`evaluation/`](evaluation/README.md) | 真值评分、日志复审，以及录像与验收结果的对应检查。 |
| [`runs/`](runs/README.md) | 开发和验收运行的输出，包括逐帧日志、结果、录像及运行信息。 |
| [`releases/`](releases/README.md) | 验收完成后发布的录像索引和版本包。 |

## 从基线开始

在项目根目录安装依赖后，可以先复跑第 3 组的正常工况，把结果写入独立的运行目录。再次复跑时用新的输出目录，便于对照。

```bash
python -B baseline/simulation_videos/remake.py --output improvements/runs/baseline_smoke --clip 03_camera_localization/nominal
```

## 下一轮实验顺序

1. 确认第 3 组起的视觉与电机输入边界，先修正第 5 组和第 9 组对照定义，并补齐连续搬运与第 16 组运动的验收判据。
2. 用第 15～17 组的问题轮次做回归，覆盖长时间停滞、黄球顶部起点和制动或退让接触。
3. 冻结代码、场景和评分规则后，使用开发时未用过的种子跑正式验收。最后录制并发布对应版本。

## 第一步验证

从项目根目录运行以下命令，在新版工作区复查输入接口及第 5、9 组对照。无桌面 Linux 使用 `MUJOCO_GL=egl`。

```bash
python -B -m unittest improvements.evaluation.test_protocol -v
python -B -m improvements.run --output improvements/runs/step_01_rerun --stages 3 5 9 --tracking linear --safety baseline --jobs 2
```

`report.json` 记录逐轮任务结果和配对核对结果。`trials/` 保留实际遮挡、选路和接触证据。 [对照定义](experiments/README.md)

## 第二步验证

`improvements.run` 默认使用新版跟踪。给两次运行选择相同工况，分别使用 `--tracking kalman` 和 `--tracking linear`，可比较 200 ms 预测和任务结果。第 17 组包括六个固定回归工况。

```bash
python -B -m unittest improvements.evaluation.test_tracking improvements.evaluation.test_protocol -v
python -B -m improvements.run --output improvements/runs/tracking_regression --stages 17 --tracking kalman --safety baseline --jobs 2
```

现有结果包含同工况闭环对照以及第 17 组第 6 轮的同帧观测对照。 [新旧跟踪对照](runs/step_02_comparison.json) · [同帧证据](runs/step_02_same_frames/same_frames_comparison.json)

## 第三步验证

`--safety supervised` 启用试验性的执行监督。默认的 `--safety baseline` 继续使用第二步的轨迹执行方式。两种设置可以使用相同的跟踪配置复跑。每轮的 `safety.csv` 记录接管时刻、动作和预测净空，`contacts.csv` 记录独立评分的物理接触。

```bash
python -B -m unittest improvements.evaluation.test_safety -v
python -B -m improvements.run --output improvements/runs/safety_regression --stages 16 17 --safety supervised --jobs 2
```

续测中，第 17 组六轮无接触完成放置。第 16 组三轮仍未完成，黄球中部起点在保护停留时出现接触。默认配置继续使用第二步版本。 [同初态对照](runs/step_03_followup_comparison.json) · [逐轮结果](runs/step_03_followup/report.json)

## 第四步验证

使用 `--safety supervised --planner rolling` 复跑滚动规划。常规 Ruckig 候选仍可行时继续执行。保护停留持续、常规候选不可行且没有正在执行的备用动作时，后台规划器扩大接近时刻和绕行方向的候选。常规候选和恢复候选分别在各自可行集合中按代价选优。限时 RRT* 在剩余预算内补充候选，候选接入前用最新视觉与电机数据核对制动净空。 [滚动规划](controller/rolling.py)

```bash
python -B -m unittest discover -s improvements/evaluation
python -B -m improvements.run --output improvements/runs/rolling_regression --safety supervised --planner rolling --stages 15 16 17 --jobs 2
```

保留的版本通过 25 项自动测试。12 轮同初态仿真中，第 15 组 2/3、第 17 组 6/6 无接触完成，第 16 组 0/3，黄球中部起点仍发生接触。恢复搜索在 3 轮中生成替代候选，均因预测净空或可达性检查被拒绝。主动换路仍需通过闭环验证，滚动规划保留为试验选项。 [最终对照](runs/step_04_handoff_comparison.json) · [逐轮结果](runs/step_04_handoff/report.json) · [早期原型对照](runs/step_04_comparison.json)

第 16 组验证了在常规续段首次不可行时启动恢复搜索。中部起点提前 0.73 秒开始评估替代轨迹，候选仍全部被净空或可达性检查拒绝，三轮结果与保留版一致。这项试验改动已撤回。 [提前搜索复验](runs/step_04_early_recovery_probe/report.json)

### 第 16 组原录像回归

原录像底部和中部起点均无接触完成。在线跟踪检测到附近黄球下降时采用较短的规划周期，并在候选中预留横向绕行空间。该版本通过 27 项自动测试。12 轮同初态仿真中，第 15 组 3/3、第 17 组 6/6 无接触放置。第 16 组底部通过，顶部退出，中部无接触完成松爪，但最终平面偏差为 16.8 毫米，超过 12 毫米验收上限。中部单任务复跑出现 67 个接触计算步，放置仍未通过。 [同初态对照](runs/stage16_adaptive_recovery_validation/comparison.json) · [中部单任务复跑](runs/stage16_adaptive_repeat/report.json)

额外测试了逆运动学前的候选筛选和更短的搜索时间预算。中部起点有一轮实现零规划超时、零接触，最终仍在对位下放期间超时。该搜索预算试验未合入。 [规划预算试验](runs/stage16_planning_budget_probe/report.json)

## 第五步验证

`--planner docking --safety supervised` 启用移动对位和放置。控制器根据实时视觉获得箱子和托盘的相对位姿与速度，闭环跟随托盘并渐进下放。开爪前检查相对稳定性和预测净空，安全保护介入时回到对位并复核抓持。开爪完成后沿托盘坐标系撤离，再用视觉确认箱子仍随托盘运动。 [移动放置控制](controller/docking.py)

```bash
python -B -m unittest discover -s improvements/evaluation
python -B -m improvements.run --output improvements/runs/docking_replay --planner docking --safety supervised --stages 15 16 17 --jobs 4
```

`docking.csv` 记录松爪前核对、延后开爪、开爪后放置确认和保护恢复。最终放置结果由仿真的独立评分根据接触和相对位姿判定。

最终版本通过 34 项自动测试。第 15～17 组同初态复跑共 12 轮，全部无接触完成。第 16 组底部、中部和顶部的最终平面误差分别为 4.69、8.37 和 1.21 毫米。中部起点在约 20.24 秒进入对位，在约 29.98 秒确认松爪完成。开爪期间托盘继续移动约 17.4 毫米。测试覆盖现有固定回归工况。 [逐轮结果](runs/step_05_closed_loop/report.json) · [同初态对照](runs/step_05_closed_loop/comparison.json)

## 第六步正式验收

正式验收冻结控制器、物理场景、评分器、运行环境和测试种子。第 17 组新增 12 个随机工况，黄球底部、中部和顶部起点各 4 个。每个工况用相同仿真初态分别运行第四步滚动规划与第五步移动放置。第 16 组固定中部起点复跑 3 对，每对在相同的两个逻辑 CPU 上运行，竞争条件额外加入一个 CPU 忙循环并记录实际 CPU 时间。 [验收入口](evaluation/formal_acceptance.py) · [冻结协议](runs/step_06_formal/protocol.json)

冻结通过线要求新版盲测至少 10/12，每种起点至少 3/4，放置数达到对照水平且无障碍接触。第 16 组不同负载下的 6 次复跑都须无接触完成。独立放置评分沿用 12 毫米平面误差、6 毫米高度误差及 5 度偏航误差上限，同时要求托盘承重且夹爪离开箱体。

```bash
python -B -m improvements.evaluation.formal_acceptance freeze improvements/runs/formal_replay
python -B -m improvements.evaluation.formal_acceptance holdout improvements/runs/formal_replay
python -B -m improvements.evaluation.formal_acceptance load improvements/runs/formal_replay
python -B -m improvements.evaluation.formal_acceptance score improvements/runs/formal_replay
```

实际执行 30 轮，正式验收未通过。第 17 组盲测两版均通过 8/12。移动放置版有 3 轮接触，滚动规划对照有 1 轮。两版共同通过的 6 对工况中，最终平面误差中位数从 6.60 降到 4.07 毫米。第 16 组中部起点常态 3/3，CPU 竞争时 0/3，其中 1 轮接触，另 2 轮零规划超时但在对位下放阶段超时。 [正式验收总表](runs/step_06_formal/report.json)

盲测接触分别出现在抓取前接近、搬运保护停留和完成撤离后。第 17 组第 8 轮两版的初次接触相同。独立复核确认，配对运行共同记录的 12,180 帧中，三个障碍球坐标一致。发布门槛仍未达到。 [失败阶段与配对复核](runs/step_06_formal/failure_analysis.json)

### 修复后正式复验

第二批 12 个新工况中，移动放置版 11/12 无接触完成。唯一接触发生在机械臂等待开始抓取时。第三批冻结版本加入了抓取前主动离开受威胁姿态的动作。 [第二批结果](runs/step_06_formal_retest/report.json)

第三批按原门槛通过正式复验。12 个新工况中，新版 11/12 无接触完成，对照版 9/12，分别有 0 轮和 2 轮接触。新版在黄球底部、中部和顶部起点分别为 3/4、4/4、4/4。第 16 组中部起点在常态和 CPU 竞争下各 3/3，无接触。配对日志中共同记录的 12,186 帧，三个小球的坐标逐帧一致。 [冻结协议](runs/step_06_formal_standby/protocol.json) · [正式复验报告](runs/step_06_formal_standby/report.json) · [逐轮复核](runs/step_06_formal_standby/failure_analysis.json)

第二批发生抓取前接触的第 11 轮，使用第三批冻结版本复跑后避开了初始碰撞。箱子放好并撤离后，紫球仍与箱子接触，该历史工况按失败记录。第一批第 8 轮则已无接触放置。 [第二批第 11 轮复跑](runs/step_06_standby_known_cases/new11/result.json) · [第一批第 8 轮复跑](runs/step_06_standby_known_cases/old08/result.json)

延长松爪前的接触预测范围后，第二批第 11 轮复跑无接触完成。该试验版在第四批新工况中通过 9/12，低于原门槛，已撤回。第四批第 2 轮在抓取前发生接触，对照版与恢复后的正式版也复现了同一接触。工作区已按源码指纹复核，恢复到第三批正式达标版本。该版可用来录制验收通过的工况。历史失败和后续新发现的接触留在验收记录里。 [第四批正式报告](runs/step_06_formal_release_window/report.json) · [正式版补充复跑](runs/step_06_post_release_probe/standby_horizon_new02/result.json)
