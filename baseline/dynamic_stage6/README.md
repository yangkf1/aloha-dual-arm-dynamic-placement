# 第六阶段 · 内部工程验收

本目录用于组内验证和复跑。课程 PDF 第 3 节禁止直接使用 AI 生成内容，第 5 节要求英文真人旁白和书面报告。请以组员自行实现、复核和记录的材料完成正式提交。

## 运行

使用 Python 3.13 与 `requirements.txt`。Linux 无显示服务的环境需要可用的 EGL 运行库和驱动。在有桌面的系统上可使用默认的 MuJoCo 图形后端。依赖安装完成后，在解压目录运行一条命令即可完成自主抓取、搬运、避障、入架和撤离。

```bash
python -m pip install -r dynamic_stage6/requirements.txt
MUJOCO_GL=egl python -B dynamic_stage6/evaluate.py --case change --output demo_output
```

输出目录须为新目录。该命令默认重跑后车进入场景的 `105058/1` 配对样例。日志和关键帧写入 `demo_output/change/change/adaptive/trial_01/`。关卡事件在终端按仿真时间输出。

## 复验整套试验

```bash
MUJOCO_GL=egl python -B dynamic_stage6/evaluate.py --batch nominal --output internal_runs
MUJOCO_GL=egl python -B dynamic_stage6/evaluate.py --batch paired --jobs 4 --output internal_runs
MUJOCO_GL=egl python -B dynamic_stage6/evaluate.py --batch robustness --jobs 4 --output internal_runs
python -B dynamic_stage6/audit.py internal_runs
python -m pip install -r dynamic_stage6/requirements-plots.txt
python -B dynamic_stage6/figures.py internal_runs
```

名义工况为两台车停在通道外、观测正常、无冲击，序号 1–10 串行执行。配对试验共 90 轮，对应三类环境各 10 组种子，比较仅等待、固定抬高及动态选路。稳健性试验包括 10 轮穿越加随机单车丢帧、5 轮穿越加侧向力脉冲、3 轮持续盲区。三组使用相同的锁定基础种子，扰动使用各自的采样流。报告时间差的口径是同编号且双方完成任务的配对中位数。

每轮成功要求按独立末态阈值入架、双臂释放、无机器人或箱体与小车的接触，且小车间及小车与货架间的采样距离为正。持续视觉丢失单独统计保护退出。力脉冲如实按施加日志统计，正负表示世界 y 方向。普通抓取、升降与撤离沿用带运动时间预算的闭环原语。

## 课程验收对照

| PDF 条目 | 可复核材料 |
| --- | --- |
| 真实任务和两臂协作 | `stage2_design/action_contract.csv` 有七个物理动作。`stage2_design/scene.xml` 给出箱体、把手、导向边与支撑面。 |
| 感知、规划、控制 | `dynamic_stage5/traffic_scene.py`、`dynamic_stage5/planner.py`、`stage4_control/feedback.py`。 |
| 随机设置及不确定性 | `stage2_design/scenario.json`、`dynamic_stage6/protocol.json`。小车在受限车道上由独立的种子程序移动。 |
| 连续成功率、配对对照及故障 | `verification/condition_summary.csv`、`verification/paired_comparison.csv`、`verification/fault_recovery.csv`。 |
| 三维轨迹、每步误差、仿真截图、失败演示 | `verification/figures/`。工具误差是末端位置到该时刻关节指令对应的末端位置的欧氏距离。 |
| 可直接运行的代码 | 内部复跑 ZIP 包含源码、机器人资产、证据脚本、锁定配置、依赖版本和单命令入口。 |
| 英文报告、演示和答辩 | 由组员完成。报告 5–6 页，报告中的贡献权重以 5% 为步长并合计 100%。演示 ≤5 分钟且包含连续未剪辑的端到端运行，显示当前动作和扰动，若倍速则在画面上标注。 |

### 给组内复核的定位点

- 成功案例 `change/change/adaptive/trial_01` 的两次运行中换路在 9.10 秒和 10.60 秒。依次选取高于普通搬运平面 55、75、95 mm 的路线。
- 失败案例 `persistent_loss/blind/adaptive/trial_01` 可用来检查过期跟踪、目标冻结及超时。对照 `traffic_dropout/traffic/adaptive/trial_01` 展示运动中的第二辆车短时丢失后恢复。
- 评分证据的主要边界是车道先验、两车、空中搬运避障和有限候选集合。角点、滤波、路径候选、运动原语和接触参数仍需组员在答辩中解释。长时外推受限，途中使用短时预测反复核验。
