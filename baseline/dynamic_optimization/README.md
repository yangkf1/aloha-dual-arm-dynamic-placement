# 双臂搬运优化与内部复验

入口使用 Python 3.13、`dynamic_stage6/requirements.txt` 和可用的 MuJoCo 渲染后端。无显示服务的 Linux 环境可设置 `MUJOCO_GL=egl`。从项目根目录执行。

```bash
MUJOCO_GL=egl python -B -m dynamic_optimization.run --output opt_runs --seed 135058 --cases combined_carry combined_lower --modes adaptive frozen_target --trials 1 2 3 4 5 --jobs 4
MUJOCO_GL=egl python -B -m dynamic_optimization.run --output opt_runs --seed 135058 --cases side --modes adaptive wait --trials 1 2 3 4 5 --jobs 4
MUJOCO_GL=egl python -B -m dynamic_optimization.run --output opt_runs --seed 135058 --cases nominal crossing slow_left stalled_left --trials 1 2 3 --jobs 4
python -B -m dynamic_optimization.audit opt_runs
python -m pip install -r dynamic_stage6/requirements-plots.txt
python -B -m dynamic_optimization.figures opt_runs
```

每个工况、控制器与编号组合写入独立目录。相同组合复跑时使用新的输出根目录。原始第六阶段数据和锁定源码也可通过 `dynamic_stage6/README.md` 复跑。

## 控制流程

- 预抓取、下降、对准和撤离通过两臂实测末端误差确认。抬升结合箱体视觉高度、箱底净空与双侧夹持。下放由货架承重触发载荷转移。平滑插值时长定义参考曲线，动作完成由实测状态和持续窗口触发。左臂命令延迟和阻滞分别为 2.05 秒和 4 秒，仅作用于预抓取。
- 移动托盘通过相机识别。高位搬运时，托盘水平位移达到 15 mm 或偏航变化达到 3.2°，并连续两帧满足条件，触发暂停和新目标确认。下放沿用原有的 10 mm、2.4°敏感判据。穿越车道时经过原搬运中心线，靠近托盘后再以同一避障规划器横移到新位置。下放中断时先抬箱清离导轨，再等托盘稳定并规划新的入架位置。
- 侧绕工况使用 140 mm 的箱体参考原点高度上限。箱体原点在箱底附近。候选包括直行、不同幅度的直上直下，以及沿左右偏移线搬运，可带小幅抬升。每条候选检查两臂逆运动学、箱体和机械臂净空并计算剩余时间、净空和换路代价。挡车在此工况作为已固定的障碍使用，位置仍取自相机。联合工况中的两辆移动车继续按运动预测和可达范围检查。
- 逐步误差图使用视觉把手误差、双侧夹持力、实测末端到位误差、相对托盘的位置与偏航等信号。最小实体净空、最终入架误差以及按物理步统计的接触记录供离线验收。

## 输出

- `verification/summary.csv` 按工况汇总，`verification/trials.csv` 包含逐轮失败原因、托盘响应时延和预抓取耗时。
- `frames.csv`、`control.csv`、`decisions.csv`、`guards.csv` 和 `contacts.csv` 可回查每轮执行过程。
- `verification/figures/` 包含目标相对误差、七步反馈及侧绕净空图。

本目录用于组内工程验证。正式作业由组员按课程要求自行实现、复核、撰写和录制。
