# 无标记识别与连续运动放置

从项目根目录运行，依赖与根目录 README 相同。无显示服务的 Linux 使用 EGL。

```bash
MUJOCO_GL=egl python -B -m continuous_manipulation.run --output motion_runs --cases combined
MUJOCO_GL=egl python -B -m continuous_manipulation.run --output motion_check --seed 155058 --trials 1 2 3 --jobs 4
MUJOCO_GL=egl python -B -m continuous_manipulation.run --output motion_wait --seed 155058 --cases combined --strategies wait --trials 1 2 3 --jobs 3
python -B -m continuous_manipulation.verify motion_check
python -B -m continuous_manipulation.verify motion_wait
```

## 感知和控制

- 模型移除了全部 ArUco。俯视及斜视相机渲染 RGB 和米制深度。OpenCV 根据箱体、托盘和障碍表面的颜色区分像素，再用已知矩形轮廓和球面恢复位置。箱体上沿还用于估计倾角。斜视在俯视缺测时补充观测。
- 托盘在平面内横移、前后移并转动。相机历史观测给出速度估计和短时预测，双臂在对准、下放、张开和撤离时更新目标。托盘用带位置执行器的滑轨和转轴驱动，放置后由实体接触承载箱体。仿真物体真值参与离线评分。
- 球体中心位于台面上方 148 mm，半径 26 mm。其横向振幅为 50 mm，前后振幅为 18 mm，周期约 3.45 秒。障碍范围留出上方通路。规划检查左右臂和箱体与球体的几何距离，对可行候选按预计耗时、净空和换路代价排序。两台相机均被遮挡时，使用机械运动范围覆盖的保守占据检查。
- 托盘横向振幅 22 mm，前后振幅 6 mm，偏航振幅 2.4°，周期 6.25 秒。接近和放置阶段连续更新接收位姿。释放前检查箱体相对托盘的横向误差、姿态、承载和夹爪状态。离线验收核对释放瞬间和撤离后误差、支撑、最终姿态及全程小车接触。

## 验收记录

`summary.json` 记录释放时的约束与最终结果。`frames.csv` 记录颜色与深度测量的可用性、相对盘面误差及离线距离。`decisions.csv` 和 `guards.csv` 对应重规划比较与短时碰撞检查。`verify.py` 按工况汇总，并绘制联合场景中的运动、净空和相对误差。

种子 155058 的三个编号分别在静态、移动托盘、移动障碍和二者同时移动的工况中运行，四组均为 3/3 成功。联合工况的只等待版本在相同三组初值中均保护超时。自适应版本释放时托盘速度约 10.0–15.6 mm/s，双臂撤离后的水平误差为 0.58–1.70 mm。 [逐轮汇总](verification/verification.csv)

本版本的验证范围是已知箱体及托盘外形、可区分的表面颜色、已标定 RGB-D 相机、受限托盘行程和一只悬空障碍物。超出这些参数时，应按相同安全与放置指标重新采样验证。

## 高速托盘与三只移动障碍

新增工况 `fast_target_multi_obstacle` 沿用无标记 RGB-D 感知。接收托盘横向指令振幅为 126 mm，同时前后移动并改变偏航。三只空中球各自横向和前后移动，黄色球还在 **25–155 mm** 的中心高度之间升降。每个障碍都有独立观测和速度估计。升降球被遮挡时，规划器检查包含其全高度行程的保守占据范围。

托盘的独立驱动周期包含高速往返和低速移动接收窗口。机器人在完成越障后保持抬升与夹持，凭相机估计的速度、偏航速度和位置确认窗口，随后随动下放。托盘保持运动，释放判据仍检查承重、姿态和夹爪。释放前离开允许范围时，控制器中止当前接收动作。

选路先检查双臂逆运动学、固定部件和三只障碍的净空，再从可行路线中选择总代价最小的路线。代价以秒为单位，为预计剩余时间加上每米路径 2.5 秒，再加最多 0.18 秒的净空代价。净空代价随最小安全裕量低于 20 mm 的比例平方增长。逐轮日志保留剩余时间、路径长度、裕量和总代价，验收脚本独立重算并核对选路。最优性适用于当次候选集合及其预测。

```bash
MUJOCO_GL=egl python -B -m continuous_manipulation.run --cases fast_target_multi_obstacle --seed 165058 --trials 1 2 3 --jobs 3 --output fast_runs
MUJOCO_GL=egl python -B -m continuous_manipulation.run --cases fast_target_multi_obstacle --seed 165058 --strategies wait --output fast_runs
python -B -m continuous_manipulation.verify fast_runs
MUJOCO_GL=egl python -B simulation_videos/record.py --stages 14 --jobs 3
```

日志逐帧记录三只障碍的位置与净空、黄色球的观测高度和托盘速度。视频左侧为俯视，右侧为斜视，并标注黄色球的实体高度。

## 全程低速横移与同步三视角

`continuous_lateral_tray` 使用约 244 mm 的横向行程。托盘沿一条轴往返，驱动速度在 25–32 mm/s 内按种子随机变化，每次速度更新之间平滑过渡。两端平滑换向。驱动程序与抓取、放置和释放阶段独立运行。机器人通过相机判断托盘何时向可达区域驶入，然后匹配目标运动、下放并释放。验收在撤离后继续观察 4 秒，以检查放置后的箱体是否继续随托盘移动。

场景移除了原模型中遮挡观察的外部铝型材、支架和外置相机外壳。工作台和接收托盘的导轨继续提供物理支撑与约束。录像同时显示低角度主侧视、俯视及端视三个同步画面，并标注黄色障碍的高度。

```bash
MUJOCO_GL=egl python -B -m continuous_manipulation.run --cases continuous_lateral_tray --seed 175058 --trials 1 2 3 --jobs 3 --output lateral_runs
python -B -m continuous_manipulation.verify lateral_runs
MUJOCO_GL=egl python -B simulation_videos/record.py --stages 15 --jobs 3
```
