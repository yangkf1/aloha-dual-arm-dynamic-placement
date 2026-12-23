# AIR 5058 双臂装箱与动态避障

两台 ViperX 300S 在 MuJoCo 中依次完成七步操作。右臂开盖，左臂放入零件，合盖上锁后，双臂共同抬箱、绕过三个移动探头，最后将箱子放到移动接驳架上。

[完整录像（620101）](results/demo.mp4) · [碰撞录像（620104）](results/failure/demo.mp4) · [七组对照实验](../README.md#results)

## 运行仿真

在 `AIR5058_Dynamic` 目录下执行命令。以下示例使用 Python 3.13 和固定种子 `620101`。省略 `--seed` 时随机选取种子。每轮结果默认写入 `runs/` 下以时间命名的子目录。用 `--out` 指定输出目录时，需使用新路径。

### Windows · PowerShell

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\Watch_MuJoCo.cmd --seed 620101
```

[启动器](Watch_MuJoCo.cmd) 优先调用本地虚拟环境，也可直接双击运行。窗口左下角显示种子和路线。按空格暂停或继续，按 H 恢复初始视角，仿真结束后关闭窗口。

### Linux · 无窗口运行

相机仍需 OpenGL 渲染。以下命令使用 EGL 后端。

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
MUJOCO_GL=egl .venv/bin/python -B scene.py --headless --seed 620101
MUJOCO_GL=egl .venv/bin/python -B -m unittest discover -s tests -v
```

## 第 6 步为什么会碰撞

[十轮归档](results/runs.csv) 使用种子 620101 至 620110。十轮都完成了落座，水平误差中位数为 1.60 mm，其中九轮通过全部七步。

唯一的碰撞发生在种子 `620104`。从[原速录像](results/failure/demo.mp4)的第 39 秒开始看，黄色探头短暂停顿后重新上升。40.68 秒时，系统估计探头高度为 264.2 mm，实际高度为 263.2 mm。双臂已经开始抬箱退出，但右夹爪底座仍在探头行程内。两者在 40.708 秒接触，因此第 6 步失败，第 7 步仍然通过。[该轮评分](results/plan/620104/result.json) · [半速回放](results/failure/620104_failure_0.5x.mp4)

## 与 Lite 的对照

[并排录像](results/crossing.mp4)左侧为 Lite，右侧为 Dynamic。两段录像都从种子 620101 的第 6 步开始，底部曲线分别记录箱体中心的 X 坐标和黄色探头的高度。

| 第 6 步指标（含失败轮） | Lite | Dynamic |
| --- | ---: | ---: |
| 横移范围中位数 | 31.8 mm | 81.5 mm |
| 穿越时间中位数 | 6.48 s | 7.44 s |

每轮横移范围取箱体中心 X 坐标的最大值与最小值之差。两版共用种子、零件初始位置和接驳架运动参数。Dynamic 同时改动了箱体初始范围、探头运动和规划方式，因此无法单独估计规划器对差异的贡献。[十轮路径图](results/03_comparison.png) · [逐轮数据](results/comparison.csv)

## 控制与评分

| 模块 | 实现 |
| --- | --- |
| [场景](scene.py) | 箱子初始 X 为 ±28 mm，Y 为 −220 至 −190 mm，偏航角为 ±0.115 rad。紫、红探头在固定高度滑动，黄色探头高度为 25 至 375 mm。 |
| [视觉](vision.py) | 从 RGB-D 图像估计箱体、三个探头和接驳架的位置与速度。 |
| [运动学](kinematics.py)与[控制器](controller.py) | 每 8 ms 更新关节指令。对接时在架速上叠加相对位置和速度反馈，增益分别为 2.9 和 0.28。稳定对齐后松爪。 |
| [路径规划](planner.py) | 每 96 ms 评估直行、上跨、侧绕和高位通过路线。预测净空小于 16 mm 时淘汰该路线，切换路线的附加代价为 0.014。 |
| [评分](lab/metrics.py) | 每 2 ms 检查一次 MuJoCo 接触记录，单独记录各步骤结果和首次碰撞时间。 |

探头每段重新抽取目标与速度，按五次多项式插值，段末有 55% 的概率停顿 0.13 至 0.52 秒。规划器对黄色探头上升速度最多外推 0.62 秒，其余情况下最多外推 0.18 秒。侧绕路线的最大横向偏移为 64 mm。路线受阻时双臂可以等待，在黄色探头附近还可以抬箱退出。

## 批量测试与视频导出

在 PowerShell 中运行[单元测试](tests)，再用[评估脚本](lab)复跑十个种子并导出第一轮录像。若 `runs/repeat` 已存在，请为这批结果另选目录，并同步修改后续命令。

```powershell
$python = '.\.venv\Scripts\python.exe'
& $python -B -m unittest discover -s tests -v
& $python -B -m lab.experiment --out runs/repeat
& $python -B -m lab.analysis runs/repeat
& $python -B -m lab.movie runs/repeat/plan/620101 runs/repeat
```

[归档目录](results/plan)按种子保存评分 `result.json` 和 25 Hz 轨迹 `trace.csv`。复跑时还会保存视频导出需要的 `states.npz`。[三维轨迹](results/01_paths.png) · [跟踪与落座误差](results/02_errors.png) · [逐步误差表](results/tracking.csv)

若同级目录另有 `AIR5058_Lite` 的十轮结果及演示录像，可生成两版对照。

```powershell
& $python -B -m lab.analysis runs/repeat ../AIR5058_Lite/results
& $python -B -m lab.compare_movie ../AIR5058_Lite/results runs/repeat
```

## 项目来源

本项目沿用[原项目](../README.md#source)的 ALOHA / ViperX 300S 模型、滑盖箱和接驳机构。机器人资产适用 [Trossen Robotics BSD 许可](assets/LICENSE)。课程提交须遵守独立完成和工具使用披露要求。
