# AIR 5058 Dynamic 双臂装箱与避障

仿真从开盖装件开始。箱子扣上锁后，两臂一起抬箱，绕过三个移动探头，再跟着接驳架落座。要先看一轮，可打开种子 620101 的录像。[完整回放](results/demo.mp4)

## 跑一轮

在 `AIR5058_Dynamic` 目录打开 PowerShell，用 Python 3.13 安装依赖。

~~~powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\Watch_MuJoCo.cmd --seed 620101
~~~

启动器优先使用本目录的 `.venv`，也可调用已装好依赖的系统 Python 3.13。双击启动器会随机选种子。窗口左下角显示种子和路线。空格暂停或继续，H 恢复初始视角，结束后关闭窗口即可。默认输出写入 `runs/`，由运行时间生成子目录。[启动器](Watch_MuJoCo.cmd)

Linux 的无窗口运行仍需要 OpenGL 渲染相机图像。有 EGL 后端时，可以用下面的命令复跑同一个种子。所选输出路径在运行前必须不存在。

~~~bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
MUJOCO_GL=egl .venv/bin/python -B scene.py --headless --seed 620101 --out runs/seed-620101
~~~

## 第 6 步录像和结果

并排录像左侧是 Lite，右侧是 Dynamic。两版用同一个种子 620101，各自从第 6 步开始原速播放。下方的图画出箱子横坐标和黄探头高度，两版各有一条曲线。[10 秒并排录像](results/crossing.mp4)

归档用种子 620101 至 620110 各跑了一轮。十轮全部落座，水平误差中位数为 1.60 mm，其中九轮通过七步评分。第 4 轮用的是 620104，黄探头停顿后上升，40.708 秒时碰到右夹爪底座。碰撞前的 40.68 秒，探头高度的视觉估计是 264.2 mm，仿真值是 263.2 mm。那时已经在抬箱退出，右夹爪还没离开探头的行程。[逐轮结果](results/runs.csv) · [碰撞回放，从 39 秒看](results/failure/demo.mp4)

横移范围按每轮第 6 步的箱体中心最大 X 坐标减最小 X 坐标计算。两版共用随机种子、零件初始位置和接驳架运动参数。Dynamic 同时改变了箱体初始范围、探头运动和规划方式，表中的数字是两套配置各跑十轮的结果。[十轮路径图](results/03_comparison.png) · [逐轮横移与耗时](results/comparison.csv)

| 第 6 步指标，含失败轮 | Lite | Dynamic |
| --- | ---: | ---: |
| 箱子横移范围中位数 | 31.8 mm | 81.5 mm |
| 穿越时间中位数 | 6.48 s | 7.44 s |

## 场景和控制代码

`World.__init__` 设置零件 `part_free` 和箱子的初始位置。箱子的 X、Y 和偏航角范围分别为 ±28 mm、−220 至 −190 mm、±0.115 rad。代码里的单位是米和弧度。紫、红探头在固定高度滑动，黄探头高度范围为 25 至 375 mm。每段开始时重抽目标和速度，段内用五次多项式插值，段末有 55% 的概率停 0.13 至 0.52 秒。同一个种子会重现这些运动。[场景初值和探头](scene.py)

控制器从 RGB-D 图像估计箱子、探头和接驳架的位置与速度，每 8 ms 更新关节指令。规划器每 96 ms 比较直行、上跨、侧绕和高位通过路线，候选路线最大横向偏移 64 mm。净空按包围盒估算。路线受阻时可以等待，在黄探头附近则会尝试抬箱退出。落座时跟随接驳架的速度，并按相对位置和速度调整，稳定对齐后再松爪。评分另读 MuJoCo 每个物理步的接触记录。[RGB-D 定位](vision.py) · [运动学](kinematics.py) · [七步控制](controller.py) · [路线规划](planner.py) · [评分](lab/metrics.py)

规划器丢弃预测净空小于 16 mm 的候选，切换路线会让候选代价增加 `0.014`。黄探头上升时按当前竖直速度外推至多 0.62 秒，其他情况下至多外推 0.18 秒。对接指令在接驳架速度上加两项反馈，位置误差乘 `2.9`，速度误差乘 `0.28`。[路线评分和预测](planner.py) · [相对量反馈](controller.py)

## 跑测试和导出结果

以下命令用 PowerShell 和本目录的 `.venv`。要单独复现碰撞轮，把启动器的种子换成 620104。整批复跑会创建 `runs/repeat`。如果它已存在，把命令中的 `runs/repeat` 统一换成一个新路径。[单元测试](tests) · [评估与导出脚本](lab)

~~~powershell
$python = '.\.venv\Scripts\python.exe'
& $python -B -m unittest discover -s tests -v
& $python -B -m lab.experiment --out runs/repeat
& $python -B -m lab.analysis runs/repeat
& $python -B -m lab.movie runs/repeat/plan/620101 runs/repeat
~~~

同级目录有 `AIR5058_Lite` 的十轮结果及演示录像时，可以做两版对照。

~~~powershell
& $python -B -m lab.analysis runs/repeat ../AIR5058_Lite/results
& $python -B -m lab.compare_movie ../AIR5058_Lite/results runs/repeat
~~~

每轮归档目录按种子命名，含 `result.json` 和 25 Hz 的 `trace.csv`。复跑还会生成视频导出所需的 `states.npz`。[逐轮记录](results/plan) · [第一轮三维轨迹](results/01_paths.png) · [跟踪与落座误差](results/02_errors.png) · [逐步误差表](results/tracking.csv)

本版是 AI 辅助编写的课程实验参考，提交按课程独立完成要求执行。仿真沿用原项目的 ALOHA / ViperX 300S、滑盖箱和接驳机构。[Trossen Robotics BSD 许可](assets/LICENSE)
