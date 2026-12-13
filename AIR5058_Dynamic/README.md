# AIR5058 Dynamic · 双臂装箱与动态避障

双击 [Watch_MuJoCo.cmd](Watch_MuJoCo.cmd) 可以在 MuJoCo 里直接看一轮。每次启动抽新种子，窗口左下角显示种子和当前路线。空格暂停或继续，H 恢复视角。完整运行结束后记录保存在 runs 下，关窗退出。旧版 AIR5058_Lite 独立保留。

## 先看第 6 步

[10 秒并排视频](results/crossing.mp4) 左边为 Lite，右边为 Dynamic。两边都用 620101，从各自进入第 6 步的第一帧开始原速播放。下方曲线为箱子横坐标和黄色探头高度。先进入第 7 步的一侧会继续播放落座动作。

[新版完整成功回放](results/demo.mp4) · [碰撞回放，建议从 39 秒看](results/failure/demo.mp4) · [十轮路径对比图](results/03_comparison.png) · [逐轮结果](results/runs.csv) · [横移和耗时](results/comparison.csv)

本次正式评估连续使用 620101 到 620110，每个种子只计一次。9/10 通过，10/10 最终完成落座。第 4 轮 620104 在 40.708 秒首次发生黄色探头与右夹爪底座接触，第 6 步失败。40.68 秒时探头实际高度 263.2 mm，视觉估计 264.2 mm，控制器当时已经在抬升避让，仍未及时脱离。最终放稳不抵消碰撞。

| 第 6 步指标，含失败轮 | Lite | Dynamic |
| --- | ---: | ---: |
| 箱子横移范围中位数 | 31.8 mm | 81.5 mm |
| 穿越时间中位数 | 6.48 s | 7.44 s |

横移范围取每轮箱体中心 X 的最大值减最小值。两版使用相同的种子、零件初始位置和接驳架运动参数。箱子初始范围、探头运动和规划逻辑同时变化，不能据此单独判断规划器优劣。十轮仅展示这组条件下的效果。

## 调整随机化和控制

- [scene.py](scene.py) 的 World.__init__ 里，tote_free 的前三个随机范围依次控制箱体 X、Y 和偏航角，当前为 ±28 mm、−220 至 −190 mm 和 ±0.115 rad。代码用米和弧度。part_free 控制零件。接驳架沿桌子长边做单轴往返运动。
- 同一处的三个 Probe 依次对应紫、红、黄，参数为随机流、中心、各轴半行程和速度上限。红紫是固定高度的平面滑台，黄色同时沿 XYZ 运动，高度范围为 25 至 375 mm。每段重抽目标和速度，用五次多项式平滑启停，55% 的行程结束后停留 0.13 至 0.52 秒。相同种子可复现。
- [vision.py](vision.py) 用装箱相机和俯视、后视 RGB-D 画面定位。矩阵卡尔曼滤波器跟踪位置和速度。规划器没有读取探头随机种子、下一段目标或换向时刻。
- [kinematics.py](kinematics.py) 负责正逆运动学。[controller.py](controller.py) 按开盖、装件、合盖、上锁、双臂起箱、避障搬运、追踪落座推进，关节伺服每 8 ms 更新。落座时用接驳架速度前馈和相对位置、速度反馈，稳定对齐后松爪。
- [planner.py](planner.py) 每 96 ms 根据视觉估计重算直行、上跨、左右绕行和高位通过路线。横向候选最大偏移 64 mm。没有安全候选时等待，已进入黄球附近时尝试抬高并退出。短时匀速预测无法预知突然换向，包围盒也只是近似。最终是否碰撞由 [lab/metrics.py](lab/metrics.py) 按 MuJoCo 每个物理步的实际接触判定。

## 复现

在本文件夹打开 PowerShell。第一次示例为成功轮，第二次为碰撞轮。不指定种子即可重新随机。

~~~powershell
.\Watch_MuJoCo.cmd --seed 620101
.\Watch_MuJoCo.cmd --seed 620104
~~~

启动器依次尝试本目录的 .venv、同级项目 aloha_code 的 .venv 和系统 Python 3.13。本机已有同级项目环境。换电脑时可先运行以下两行。即便使用 --headless 也需要 OpenGL 渲染相机。

~~~powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
~~~

[tests](tests) 放单元测试，[lab](lab) 放评估和导出。复跑时请用新目录。若未复制 Lite，可以在分析命令中省去第二个目录，只画新版，并跳过最后一行并排视频。

~~~powershell
$python = if (Test-Path .\.venv\Scripts\python.exe) { '.\.venv\Scripts\python.exe' } else { '..\aloha_code\.venv\Scripts\python.exe' }
& $python -B -m unittest discover -s tests -v
& $python -B -m lab.experiment --out runs/repeat
& $python -B -m lab.analysis runs/repeat ../AIR5058_Lite/results
& $python -B -m lab.movie runs/repeat/plan/620101 runs/repeat
& $python -B -m lab.compare_movie ../AIR5058_Lite/results runs/repeat
~~~

[原始记录](results/plan) 按种子分目录，包含 result.json、25 Hz 的 trace.csv 和 states.npz。另有 [第一轮三维轨迹](results/01_paths.png)、[跟踪与落座误差](results/02_errors.png) 和 [逐步误差表](results/tracking.csv)。

模型来自原项目的 ALOHA / ViperX 300S、滑盖箱及接驳机构，保留 [Trossen Robotics BSD 许可](assets/LICENSE)。本版为 AI 辅助的学习与实验参考，请遵守课程的独立完成与提交要求。
