# ALOHA 双臂搬运基线与复跑

项目在 MuJoCo 中运行。两臂共同抓取周转箱，避开移动障碍并将箱体放入托盘。

- **查看当前基线**从 `simulation_videos/` 打开第 1～17 组录像、验收记录和 RGB-D 复跑说明。 [录像与复跑说明](simulation_videos/README.md)
- **返回项目导航**查看改进工作区和历史归档。 [项目导航](../README.md)

以下安装和复现示例对应历史优化版。各阶段的可执行代码及原有相对路径仍供历史实验复跑和当前基线调用。

## 1. 安装

在 `baseline/` 目录打开终端。如果使用历史整合包，先解压再进入其根目录。使用 **64 位 CPython 3.13**。依赖表指定了 MuJoCo 4.1.0、NumPy 2.5.5、OpenCV 4.13.0.92 和绘图库的版本。Windows 使用 x86-64 解释器，macOS 使用 Apple Silicon 的原生 ARM64 解释器。首次安装需要访问 Python 包索引。安装完成后，仿真、图片生成和日志审计可离线运行。建议准备至少 6 GB 可用空间来存放压缩包、解压文件和新一轮结果。 [MuJoCo Core 的平台发行包](https://pypi.org/project/mujoco-core/4.1.0/#files)

**Linux 或 macOS**

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
.venv/bin/python -B reproduce.py
```

**Windows PowerShell**

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -B reproduce.py
```

启动脚本在有桌面的系统上使用 GLFW，在没有 `DISPLAY` 的 Linux 环境中默认使用 EGL。仿真离屏渲染，终端显示动作和恢复事件，同时自动保存 PNG 关键帧。可通过 `--backend glfw`、`--backend egl` 或 `--backend osmesa` 显式选择后端。包的端到端复验使用 Linux x86-64 和 EGL。Windows 与 macOS 命令供对应环境部署。 [MuJoCo 4.1.0 渲染文档](https://mujoco.readthedocs.io/en/4.1.0/programming/rendering.html)

## 2. 确认复现成功

默认复跑固定种子 **135058** 的第一轮。双臂搬运期间，目标托盘移动，第二辆障碍车进入通路。系统会暂停并确认新目标，完成避障与重新入架。终端最后应显示 `PASS`。包内参考记录为 **27.100 仿真秒、最终水平误差约 5.41 mm、与小车接触 0 次**。换设备或图形后端后，优先检查 `success`、`tray_replans` 和 `contact_steps`，数值细节可能随图形驱动和平台变化。

结果写入 `reproduction/combined_carry/adaptive/trial_01/`。查看 `summary.json` 的成功判定、`frames.csv` 的视觉记录、`decisions.csv` 的路径候选及目录中的 PNG。每个输出目录对应一次固定条件运行，重复执行时用 `--output` 指定新目录。

以下命令中的 `python` 指向刚创建的虚拟环境。可以激活环境，也可以使用上节的完整解释器路径。

```bash
python -B reproduce.py --case combined_lower --output replay_lower
python -B reproduce.py --case side --output replay_side
```

`combined_lower` 会演示托盘在下放途中移动，双臂抬箱退出导轨并重新入架。`side` 会演示限高条件下绕开固定障碍车。两个样例的原始轨迹都在 `dynamic_optimization/verification/`。

## 3. 复跑完整实验和图表

Linux 无桌面时应先设置 `export MUJOCO_GL=egl`。有桌面的 Linux、macOS 和 Windows 可使用默认后端。Windows PowerShell 如需显式设置桌面后端，可用 `$env:MUJOCO_GL = "glfw"`。

```bash
python -B -m dynamic_optimization.run --output opt_runs --seed 135058 --cases combined_carry combined_lower --modes adaptive frozen_target --trials 1 2 3 4 5 --jobs 4
python -B -m dynamic_optimization.run --output opt_runs --seed 135058 --cases side --modes adaptive wait --trials 1 2 3 4 5 --jobs 4
python -B -m dynamic_optimization.run --output opt_runs --seed 135058 --cases nominal crossing slow_left stalled_left --trials 1 2 3 --jobs 4
python -B -m dynamic_optimization.audit opt_runs
python -B -m dynamic_optimization.figures opt_runs
```

这三批共 **42 轮**。资源有限时改用 `--jobs 1`。分批运行可以共用 `opt_runs`，再次跑同一批时使用新的根目录。新汇总和图片写入 `opt_runs/summary.csv`、`opt_runs/trials.csv` 和 `opt_runs/figures/`。

第六阶段的 **118 轮**基线使用另一套固定协议。执行下面的命令复验包内数据。需要重新仿真时，可按该阶段 README 运行连续 10 轮、配对实验及扰动批次。 [第六阶段说明](dynamic_stage6/README.md)

```bash
python -B dynamic_stage6/audit.py dynamic_stage6/verification
```

按第六阶段的原始源码锁重新运行，请从该阶段的独立复现包启动。当前工作区中的第五阶段规划器含后续改动，原始源码锁对应归档版本。 [第六阶段独立复现包](dynamic_stage6/aloha_internal_reproduction.zip)

## 4. 常见问题

| 现象 | 检查方式 |
|---|---|
| 找不到 Python 3.13，或依赖提示没有可用发行包 | 确认解释器是 64 位 Python 3.13，然后用同一解释器创建虚拟环境和安装依赖。 |
| 当前镜像下载很慢或还没有所需版本 | 如果能访问官方 PyPI，在安装命令末尾加上 `--index-url https://pypi.org/simple`。 |
| Linux 无桌面时报 GLFW、EGL 或 OpenGL 初始化错误 | 确认已安装系统 EGL 加载器和可用的图形驱动。Ubuntu/Debian 的 EGL 加载器包通常是 `libegl1`，Mesa 的 EGL 实现包通常是 `libegl-mesa0`。若机器装有 OSMesa，可试 `python -B reproduce.py --backend osmesa --output replay_cpu`。具体后端依赖由操作系统和显卡驱动决定。 |
| 找不到 XML、网格或纹理 | 检查 ZIP 是否完整解压，且 `transfer_project/ALOHA/assets/` 仍在原相对路径。 |
| 终端提示输出目录已存在 | 给 `--output` 一个新目录。早先的结果保存在各自目录中。 |
| 仿真跑完但没有显示 `PASS` | 查看该轮的 `summary.json` 和 `decisions.csv`，检查 `failure`、`phase`、`contact_steps`。用同一种子和相同渲染后端对照包内参考记录。 |

## 5. 项目目录

| 目录或文件 | 内容 |
|---|---|
| `simulation_videos/` | 当前基线的 17 个阶段、三视角录像、复录与验收入口、逐轮日志。 [录像说明](simulation_videos/README.md) |
| `reproduce.py` | 历史优化版的快速复跑入口，检查入架、功能触发情况和小车接触。 |
| `dynamic_optimization/` | 历史优化控制器、对照实验入口、42 轮日志和图表。 |
| `continuous_manipulation/` | 早期无标记连续搬运与动态放置实验，当前录像复跑也引用其中的场景代码。 |
| `dynamic_stage1/` 至 `dynamic_stage6/` | 多阶段扩展、双车规划、故障实验和 118 轮基线。 |
| `stage1_audit/`、`stage2_design/`、`stage3_vision/`、`stage4_control/`、`stage5_experiments/` | 基线审计、任务模型、视觉定位、双臂控制和早期消融验证。 |
| `transfer_project/` 和 `ALOHA-Transfer(1).zip` | 原始搬运工程、已展开的模型与资产、原始输入压缩包。 |
| `Project5058.pdf` | 课程原始说明。 |

历史整合包包含当时的源码、模型资产和实验记录。部署通过本 README 创建虚拟环境并安装依赖。模型许可保存在 `transfer_project/ALOHA/LICENSE`。本工程复现包供组内验证，正式课程材料按课程要求由组员完成。
