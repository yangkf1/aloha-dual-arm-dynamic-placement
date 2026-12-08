# ALOHA 双臂周转箱搬运

本地学习与验证工程。包含 MuJoCo 场景、原版 ALOHA 模型与资源、物理测试、完整搬运控制器和复现实验数据。

## 在本机运行

双击 Launch-Transfer.cmd，仿真会自动执行至放置并稳定停止，窗口保留最后一帧。屏幕显示当前阶段、仿真时间、播放速度和扰动状态。

## 解压到另一台 Windows 机器

安装 64 位 Python 3.13。保持 ALOHA 和 Carry-Lab 为同级目录。在解压目录用 PowerShell 运行：

    .\Setup-Transfer.cmd
    .\Launch-Transfer.cmd

安装依赖需要网络。仿真和批量试验在依赖安装后可离线执行。若 Python 没有注册到 py 启动器，可将 python.exe 的完整路径作为 Setup-Transfer.cmd 的第一个参数。验证环境为 Python 3.13.18、MuJoCo 4.1.0、NumPy 2.5.5。

## 在命令行复现结果

从解压目录运行下列命令。原本机输出目录可将 .\.venv\Scripts\python.exe 换成 ..\work\mujoco-env\Scripts\python.exe。

    .\.venv\Scripts\python.exe -B .\Carry-Lab\run_transfer.py --trials 10 --seed 5058 --results baseline-new.csv
    .\.venv\Scripts\python.exe -B .\Carry-Lab\run_transfer.py --trials 10 --seed 5058 --disturbances --results disturbances-new.csv
    .\Launch-Transfer.cmd --disturbances --trace trajectory-new.csv

## 流程与测量

- 箱体初始平移在 x ±15 mm、y -125 至 -95 mm 均匀采样，初始偏航在 ±8° 均匀采样。箱体是自由刚体，双臂通过物理接触与摩擦抬升。
- 控制器从仿真接口读取箱体位姿，基于箱体和货架的坐标实时计算关节目标。夹爪闭合后验证两侧接触，失败时重开并重定位。落放时确认货架支撑后才打开夹爪。
- 扰动模式在首次规划前令位姿观测不可用，恢复时刻为仿真 0.95–1.55 秒。搬运阶段对箱体施加随机方向的横向外力，幅值 7–14 N，持续 0.10–0.20 秒，启动时刻在搬运阶段开始后 0.8–1.9 秒。
- 成功要求箱体有货架支撑、保持直立且静止、双臂已释放、水平放置误差小于 25 mm、偏航误差小于 8°，且无仿真警告。轨迹 CSV 记录箱体位姿、两臂末端位置、夹持状态和扰动事件。静态可达性 CSV 来自单独的场景检查。
- 位姿观测采用仿真真值接口并在指定时段屏蔽。尚未实现相机图像上的位姿估计，也未验证真实硬件。

ALOHA 模型来源为 Google DeepMind MuJoCo Menagerie，提交版本 79a68d43c43bf2a2b281495be4c0fe7759506db2。详见 ALOHA/README.md 与 ALOHA/LICENSE。
