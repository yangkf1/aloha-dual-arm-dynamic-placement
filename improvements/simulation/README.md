# 仿真与运行接口

这里放场景生成、相机和电机适配、托盘及障碍运动和故障注入。场景种子、运动参数与真实状态供环境和评分端使用。送到控制器的环境观测来自相机。

新版复跑由 `run_trial.py` 连接基线仿真与传感器接口。失观工况通过临时隐藏相机中的目标几何体生成对应的 RGB 和深度，仿真侧继续计算目标运动和物理接触。 [新版仿真入口](run_trial.py)

现有实现供比较。 [仿真驱动](../../baseline/simulation_videos/visual_replay.py) · [动态环境](../../baseline/simulation_videos/visual_validation_scene.py)
