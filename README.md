# ALOHA 双臂搬运与动态避障

| 目录 | 从这里开始 |
|---|---|
| `improvements/` | 下一版的控制器、仿真、实验、验收和交付。 [改进工作区](improvements/README.md) |
| `baseline/` | 可运行的基线、课程原件、原始模型、历史试验和第 1～17 组录像。 [基线说明](baseline/README.md) · [录像清单](baseline/simulation_videos/catalog.md) |
| `archive/` | 历史整合包及已退出当前索引的旧试验记录。 [归档说明](archive/README.md) |

第七步的仿真录像、同轮评分和冻结验收证据已归档。 [录像索引](improvements/releases/step_07_simulation/README.md)

第 1～17 组的任务演进、改进前后表现、七步实现过程、失败复盘和逐组录像见项目技术报告。 [项目技术报告](项目技术报告.md) · [项目对话记录](conversation_records/项目对话记录.txt)

## 从根目录复跑

安装与图形后端见基线说明。根目录的 `requirements.txt` 包含基线依赖，`reproduce.py` 保留历史优化版的快捷入口。 [部署与复跑](baseline/README.md)

下面的命令复跑第 3 组正常工况。新生成的结果写入改进工作区的 `runs/`。

```bash
python -B baseline/simulation_videos/remake.py --output improvements/runs/baseline_smoke --clip 03_camera_localization/nominal
```
