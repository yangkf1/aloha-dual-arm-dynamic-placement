# 发布包

发布时按版本存放录像、索引、评分结果和可复跑的配置。索引标明对应运行，打包后从解压目录检查索引、录像与日志是否齐全，并复跑一个代表工况。

## 第七步仿真录像

录像包收录 21 段零接触放置，最终平面误差为 0.60～9.04 mm。开爪期间托盘移动 2.37～16.57 mm。 [录像索引](step_07_simulation/README.md) · [ZIP](step_07_simulation.zip)

| 组别 | 新录像 | 本组进展 |
|---|---:|---|
| 第 15 组 | 3/3 | 搬运时朝横移托盘推进，同时避让障碍，在托盘移动时开爪。 |
| 第 16 组 | 2/3 | 黄球从底部和中部起步均完成放置，测得峰值约比初始末端高 50 mm。顶部固定工况两次进入保护停留，均未松爪。 |
| 第 17 组 | 16 段 | 五个固定工况完成，正式盲测的 11 个通过工况均成功复录，覆盖三个黄球起点。 |

第 17 组固定第 2 轮两次复跑均发生接触。已通过的录像中，固定第 6 轮搬运阶段出现 0.50 秒低速段，盲测第 8 轮对位阶段出现 0.30 秒低速段。录制失败的评分和保护日志随包提供。 [复跑记录](step_07_simulation/catalog.json)

## 复跑

第七步从第 15～17 组固定回归及正式盲测通过的记录中选择录像工况。录制入口先核对第六步冻结的源码及环境指纹，再用相同种子和初态运行。仿真中保存每帧状态，同轮评分结束后从这些状态渲染三视角，避免编码与规划线程争用。录制结果逐段解码，并核对初态、接触、放置误差和开爪时的托盘移动。

```bash
python -B -m improvements.releases.record_validated improvements/runs/video_replay --jobs 6
python -B -m improvements.releases.record_validated improvements/releases/video_replay \
  --publish-from improvements/runs/video_replay
```

录像包保留正式验收证据。录制复跑中的失败视频和日志保存在相应运行目录。 [录制入口](record_validated.py)
