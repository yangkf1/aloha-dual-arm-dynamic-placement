# 项目录像与验收记录

按历史任务编号组织的新仿真。所有视频以侧视为主，并显示同步俯视与端视。

## 01_original_baseline

| 录像 | 结果 | 核对的最小代价决策 |
|---|---|---:|
| [nominal](01_original_baseline/nominal.mp4) | 放置成功 | [2](trials/01_original_baseline/nominal/decisions.csv) |
| [seeded_disturbances](01_original_baseline/seeded_disturbances.mp4) | 放置成功 | [2](trials/01_original_baseline/seeded_disturbances/decisions.csv) |
| [push35_pass](01_original_baseline/push35_pass.mp4) | 放置成功 | [2](trials/01_original_baseline/push35_pass/decisions.csv) |
| [push35_drop](01_original_baseline/push35_drop.mp4) | 放置成功 | [2](trials/01_original_baseline/push35_drop/decisions.csv) |
| [push35_tilt](01_original_baseline/push35_tilt.mp4) | 放置成功 | [2](trials/01_original_baseline/push35_tilt/decisions.csv) |
| [push25_matched](01_original_baseline/push25_matched.mp4) | 放置成功 | [2](trials/01_original_baseline/push25_matched/decisions.csv) |

## 02_fixture_and_physics

| 录像 | 结果 | 核对的最小代价决策 |
|---|---|---:|
| [nominal](02_fixture_and_physics/nominal.mp4) | 放置成功 | [2](trials/02_fixture_and_physics/nominal/decisions.csv) |
| [left](02_fixture_and_physics/left.mp4) | 退出或未通过 | [1](trials/02_fixture_and_physics/left/decisions.csv) |
| [right](02_fixture_and_physics/right.mp4) | 退出或未通过 | [1](trials/02_fixture_and_physics/right/decisions.csv) |
| [push](02_fixture_and_physics/push.mp4) | 放置成功 | [2](trials/02_fixture_and_physics/push/decisions.csv) |

## 03_camera_localization

| 录像 | 结果 | 核对的最小代价决策 |
|---|---|---:|
| [nominal](03_camera_localization/nominal.mp4) | 放置成功 | [48](trials/03_camera_localization/nominal/decisions.csv) |
| [recover](03_camera_localization/recover.mp4) | 放置成功 | [50](trials/03_camera_localization/recover/decisions.csv) |
| [stop](03_camera_localization/stop.mp4) | 退出或未通过 | [11](trials/03_camera_localization/stop/decisions.csv) |

## 04_grasp_and_recovery

| 录像 | 结果 | 核对的最小代价决策 |
|---|---|---:|
| [nominal · adaptive](04_grasp_and_recovery/nominal__adaptive.mp4) | 放置成功 | [50](trials/04_grasp_and_recovery/nominal__adaptive/decisions.csv) |
| [push · baseline](04_grasp_and_recovery/push__baseline.mp4) | 放置成功 | [53](trials/04_grasp_and_recovery/push__baseline/decisions.csv) |
| [push · clamp](04_grasp_and_recovery/push__clamp.mp4) | 放置成功 | [57](trials/04_grasp_and_recovery/push__clamp/decisions.csv) |
| [push · adaptive](04_grasp_and_recovery/push__adaptive.mp4) | 放置成功 | [48](trials/04_grasp_and_recovery/push__adaptive/decisions.csv) |
| [high_force · adaptive](04_grasp_and_recovery/high_force__adaptive.mp4) | 放置成功 | [48](trials/04_grasp_and_recovery/high_force__adaptive/decisions.csv) |
| [combined · adaptive](04_grasp_and_recovery/combined__adaptive.mp4) | 放置成功 | [50](trials/04_grasp_and_recovery/combined__adaptive/decisions.csv) |

## 05_ablation_experiments

| 录像 | 结果 | 核对的最小代价决策 |
|---|---|---:|
| [nominal · full](05_ablation_experiments/nominal__full.mp4) | 放置成功 | [51](trials/05_ablation_experiments/nominal__full/decisions.csv) |
| [nominal · no_trim](05_ablation_experiments/nominal__no_trim.mp4) | 放置成功 | [49](trials/05_ablation_experiments/nominal__no_trim/decisions.csv) |
| [nominal · no_vision_recovery](05_ablation_experiments/nominal__no_vision_recovery.mp4) | 放置成功 | [51](trials/05_ablation_experiments/nominal__no_vision_recovery/decisions.csv) |
| [dropout · full](05_ablation_experiments/dropout__full.mp4) | 放置成功 | [50](trials/05_ablation_experiments/dropout__full/decisions.csv) |
| [dropout · no_trim](05_ablation_experiments/dropout__no_trim.mp4) | 放置成功 | [53](trials/05_ablation_experiments/dropout__no_trim/decisions.csv) |
| [dropout · no_vision_recovery](05_ablation_experiments/dropout__no_vision_recovery.mp4) | 退出或未通过 | [10](trials/05_ablation_experiments/dropout__no_vision_recovery/decisions.csv) |
| [push · full](05_ablation_experiments/push__full.mp4) | 放置成功 | [48](trials/05_ablation_experiments/push__full/decisions.csv) |
| [push · no_trim](05_ablation_experiments/push__no_trim.mp4) | 放置成功 | [55](trials/05_ablation_experiments/push__no_trim/decisions.csv) |
| [push · no_vision_recovery](05_ablation_experiments/push__no_vision_recovery.mp4) | 放置成功 | [48](trials/05_ablation_experiments/push__no_vision_recovery/decisions.csv) |
| [push · fixed_preload](05_ablation_experiments/push__fixed_preload.mp4) | 放置成功 | [57](trials/05_ablation_experiments/push__fixed_preload/decisions.csv) |
| [push · baseline](05_ablation_experiments/push__baseline.mp4) | 放置成功 | [55](trials/05_ablation_experiments/push__baseline/decisions.csv) |
| [combined · full](05_ablation_experiments/combined__full.mp4) | 放置成功 | [52](trials/05_ablation_experiments/combined__full/decisions.csv) |
| [combined · no_trim](05_ablation_experiments/combined__no_trim.mp4) | 放置成功 | [55](trials/05_ablation_experiments/combined__no_trim/decisions.csv) |
| [combined · no_vision_recovery](05_ablation_experiments/combined__no_vision_recovery.mp4) | 退出或未通过 | [10](trials/05_ablation_experiments/combined__no_vision_recovery/decisions.csv) |
| [trim_limit · full](05_ablation_experiments/trim_limit__full.mp4) | 放置成功 | [52](trials/05_ablation_experiments/trim_limit__full/decisions.csv) |
| [trim_limit · no_trim](05_ablation_experiments/trim_limit__no_trim.mp4) | 放置成功 | [52](trials/05_ablation_experiments/trim_limit__no_trim/decisions.csv) |

## 06_feedback_docking

| 录像 | 结果 | 核对的最小代价决策 |
|---|---|---:|
| [nominal · locked](06_feedback_docking/nominal__locked.mp4) | 放置成功 | [48](trials/06_feedback_docking/nominal__locked/decisions.csv) |
| [nominal · revised](06_feedback_docking/nominal__revised.mp4) | 放置成功 | [48](trials/06_feedback_docking/nominal__revised/decisions.csv) |
| [positive · locked](06_feedback_docking/positive__locked.mp4) | 放置成功 | [47](trials/06_feedback_docking/positive__locked/decisions.csv) |
| [positive · revised](06_feedback_docking/positive__revised.mp4) | 放置成功 | [47](trials/06_feedback_docking/positive__revised/decisions.csv) |
| [negative · locked](06_feedback_docking/negative__locked.mp4) | 放置成功 | [51](trials/06_feedback_docking/negative__locked/decisions.csv) |
| [negative · revised](06_feedback_docking/negative__revised.mp4) | 放置成功 | [49](trials/06_feedback_docking/negative__revised/decisions.csv) |
| [combined · revised](06_feedback_docking/combined__revised.mp4) | 放置成功 | [50](trials/06_feedback_docking/combined__revised/decisions.csv) |
| [overload · revised](06_feedback_docking/overload__revised.mp4) | 放置成功 | [47](trials/06_feedback_docking/overload__revised/decisions.csv) |

## 07_movable_tray

| 录像 | 结果 | 核对的最小代价决策 |
|---|---|---:|
| [stationary · adaptive](07_movable_tray/stationary__adaptive.mp4) | 放置成功 | [50](trials/07_movable_tray/stationary__adaptive/decisions.csv) |
| [carry · adaptive](07_movable_tray/carry__adaptive.mp4) | 放置成功 | [48](trials/07_movable_tray/carry__adaptive/decisions.csv) |
| [carry · frozen](07_movable_tray/carry__frozen.mp4) | 退出或未通过 | [49](trials/07_movable_tray/carry__frozen/decisions.csv) |
| [orient · adaptive](07_movable_tray/orient__adaptive.mp4) | 放置成功 | [55](trials/07_movable_tray/orient__adaptive/decisions.csv) |
| [orient · frozen](07_movable_tray/orient__frozen.mp4) | 退出或未通过 | [49](trials/07_movable_tray/orient__frozen/decisions.csv) |
| [lower · adaptive](07_movable_tray/lower__adaptive.mp4) | 放置成功 | [57](trials/07_movable_tray/lower__adaptive/decisions.csv) |
| [lower · frozen](07_movable_tray/lower__frozen.mp4) | 退出或未通过 | [48](trials/07_movable_tray/lower__frozen/decisions.csv) |
| [twice · adaptive](07_movable_tray/twice__adaptive.mp4) | 放置成功 | [63](trials/07_movable_tray/twice__adaptive/decisions.csv) |
| [twice · frozen](07_movable_tray/twice__frozen.mp4) | 退出或未通过 | [48](trials/07_movable_tray/twice__frozen/decisions.csv) |
| [outside · adaptive](07_movable_tray/outside__adaptive.mp4) | 放置成功 | [48](trials/07_movable_tray/outside__adaptive/decisions.csv) |

## 08_random_cart_tracking

| 录像 | 结果 | 核对的最小代价决策 |
|---|---|---:|
| [cross · tracking](08_random_cart_tracking/cross__tracking.mp4) | 放置成功 | [69](trials/08_random_cart_tracking/cross__tracking/decisions.csv) |
| [reverse · tracking](08_random_cart_tracking/reverse__tracking.mp4) | 放置成功 | [62](trials/08_random_cart_tracking/reverse__tracking/decisions.csv) |
| [waypoints · tracking](08_random_cart_tracking/waypoints__tracking.mp4) | 放置成功 | [71](trials/08_random_cart_tracking/waypoints__tracking/decisions.csv) |
| [integrated_transfer · tracking](08_random_cart_tracking/integrated_transfer__tracking.mp4) | 放置成功 | [81](trials/08_random_cart_tracking/integrated_transfer__tracking/decisions.csv) |

## 09_single_cart_avoidance

| 录像 | 结果 | 核对的最小代价决策 |
|---|---|---:|
| [clear · detour](09_single_cart_avoidance/clear__detour.mp4) | 放置成功 | [48](trials/09_single_cart_avoidance/clear__detour/decisions.csv) |
| [cross · ignore](09_single_cart_avoidance/cross__ignore.mp4) | 放置成功 | [65](trials/09_single_cart_avoidance/cross__ignore/decisions.csv) |
| [cross · wait](09_single_cart_avoidance/cross__wait.mp4) | 退出或未通过 | [9](trials/09_single_cart_avoidance/cross__wait/decisions.csv) |
| [cross · detour](09_single_cart_avoidance/cross__detour.mp4) | 放置成功 | [65](trials/09_single_cart_avoidance/cross__detour/decisions.csv) |
| [dropout · detour](09_single_cart_avoidance/dropout__detour.mp4) | 放置成功 | [67](trials/09_single_cart_avoidance/dropout__detour/decisions.csv) |
| [park · ignore](09_single_cart_avoidance/park__ignore.mp4) | 放置成功 | [67](trials/09_single_cart_avoidance/park__ignore/decisions.csv) |
| [park · wait](09_single_cart_avoidance/park__wait.mp4) | 退出或未通过 | [6](trials/09_single_cart_avoidance/park__wait/decisions.csv) |
| [park · detour](09_single_cart_avoidance/park__detour.mp4) | 放置成功 | [67](trials/09_single_cart_avoidance/park__detour/decisions.csv) |
| [mixed · detour](09_single_cart_avoidance/mixed__detour.mp4) | 放置成功 | [77](trials/09_single_cart_avoidance/mixed__detour/decisions.csv) |
| [blocked · detour](09_single_cart_avoidance/blocked__detour.mp4) | 放置成功 | [69](trials/09_single_cart_avoidance/blocked__detour/decisions.csv) |
| [blind · detour](09_single_cart_avoidance/blind__detour.mp4) | 退出或未通过 | [11](trials/09_single_cart_avoidance/blind__detour/decisions.csv) |

## 10_two_cart_planning

| 录像 | 结果 | 核对的最小代价决策 |
|---|---|---:|
| [traffic · adaptive](10_two_cart_planning/traffic__adaptive.mp4) | 放置成功 | [70](trials/10_two_cart_planning/traffic__adaptive/decisions.csv) |
| [park · adaptive](10_two_cart_planning/park__adaptive.mp4) | 放置成功 | [79](trials/10_two_cart_planning/park__adaptive/decisions.csv) |
| [change · adaptive](10_two_cart_planning/change__adaptive.mp4) | 放置成功 | [62](trials/10_two_cart_planning/change__adaptive/decisions.csv) |
| [dropout · adaptive](10_two_cart_planning/dropout__adaptive.mp4) | 放置成功 | [64](trials/10_two_cart_planning/dropout__adaptive/decisions.csv) |
| [blind · adaptive](10_two_cart_planning/blind__adaptive.mp4) | 退出或未通过 | [10](trials/10_two_cart_planning/blind__adaptive/decisions.csv) |

## 11_full_system_validation

| 录像 | 结果 | 核对的最小代价决策 |
|---|---|---:|
| [nominal · adaptive](11_full_system_validation/nominal__adaptive.mp4) | 放置成功 | [50](trials/11_full_system_validation/nominal__adaptive/decisions.csv) |
| [traffic · adaptive](11_full_system_validation/traffic__adaptive.mp4) | 放置成功 | [72](trials/11_full_system_validation/traffic__adaptive/decisions.csv) |
| [traffic · fixed](11_full_system_validation/traffic__fixed.mp4) | 放置成功 | [61](trials/11_full_system_validation/traffic__fixed/decisions.csv) |
| [traffic · wait](11_full_system_validation/traffic__wait.mp4) | 退出或未通过 | [8](trials/11_full_system_validation/traffic__wait/decisions.csv) |
| [park · adaptive](11_full_system_validation/park__adaptive.mp4) | 放置成功 | [77](trials/11_full_system_validation/park__adaptive/decisions.csv) |
| [park · fixed](11_full_system_validation/park__fixed.mp4) | 放置成功 | [60](trials/11_full_system_validation/park__fixed/decisions.csv) |
| [park · wait](11_full_system_validation/park__wait.mp4) | 退出或未通过 | [6](trials/11_full_system_validation/park__wait/decisions.csv) |
| [change · adaptive](11_full_system_validation/change__adaptive.mp4) | 放置成功 | [64](trials/11_full_system_validation/change__adaptive/decisions.csv) |
| [change · fixed](11_full_system_validation/change__fixed.mp4) | 放置成功 | [63](trials/11_full_system_validation/change__fixed/decisions.csv) |
| [change · wait](11_full_system_validation/change__wait.mp4) | 退出或未通过 | [8](trials/11_full_system_validation/change__wait/decisions.csv) |
| [traffic_dropout · adaptive](11_full_system_validation/traffic_dropout__adaptive.mp4) | 放置成功 | [70](trials/11_full_system_validation/traffic_dropout__adaptive/decisions.csv) |
| [traffic_impulse · adaptive](11_full_system_validation/traffic_impulse__adaptive.mp4) | 放置成功 | [62](trials/11_full_system_validation/traffic_impulse__adaptive/decisions.csv) |
| [persistent_loss · adaptive](11_full_system_validation/persistent_loss__adaptive.mp4) | 退出或未通过 | [11](trials/11_full_system_validation/persistent_loss__adaptive/decisions.csv) |

## 12_optimized_system

| 录像 | 结果 | 核对的最小代价决策 |
|---|---|---:|
| [nominal · adaptive](12_optimized_system/nominal__adaptive.mp4) | 放置成功 | [49](trials/12_optimized_system/nominal__adaptive/decisions.csv) |
| [crossing · adaptive](12_optimized_system/crossing__adaptive.mp4) | 放置成功 | [68](trials/12_optimized_system/crossing__adaptive/decisions.csv) |
| [combined_carry · adaptive](12_optimized_system/combined_carry__adaptive.mp4) | 放置成功 | [71](trials/12_optimized_system/combined_carry__adaptive/decisions.csv) |
| [combined_carry · frozen_target](12_optimized_system/combined_carry__frozen_target.mp4) | 退出或未通过 | [68](trials/12_optimized_system/combined_carry__frozen_target/decisions.csv) |
| [combined_lower · adaptive](12_optimized_system/combined_lower__adaptive.mp4) | 放置成功 | [75](trials/12_optimized_system/combined_lower__adaptive/decisions.csv) |
| [combined_lower · frozen_target](12_optimized_system/combined_lower__frozen_target.mp4) | 退出或未通过 | [69](trials/12_optimized_system/combined_lower__frozen_target/decisions.csv) |
| [side · adaptive](12_optimized_system/side__adaptive.mp4) | 放置成功 | [49](trials/12_optimized_system/side__adaptive/decisions.csv) |
| [side · wait](12_optimized_system/side__wait.mp4) | 放置成功 | [50](trials/12_optimized_system/side__wait/decisions.csv) |
| [slow_left · adaptive](12_optimized_system/slow_left__adaptive.mp4) | 放置成功 | [49](trials/12_optimized_system/slow_left__adaptive/decisions.csv) |
| [stalled_left · adaptive](12_optimized_system/stalled_left__adaptive.mp4) | 退出或未通过 | [0](trials/12_optimized_system/stalled_left__adaptive/decisions.csv) |

## 13_markerless_continuous_motion

| 录像 | 结果 | 核对的最小代价决策 |
|---|---|---:|
| [combined · adaptive · trial_01](13_markerless_continuous_motion/combined__adaptive__trial_01.mp4) | 放置成功 | [99](trials/13_markerless_continuous_motion/combined__adaptive__trial_01/decisions.csv) |
| [combined · adaptive · trial_02](13_markerless_continuous_motion/combined__adaptive__trial_02.mp4) | 放置成功 | [73](trials/13_markerless_continuous_motion/combined__adaptive__trial_02/decisions.csv) |
| [combined · adaptive · trial_03](13_markerless_continuous_motion/combined__adaptive__trial_03.mp4) | 放置成功 | [73](trials/13_markerless_continuous_motion/combined__adaptive__trial_03/decisions.csv) |
| [combined · wait · trial_01](13_markerless_continuous_motion/combined__wait__trial_01.mp4) | 退出或未通过 | [78](trials/13_markerless_continuous_motion/combined__wait__trial_01/decisions.csv) |
| [combined · wait · trial_02](13_markerless_continuous_motion/combined__wait__trial_02.mp4) | 退出或未通过 | [81](trials/13_markerless_continuous_motion/combined__wait__trial_02/decisions.csv) |
| [combined · wait · trial_03](13_markerless_continuous_motion/combined__wait__trial_03.mp4) | 退出或未通过 | [81](trials/13_markerless_continuous_motion/combined__wait__trial_03/decisions.csv) |
| [moving_obstacle · adaptive · trial_01](13_markerless_continuous_motion/moving_obstacle__adaptive__trial_01.mp4) | 放置成功 | [68](trials/13_markerless_continuous_motion/moving_obstacle__adaptive__trial_01/decisions.csv) |
| [moving_obstacle · adaptive · trial_02](13_markerless_continuous_motion/moving_obstacle__adaptive__trial_02.mp4) | 放置成功 | [68](trials/13_markerless_continuous_motion/moving_obstacle__adaptive__trial_02/decisions.csv) |
| [moving_obstacle · adaptive · trial_03](13_markerless_continuous_motion/moving_obstacle__adaptive__trial_03.mp4) | 放置成功 | [67](trials/13_markerless_continuous_motion/moving_obstacle__adaptive__trial_03/decisions.csv) |
| [moving_target · adaptive · trial_01](13_markerless_continuous_motion/moving_target__adaptive__trial_01.mp4) | 放置成功 | [57](trials/13_markerless_continuous_motion/moving_target__adaptive__trial_01/decisions.csv) |
| [moving_target · adaptive · trial_02](13_markerless_continuous_motion/moving_target__adaptive__trial_02.mp4) | 放置成功 | [61](trials/13_markerless_continuous_motion/moving_target__adaptive__trial_02/decisions.csv) |
| [moving_target · adaptive · trial_03](13_markerless_continuous_motion/moving_target__adaptive__trial_03.mp4) | 放置成功 | [63](trials/13_markerless_continuous_motion/moving_target__adaptive__trial_03/decisions.csv) |
| [static · adaptive · trial_01](13_markerless_continuous_motion/static__adaptive__trial_01.mp4) | 放置成功 | [48](trials/13_markerless_continuous_motion/static__adaptive__trial_01/decisions.csv) |
| [static · adaptive · trial_02](13_markerless_continuous_motion/static__adaptive__trial_02.mp4) | 放置成功 | [51](trials/13_markerless_continuous_motion/static__adaptive__trial_02/decisions.csv) |
| [static · adaptive · trial_03](13_markerless_continuous_motion/static__adaptive__trial_03.mp4) | 放置成功 | [49](trials/13_markerless_continuous_motion/static__adaptive__trial_03/decisions.csv) |

## 14_fast_target_multi_obstacle

| 录像 | 结果 | 核对的最小代价决策 |
|---|---|---:|
| [fast_tray · three_obstacles · adaptive · trial_01](14_fast_target_multi_obstacle/fast_tray__three_obstacles__adaptive__trial_01.mp4) | 放置成功 | [89](trials/14_fast_target_multi_obstacle/fast_tray__three_obstacles__adaptive__trial_01/decisions.csv) |
| [fast_tray · three_obstacles · adaptive · trial_02](14_fast_target_multi_obstacle/fast_tray__three_obstacles__adaptive__trial_02.mp4) | 放置成功 | [75](trials/14_fast_target_multi_obstacle/fast_tray__three_obstacles__adaptive__trial_02/decisions.csv) |
| [fast_tray · three_obstacles · adaptive · trial_03](14_fast_target_multi_obstacle/fast_tray__three_obstacles__adaptive__trial_03.mp4) | 放置成功 | [71](trials/14_fast_target_multi_obstacle/fast_tray__three_obstacles__adaptive__trial_03/decisions.csv) |
| [fast_tray · three_obstacles · wait · trial_01](14_fast_target_multi_obstacle/fast_tray__three_obstacles__wait__trial_01.mp4) | 退出或未通过 | [58](trials/14_fast_target_multi_obstacle/fast_tray__three_obstacles__wait__trial_01/decisions.csv) |

## 15_continuous_lateral_three_views

| 录像 | 结果 | 核对的最小代价决策 |
|---|---|---:|
| [continuous_lateral_tray · adaptive · trial_01](15_continuous_lateral_three_views/continuous_lateral_tray__adaptive__trial_01.mp4) | 退出或未通过 | [23](trials/15_continuous_lateral_three_views/continuous_lateral_tray__adaptive__trial_01/decisions.csv) |
| [continuous_lateral_tray · adaptive · trial_02](15_continuous_lateral_three_views/continuous_lateral_tray__adaptive__trial_02.mp4) | 放置成功 | [135](trials/15_continuous_lateral_three_views/continuous_lateral_tray__adaptive__trial_02/decisions.csv) |
| [continuous_lateral_tray · adaptive · trial_03](15_continuous_lateral_three_views/continuous_lateral_tray__adaptive__trial_03.mp4) | 退出或未通过 | [39](trials/15_continuous_lateral_three_views/continuous_lateral_tray__adaptive__trial_03/decisions.csv) |

## 16_expanded_obstacle_motion

| 录像 | 结果 | 核对的最小代价决策 |
|---|---|---:|
| [expanded_obstacle_motion · yellow_bottom](16_expanded_obstacle_motion/expanded_obstacle_motion__yellow_bottom.mp4) | 放置成功 | [76](trials/16_expanded_obstacle_motion/expanded_obstacle_motion__yellow_bottom/decisions.csv) |
| [expanded_obstacle_motion · yellow_middle](16_expanded_obstacle_motion/expanded_obstacle_motion__yellow_middle.mp4) | 放置成功 | [102](trials/16_expanded_obstacle_motion/expanded_obstacle_motion__yellow_middle/decisions.csv) |
| [expanded_obstacle_motion · yellow_top](16_expanded_obstacle_motion/expanded_obstacle_motion__yellow_top.mp4) | 退出或未通过 | [187](trials/16_expanded_obstacle_motion/expanded_obstacle_motion__yellow_top/decisions.csv) |

## 17_unseen_motion_validation

| 录像 | 结果 | 核对的最小代价决策 |
|---|---|---:|
| [unseen_motion · trial_01](17_unseen_motion_validation/unseen_motion__trial_01.mp4) | 放置成功 | [62](trials/17_unseen_motion_validation/unseen_motion__trial_01/decisions.csv) |
| [unseen_motion · trial_02](17_unseen_motion_validation/unseen_motion__trial_02.mp4) | 放置成功 | [103](trials/17_unseen_motion_validation/unseen_motion__trial_02/decisions.csv) |
| [unseen_motion · trial_03](17_unseen_motion_validation/unseen_motion__trial_03.mp4) | 放置成功 | [93](trials/17_unseen_motion_validation/unseen_motion__trial_03/decisions.csv) |
| [unseen_motion · trial_04](17_unseen_motion_validation/unseen_motion__trial_04.mp4) | 退出或未通过 | [100](trials/17_unseen_motion_validation/unseen_motion__trial_04/decisions.csv) |
| [unseen_motion · trial_05](17_unseen_motion_validation/unseen_motion__trial_05.mp4) | 放置成功 | [62](trials/17_unseen_motion_validation/unseen_motion__trial_05/decisions.csv) |
| [unseen_motion · trial_06](17_unseen_motion_validation/unseen_motion__trial_06.mp4) | 退出或未通过 | [51](trials/17_unseen_motion_validation/unseen_motion__trial_06/decisions.csv) |
