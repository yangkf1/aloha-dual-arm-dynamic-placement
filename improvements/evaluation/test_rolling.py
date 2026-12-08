"""Regression checks for rolling-planner progress and the visible intercept."""

import unittest
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from improvements.controller.rolling import RollingController, approach_time, recovery_allowed, stalled
from improvements.controller.safety import SafetyController


class RollingTest(unittest.TestCase):
    def test_low_yellow_prediction_preserves_lateral_escape(self):
        controller = object.__new__(RollingController)
        controller.dimensions = np.array([.18, .20, .08])
        controller.measured = lambda *_: SimpleNamespace(radius=.025)
        center = np.array([.055, .12, .03])
        velocity = np.array([0., 0., -.02])
        controller.tracks = {"yellow": SimpleNamespace(predict=lambda *_: (center, 0., velocity, .004))}
        controller.route_name = "direct"
        controller.planner_events = []
        start = np.array([0., 0., .18, 0.])
        controller._configure_carry(1., SimpleNamespace(center=start[:3]))
        self.assertEqual(controller.carry_profile, "short")
        self.assertTrue(controller.closes_yellow_corridor(start + [0., .02, 0., 0.], start, 1., .24))
        self.assertFalse(controller.closes_yellow_corridor(start + [-.12, .02, 0., 0.], start, 1., .24))

    def test_ascending_ball_does_not_switch_carry_profile(self):
        controller = object.__new__(RollingController)
        controller.measured = lambda *_: SimpleNamespace(radius=.025)
        controller.tracks = {"yellow": SimpleNamespace(
            predict=lambda *_: (np.array([.055, .12, .03]), 0., np.array([0., 0., .04]), .004))}
        controller._configure_carry(1., SimpleNamespace(center=np.zeros(3)))
        self.assertEqual(controller.carry_profile, "standard")
        self.assertTrue(controller.yellow_height_clears_corridor)

    def test_brief_lateness_keeps_executing_the_checked_segment(self):
        controller = object.__new__(RollingController)
        controller.pending = (1., Future())
        controller.plan = object()
        controller.plan_start = .86
        controller.hold_start = None
        controller.route_name = "direct"
        controller.decisions = []
        with patch.object(SafetyController, "adopt_search") as adopt:
            controller.adopt_search(1.)
            adopt.assert_not_called()
            controller.adopt_search(1.030)
            adopt.assert_called_once_with(1.030)

    def test_alternate_rechecks_braking_clearance_at_handoff(self):
        for clearance in (.005, .008):
            with self.subTest(clearance=clearance):
                controller = object.__new__(RollingController)
                previous, alternate, motors = object(), object(), object()
                controller.plan = previous
                controller.plan_start = .82
                controller.phase = "Carry and avoid"
                controller.route_name = "direct"
                controller.guard_motors = motors
                controller.hold_start = None
                controller.switch_route = True
                controller.decisions = []
                controller.planning_ms = []
                controller.planner_events = []
                future = Future()
                candidate = (1., "left", alternate, .04, .7)
                future.set_result((candidate, [{"active_switch": True, "selected": True}], 12.))
                controller.pending = (1., future)
                with patch.object(controller, "_stopping_clearance", return_value=clearance) as check:
                    controller.adopt_search(1.)
                    check.assert_called_once_with(alternate, motors, 1.)
                self.assertIsNone(controller.pending)
                if clearance < .006:
                    self.assertIs(controller.plan, previous)
                    self.assertEqual(controller.planner_events[-1]["event"], "backup rejected at handoff")
                else:
                    self.assertIs(controller.plan, alternate)
                    self.assertEqual(controller.route_name, "left")
                    self.assertFalse(controller.switch_route)

    def test_seating_window_is_bounded_and_requires_close_alignment(self):
        controller = object.__new__(RollingController)
        controller.phase = "Align and lower"
        controller.plan = object()
        controller.hold_start = None
        controller.route_name = "direct"
        controller.finish_deadline = None
        controller.planner_events = []
        controller.trim = np.zeros(3)
        controller.guard_motors = object()
        controller.motion_state = lambda now: (np.zeros(4), None, None)
        controller.ik_command = lambda *_: True
        box = SimpleNamespace(center=np.array([.04, 0., 0.]), yaw=0.)
        tray = SimpleNamespace(center=np.zeros(3), yaw=0.)
        controller.measured = lambda name, *_: box if name == "box" else tray
        self.assertFalse(controller._finish_at_receiver(24.))
        box.center[0] = .006
        self.assertTrue(controller._finish_at_receiver(24.))
        self.assertFalse(controller._finish_at_receiver(25.25))

    def test_stalled_flag_never_replaces_a_feasible_incumbent(self):
        controller = object.__new__(RollingController)
        controller.phase = "Carry and avoid"
        controller.policy = SimpleNamespace(detour=True)
        controller._obstacle_tracks = lambda: [object()]
        controller.decisions = []
        controller.switch_route = True
        incumbent = object()
        with patch.object(SafetyController, "select_motion", return_value=incumbent):
            self.assertIs(controller.select_motion(None, None, None, 1.), incumbent)

    def test_recovery_does_not_interrupt_a_brief_hold_or_an_active_backup(self):
        self.assertFalse(recovery_allowed(None, 2., 0.))
        self.assertFalse(recovery_allowed((1., "blocked"), 1.5, 0.))
        self.assertFalse(recovery_allowed((1., "blocked"), 2., 2.1))
        self.assertTrue(recovery_allowed((1., "blocked"), 2., 1.8))

    def test_progress_detector_requires_a_full_window(self):
        samples = [(0., np.array([0., 0., .16])), (.40, np.array([0., 0., .16]))]
        self.assertFalse(stalled(samples))
        self.assertTrue(stalled(samples + [(1., np.array([.006, .010, .18]))]))
        self.assertFalse(stalled(samples + [(1., np.array([.006, .058, .24]))]))
        self.assertFalse(stalled(samples + [(1., np.array([.006, .010, .24]))]))

    def test_search_offers_two_camera_predicted_intercepts(self):
        controller = object.__new__(RollingController)
        controller.switch_route = False
        controller.pick = np.array([0., -.16, 0., 0.])
        controller.support_goal = lambda now, lead: (np.array([.02 + .032 * lead, .21, .034, .3]),
                                                     np.array([.032, 0., 0.]))
        actions = list(controller._candidates(np.array([0., -.10, .17, 0.]), np.array([0., .2, .15, 0.]), 2.))
        self.assertEqual([item.name for item in actions[:2]], ["intercept-0.18", "intercept-0.50"])
        self.assertGreater(actions[1].target[0], actions[0].target[0])
        self.assertAlmostEqual(actions[1].velocity[0], .032)
        self.assertTrue(any(action.target[0] < 0 for action in actions[2:]))
        self.assertTrue(any(action.target[0] > 0 for action in actions[2:]))

    def test_completion_estimate_counts_distance_and_height(self):
        goal = np.zeros(4)
        near = np.array([.1, 0., .04, 0.])
        self.assertGreater(approach_time(near, goal, np.array([.02, 0., 0.])),
                           approach_time(near, goal, np.zeros(3)))
        self.assertGreater(approach_time(np.array([.1, 0., .18, 0.]), goal, np.zeros(3)),
                           approach_time(near, goal, np.zeros(3)))


if __name__ == "__main__":
    unittest.main()
