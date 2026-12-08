"""Acceptance conditions for sensor-driven docking and interrupted release."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from improvements.controller.docking import DockingController, DockObservation, relative_pose, tray_pose


class DockingTest(unittest.TestCase):
    def test_capture_depends_on_relative_velocity(self):
        pose = np.zeros(4)
        traveling = np.array([.075, 0., 0.])
        following = DockObservation(pose, pose, traveling, traveling, .12, .12)
        passing = DockObservation(pose, pose, np.zeros(3), traveling, .12, .12)
        self.assertTrue(following.seated())
        self.assertFalse(passing.seated(opening=True))

    def test_opening_rejects_persistent_loss_of_alignment(self):
        controller = object.__new__(DockingController)
        controller.opening_mismatch_since = None
        pose = np.zeros(4)
        fast = DockObservation(pose, pose, np.array([.08, 0., 0.]), np.zeros(3), 0., 0.)
        settled = DockObservation(pose, pose, np.zeros(3), np.zeros(3), 0., 0.)
        self.assertFalse(controller._opening_outside_window(1., fast))
        self.assertFalse(controller._opening_outside_window(1.04, settled))
        self.assertFalse(controller._opening_outside_window(1.08, fast))
        self.assertTrue(controller._opening_outside_window(1.16, fast))
        shifted = DockObservation(pose + [.019, 0., 0., 0.], pose, np.zeros(3), np.zeros(3), 0., 0.)
        self.assertTrue(controller._opening_outside_window(1.17, shifted))

    def test_tray_local_offset_follows_rotation(self):
        original = np.array([.10, .20, .04, .1])
        box = original + [.012, 0., .001, .02]
        shifted = np.array([.16, .24, .04, np.pi / 2 + .1])
        tracked = tray_pose(relative_pose(box, original), shifted)
        np.testing.assert_allclose(tracked, shifted + [0., .012, .001, .02])

    def test_receiver_sweep_includes_visually_observed_handles(self):
        controller = object.__new__(DockingController)
        controller.dimensions = np.array([.21, .14, .13])
        controller.handles = np.array([[-.147, 0., .12], [.147, 0., .12]])
        controller.risk_samples = np.array([[.162, 0., .12, .018]])
        self.assertLess(controller._receiver_clearance(np.zeros(4)), 0.)
        self.assertGreater(controller._receiver_clearance(np.array([-.012, 0., 0., 0.])), 0.)

    def test_protection_resets_opening_and_requires_regrip(self):
        controller = object.__new__(DockingController)
        controller.phase = "Open grippers"
        controller.opening_offset = np.zeros(4)
        controller.grip = .017
        controller.hold_grip = .005
        controller.guard_motors = None
        controller.events = []
        controller.dock_events = []
        controller.stable_since = 1.
        controller._abort_opening(1.12, "release interrupted by protection")
        self.assertEqual(controller.phase, "Align and lower")
        self.assertIsNone(controller.opening_offset)
        self.assertIsNone(controller.stable_since)
        self.assertTrue(controller.needs_regrip)

    def test_regrip_waits_for_encoders_to_confirm_capture(self):
        controller = object.__new__(DockingController)
        controller.hold_grip = .005
        controller.needs_regrip = True
        controller.dock_events = []
        pose = np.zeros(4)
        observation = DockObservation(pose, pose, np.zeros(3), np.zeros(3), 0., 0.)
        motors = SimpleNamespace(fingers=np.full(4, .027))
        with patch.object(DockingController, "_can_capture", return_value=True):
            controller._regrip(1., motors, observation)
            self.assertTrue(controller.needs_regrip)
            self.assertEqual(controller.grip, controller.hold_grip)
            motors.fingers[:] = .013
            controller._regrip(1.06, motors, observation)
        self.assertFalse(controller.needs_regrip)

    def test_carry_continuation_requires_a_verified_brake(self):
        for brake_clear in (False, True):
            with self.subTest(brake_clear=brake_clear):
                controller = object.__new__(DockingController)
                controller.phase = "Carry and avoid"
                controller.hold_start = None
                controller.carry_profile = "short"
                controller.policy = SimpleNamespace(flight_guard=True)
                controller.plan_start = 1.
                controller.scan_horizon = .40
                controller.route_name = "direct"
                controller.checked_carry_plan = None
                controller.dock_events = []
                controller.plan = SimpleNamespace(duration=.4, at_time=lambda _: (np.zeros(4),) * 3)
                box = SimpleNamespace(center=np.zeros(3))
                obstacle_track = SimpleNamespace(samples=[(1.14, None)])
                with (patch.object(DockingController, "measured", return_value=box),
                      patch.object(DockingController, "_obstacle_tracks", return_value=[("yellow", obstacle_track)]),
                      patch.object(DockingController, "_segment_clear", side_effect=[True, brake_clear]) as check):
                    self.assertEqual(controller.carry_plan_expired(1.18, object()), not brake_clear)
                self.assertEqual(check.call_count, 2)
                self.assertEqual(bool(controller.dock_events), brake_clear)

    def test_release_requires_fresh_stability_after_the_jaws_open(self):
        controller = object.__new__(DockingController)
        controller.phase = "Open grippers"
        controller.phase_start = 1.
        controller.open_grip = .030
        controller.hold_grip = .005
        controller.needs_regrip = False
        controller.release_s = None
        controller.hold_start = None
        controller.stable_since = None
        controller.trim = np.zeros(3)
        controller.events = []
        pose = np.zeros(4)
        motors = SimpleNamespace(fingers=np.full(4, .028))
        good = DockObservation(pose, pose, np.zeros(3), np.zeros(3), 0., 0.)
        drifting = DockObservation(pose, pose, np.array([.07, 0., 0.]), np.zeros(3), 0., 0.)
        with patch.object(DockingController, "motion_state", return_value=(pose, None, None)):
            controller._update_dock_grip(1.43, motors, good)
            controller._update_dock_grip(1.49, motors, drifting)
            controller._update_dock_grip(1.55, motors, good)
            self.assertIsNone(controller.release_s)
            controller._update_dock_grip(1.66, motors, good)
        self.assertEqual(controller.release_s, 1.66)
        self.assertEqual(controller.phase, "Withdraw")


if __name__ == "__main__":
    unittest.main()
