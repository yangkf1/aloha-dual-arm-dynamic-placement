"""Exercise full-duration backup validation and clearance limits."""

import unittest
from concurrent.futures import Future
from types import SimpleNamespace

import numpy as np

from improvements.controller.safety import (
    Clearance, SafetyController, backup_is_clear, preview_joint_pose, retained_pose, sample_times,
    short_escape_improves_clearance,
)


class SafetyTest(unittest.TestCase):
    def test_withdraw_tracks_tray_and_backs_out_before_lifting(self):
        controller = object.__new__(SafetyController)
        controller.phase_start = 1.
        controller.release_pose_in_tray = np.array([.006, -.002, 0., .01])
        controller.measured = lambda *args: True
        controller.support_goal = lambda now, lead: (np.array([now * .02, .2, .03, 0.]), None)
        commands = []
        controller.ik_command = lambda goal, motors, backoff: commands.append((goal, backoff)) or True
        controller._withdraw(1.35, None, .012)
        controller._withdraw(1.58, None, .012)
        controller._withdraw(1.75, None, .012)
        np.testing.assert_allclose(commands[0][0][:3], [.033, .198, .034])
        self.assertLess(commands[0][1], controller.backoff)
        self.assertEqual(commands[1][1], controller.backoff)
        self.assertAlmostEqual(commands[1][0][2], .034)
        self.assertGreater(commands[2][0][2], .034)

    def test_pregrasp_defers_only_when_staying_put_has_room(self):
        controller = object.__new__(SafetyController)
        controller.plan = SimpleNamespace(duration=.60, at_time=lambda t: ([t], None, None))
        motors = SimpleNamespace(position=np.zeros(1))

        def clearance(joints, box, motor_state, now, lead, tracks):
            gap = -.001 if joints[0] > .1 else .03
            return Clearance(gap, gap)

        controller._clearance = clearance
        self.assertFalse(controller._pregrasp_start_clear(0., motors, []))
        controller._clearance = lambda *args: Clearance(-.001, -.001)
        self.assertTrue(controller._pregrasp_start_clear(0., motors, []))

    def test_pregrasp_preview_follows_the_path_instead_of_freezing_a_waypoint(self):
        curve = SimpleNamespace(duration=1., at_time=lambda t: ([t, -t], None, None))
        at_now = preview_joint_pose(curve, .40, np.array([.38, -.38]), 0.)
        at_future = preview_joint_pose(curve, .40, np.array([.38, -.38]), .20)
        np.testing.assert_allclose(at_now, [.38, -.38])
        self.assertGreater(at_future[0], .59)
        self.assertLess(at_future[1], -.59)

    def test_repeated_hold_keeps_replanning_and_does_not_follow_joint_drift(self):
        controller = object.__new__(SafetyController)
        controller.hold_joints = None
        controller.carry_started = None
        controller.plan = None
        stale = Future()
        controller.pending = 1., stale
        controller._hold_measured(0., SimpleNamespace(position=np.zeros(12)))
        self.assertTrue(stale.cancelled())
        replacement = Future()
        controller.pending = 2., replacement
        controller._hold_measured(.10, SimpleNamespace(position=np.ones(12)))
        self.assertIs(controller.pending[1], replacement)
        np.testing.assert_array_equal(controller.target, np.zeros(12))

    def test_short_escape_cannot_trade_contact_for_improved_final_clearance(self):
        self.assertTrue(short_escape_improves_clearance([Clearance(.022, -.013), Clearance(.025, -.002)]))
        self.assertFalse(short_escape_improves_clearance([Clearance(.022, -.013), Clearance(-.001, -.016),
                                                         Clearance(.025, -.002)]))

    def test_retained_pose_uses_measured_hand_geometry(self):
        local = np.array([[-.15, 0., .10], [.15, 0., .10]])
        hands = np.array([[.20, .15, .13], [.20, .45, .13]])
        result = retained_pose(hands, local, np.pi / 2.)
        np.testing.assert_allclose(result, [.20, .30, .03, np.pi / 2.], atol=1e-10)

    def test_backup_samples_include_the_endpoint_and_preserve_prediction_time(self):
        times = sample_times(.79)
        self.assertEqual(times[0], 0.)
        self.assertEqual(times[-1], .79)
        self.assertLessEqual(np.diff(times).max(), .045)
        self.assertGreater(sum(times > .10), 5)

    def test_backup_rejects_collision_between_safe_endpoints(self):
        self.assertFalse(backup_is_clear([Clearance(.03, .012), Clearance(-.003, -.02), Clearance(.04, .018)]))

    def test_backup_escapes_initial_uncertainty_without_approaching_the_obstacle(self):
        self.assertTrue(backup_is_clear([Clearance(.012, -.005), Clearance(.018, .003), Clearance(.031, .010)]))
        self.assertFalse(backup_is_clear([Clearance(.012, -.005), Clearance(.004, -.008), Clearance(.031, .010)]))
        self.assertFalse(backup_is_clear([Clearance(.012, -.005), Clearance(.018, .003), Clearance(.031, .003)]))


if __name__ == "__main__":
    unittest.main()
