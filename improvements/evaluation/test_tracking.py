"""Exercise false observations, changing motion, and recovery after occlusion."""

from copy import copy
import unittest
from unittest.mock import patch

import numpy as np
from ruckig import RuckigError

from improvements.controller.live import TrackingController
from improvements.controller.multiview import MultiviewObserver, sphere_candidates
from improvements.controller.tracking import MotionTrack
from improvements.reference import Controller, Measurement


def ball(x, radius=.02):
    return Measurement(np.array([x, .1, .2]), np.full(3, 2 * radius), radius=radius)


class TrackingTest(unittest.TestCase):
    def test_roundoff_velocity_can_brake_at_an_already_stopped_pose(self):
        controller = object.__new__(TrackingController)
        controller.hold_start = None
        controller.plan = None
        controller.reference = np.array([.0002648979, .209647119, .18386295, .34888143])
        controller.velocity = np.array([-9.8e-17, 4.1e-16, 1e-19, 0.])
        controller.acceleration = np.zeros(4)
        controller.brake(1., "test")
        self.assertEqual(controller.plan.duration, 0.)

    def test_degenerate_trajectory_discards_the_candidate(self):
        controller = object.__new__(TrackingController)
        with patch.object(Controller, "score", side_effect=RuckigError("infeasible candidate")):
            self.assertEqual(controller.score(None, None, None, None, None, 0.),
                             (None, "trajectory generation failed", None))

    def test_invalid_depth_pixels_cannot_create_ball_points(self):
        rgb = np.tile([210, 200, 20], (2, 2, 1)).astype(np.uint8)
        depth = np.array([[np.nan, 0.], [np.inf, -1.]])
        calibration = (np.zeros(2), np.zeros(2), np.zeros(3), np.eye(3))
        self.assertEqual(len(MultiviewObserver((calibration,)).clouds(rgb, depth, calibration)["yellow"]), 0)

    def test_view_agreement_and_false_center(self):
        fitted = sphere_candidates([ball(.1), ball(.102), ball(.5)])
        self.assertEqual([support for _, support in fitted], [2, 1])
        track = MotionTrack(ball=True)
        self.assertAlmostEqual(track.update(0., fitted).center[0], .101)
        self.assertIsNone(track.update(.034, [(ball(.5), 1)]))
        self.assertEqual(track.samples[-1][0], 0.)
        self.assertEqual(track.rejected, 1)
        self.assertIsNotNone(track.update(.066, [(ball(.105), 1)]))

    def test_reversal_and_covariance_growth_during_occlusion(self):
        track = MotionTrack(ball=True)
        step = 1 / 30
        for i in range(31):
            t = i * step
            x = .13 - .22 * (t - .5)**2
            self.assertIsNotNone(track.update(t, [(ball(x), 2)]))
        at_one, _, speed, spread = track.predict(1.)
        self.assertLess(speed[0], -.15)
        self.assertAlmostEqual(at_one[0], .075, delta=.015)
        self.assertGreater(track.predict(1.25)[3], spread)
        self.assertIsNone(track.update(1.40, [(ball(-.30), 1)]))
        self.assertIsNone(track.update(1.43, [(ball(.06), 2)]))
        self.assertIsNotNone(track.update(1.46, [(ball(.057), 2)]))
        self.assertEqual(track.reacquired, 1)

    def test_planning_snapshot_preserves_previous_filter_state(self):
        track = MotionTrack(ball=True)
        track.update(0., [(ball(.1), 2)])
        snapshot = copy(track)
        snapshot.samples = copy(track.samples)
        track.update(.033, [(ball(.109), 2)])
        self.assertAlmostEqual(snapshot.predict(.033)[0][0], .100)


if __name__ == "__main__":
    unittest.main()
