"""Regression checks for the runtime sensor boundary and paired experiments."""

from dataclasses import asdict
import unittest

import numpy as np

from improvements.controller.live import LiveController
from improvements.controller.sensor_input import MotorFrame, RGBDFrame
from improvements.experiments.cases import experiments


class SensorProtocolTest(unittest.TestCase):
    def test_runtime_rejects_truth_and_malformed_streams(self):
        live = object.__new__(LiveController)
        with self.assertRaises(TypeError):
            live.observe({"seed": 15058, "tray_pose": [0., 0., 0.]})
        with self.assertRaises(TypeError):
            live.command({"contact_steps": 0})
        with self.assertRaises(ValueError):
            RGBDFrame(0., ((np.zeros((2, 2, 3), dtype=np.uint8), np.zeros((2, 3))),))
        with self.assertRaises(ValueError):
            MotorFrame(0., np.zeros(12), np.zeros(12), np.zeros(4), np.array([0., np.nan]))

    def test_paired_cases_change_only_the_intended_setting(self):
        cases = {(item.stage, item.clip.scene, item.clip.mode): item for item in experiments()}
        for name in ("dropout", "combined"):
            full = cases[5, name, "full"]
            disabled = cases[5, name, "no_vision_recovery"]
            self.assertEqual(full.scene, disabled.scene)
            self.assertEqual(full.scene.dropout, "tote_transient")
            self.assertEqual(asdict(full.policy), {**asdict(disabled.policy), "recover_vision": True})
            self.assertFalse(disabled.policy.recover_vision)
        for name in ("cross", "park"):
            ignore, wait, detour = (cases[9, name, mode] for mode in ("ignore", "wait", "detour"))
            self.assertEqual(ignore.scene, wait.scene)
            self.assertEqual(wait.scene, detour.scene)
            self.assertEqual(ignore.policy, wait.policy)
            self.assertEqual(asdict(detour.policy), {**asdict(wait.policy), "detour": True})
            self.assertEqual([(x.use_obstacles, x.policy.detour) for x in (ignore, wait, detour)],
                             [(False, False), (True, False), (True, True)])


if __name__ == "__main__":
    unittest.main()
