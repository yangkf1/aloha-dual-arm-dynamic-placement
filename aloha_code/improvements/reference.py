"""Expose the retained controller and camera-processing code to the new workspace."""

from pathlib import Path
import sys

BASELINE = Path(__file__).resolve().parents[1] / "baseline"
sys.path[:0] = [str(BASELINE / path) for path in ("simulation_videos", "transfer_project/Carry-Lab", ".")]

from visual_control import Controller, Kinematics, Policy, sphere_box_distance, trajectory
from visual_perception import OBSTACLE_COLORS, Measurement, Observer, angle_delta
from check_workspace import yaw_matrix
