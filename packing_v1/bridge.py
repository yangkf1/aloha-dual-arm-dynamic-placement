"""Connect to the local ALOHA repository without editing it."""
import os
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
CODE = PROJECT / "aloha_code"
if not (CODE / "improvements" / "reference.py").is_file():
    raise FileNotFoundError("Keep packing_v1 next to the aloha_code checkout.")
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))
if sys.platform == "win32":
    os.environ.setdefault("MUJOCO_GL", "glfw")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from improvements.experiments.cases import experiment_for, experiments
from improvements.simulation.reference import replay
from improvements.reference import Kinematics
from improvements.controller.live import LiveController
from improvements.controller.sensor_input import MotorFrame, RGBDFrame
from continuous_manipulation.scene import BASE, TOTE_MATERIAL, TRAY_MATERIAL, look_at_camera

