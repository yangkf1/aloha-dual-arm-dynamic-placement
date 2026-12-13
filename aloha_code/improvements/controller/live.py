"""Drive baseline control logic through a sensor-only runtime interface."""

from improvements.controller.docking import DockingController
from improvements.controller.multiview import MultiviewObserver
from improvements.controller.rolling import RollingController
from improvements.controller.safety import SafetyController
from improvements.controller.sensor_input import MotorFrame, RGBDFrame
from improvements.controller.tracking import MotionTrack
from improvements.controller.trajectory_control import TrackingController
from improvements.reference import OBSTACLE_COLORS, Controller, Observer


class LiveController:
    def __init__(self, initial, calibrations, policy, *, use_obstacles=True, tracking="kalman", safety="baseline",
                 planner="baseline"):
        if type(initial) is not MotorFrame:
            raise TypeError("Controller initialization requires a MotorFrame")
        if tracking not in ("kalman", "linear"):
            raise ValueError("Unknown tracking profile")
        if safety not in ("supervised", "baseline"):
            raise ValueError("Unknown safety profile")
        if planner not in ("baseline", "rolling", "docking"):
            raise ValueError("Unknown planner profile")
        if planner != "baseline" and safety != "supervised":
            raise ValueError("Rolling planning and moving placement use supervised safety")
        controller = TrackingController if tracking == "kalman" else Controller
        if planner == "docking":
            controller = DockingController
        elif use_obstacles and safety == "supervised":
            controller = RollingController if planner == "rolling" else SafetyController
        self.controller = controller(initial, policy)
        self.use_obstacles = use_obstacles
        self.tracking = tracking
        self.observation_time_s = -1.
        self.motor_time_s = initial.time_s
        if tracking == "kalman":
            self.observer = MultiviewObserver(calibrations)
            self.tracks = {name: MotionTrack(ball=name != "tray") for name in ("tray", *OBSTACLE_COLORS)}
            self.controller.tracks["tray"] = self.tracks["tray"]
            if use_obstacles:
                self.controller.tracks.update(self.tracks)
        else:
            self.observer = Observer(calibrations)
            self.tracks = {name: self.controller.tracks[name] for name in ("tray", *OBSTACLE_COLORS)}

    def observe(self, frame):
        if type(frame) is not RGBDFrame:
            raise TypeError("Controller observation requires an RGBDFrame")
        if frame.time_s <= self.observation_time_s:
            raise ValueError("Camera timestamps must increase")
        self.observation_time_s = frame.time_s
        if self.tracking == "kalman":
            candidates = self.observer.candidates(frame.views)
            observed = {}
            if "box" in candidates:
                observed["box"] = candidates["box"][0][0]
            self.controller.observe(frame.time_s, observed)
            for name, track in self.tracks.items():
                item = track.update(frame.time_s, candidates.get(name, ()))
                if item is not None:
                    observed[name] = item
            return observed

        observed = self.observer.measure(frame.views[:2])
        if len(frame.views) > 2 and not all(name in observed for name in self.controller.tracks):
            observed.update(self.observer.measure(frame.views))
        observations_for_planning = observed if self.use_obstacles else {
            name: item for name, item in observed.items() if name in ("box", "tray")
        }
        self.controller.observe(frame.time_s, observations_for_planning)
        return observed

    def forecasts(self, time_s, horizon_s):
        return {name: track.predict(time_s, horizon_s) for name, track in self.tracks.items()
                if track.samples and time_s - track.samples[-1][0] <= (.19 if name == "tray" else .26)}

    def command(self, frame):
        if type(frame) is not MotorFrame:
            raise TypeError("Controller commands require a MotorFrame")
        if frame.time_s < self.motor_time_s or frame.time_s < self.observation_time_s:
            raise ValueError("Motor timestamps must advance with the sensor stream")
        self.motor_time_s = frame.time_s
        return self.controller.command(frame.time_s, frame)

    def close(self):
        self.controller.close()
