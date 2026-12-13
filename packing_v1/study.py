"""Paired diagnostic interventions for the simulated alloy bench.

No controller receives a seed, the disturbance schedule or a MuJoCo object.
The plain run remains the default. Ablations must be requested explicitly.
"""
from dataclasses import dataclass, replace, asdict
from .crossing import RailCrossing
from .evidence import save_json, save_csv
from improvements.controller.rolling import RollingController
from improvements.controller.safety import SafetyController
from improvements.controller.tracking import MotionTrack
from improvements.reference import OBSTACLE_COLORS
import numpy as np

PROFILES = ("full", "ignore", "wait", "freeze", "no-recovery", "no-trim",
            "rolling-place", "joint-entry")


@dataclass(frozen=True)
class Study:
    profile: str = "full"
    push_n: float = 0.
    right_delay: float = 0.
    random_faults: bool = False
    telemetry: bool = False

    def policy(self, original):
        changes = {"ignore": {"detour": False}, "wait": {"detour": False},
                   "freeze": {"freeze_target": True}, "no-recovery": {"recover_vision": False},
                   "no-trim": {"trim": False}}
        return replace(original, **changes[self.profile]) if self.profile in changes else original

    def connect(self, live):
        if self.profile == "ignore":
            # Continue sensing for the log, but disconnect all three probe
            # measurements from the planner and from execution supervision.
            for key in OBSTACLE_COLORS:
                live.controller.tracks[key] = MotionTrack(ball=True)

    def pulse(self, setup):
        if self.random_faults:
            return setup["push_onset_s"], setup["push_duration_s"], setup["push_force_n"] * setup["push_direction_y"]
        return .92, .13, self.push_n

    def blackout(self, setup):
        if self.random_faults:
            return setup["occlusion_onset_s"], setup["occlusion_duration_s"]
        return .86, .45


class RollingPlace(RailCrossing):
    """Use exactly the same approach and crossing, with the older placement law."""
    def carry(self, now, motors, box, tray):
        if self.phase == "Carry and avoid":
            return super().carry(now, motors, box, tray)
        return RollingController.carry(self, now, motors, box, tray)

    def start_search(self, goal, velocity, motors, now):
        return RollingController.start_search(self, goal, velocity, motors, now)

    def _withdraw(self, now, motors, step):
        return SafetyController._withdraw(self, now, motors, step)


class Interventions:
    """Environment and measurement logging only. Never referenced by the policy."""
    def __init__(self, cell, config):
        self.config = config
        self.tote = cell.model.body("tote").id
        self.push_start, self.push_duration, self.force = config.pulse(cell.setup)
        self.mask_start, self.mask_duration = config.blackout(cell.setup)
        self.applied = []
        self.delayed_s = []
        self.blocked = []
        self.init_q = None
        self.start = None
        self.delay_now = False
        self.pack_log = []
        self.dt = float(cell.model.opt.timestep)

    def pack_sample(self, cell, det):
        if not self.config.telemetry:
            return
        row = {"time_s": det.t}
        for key, pose in [("tote", det.tote), ("part", det.supply)]:
            obj = cell.data.body(key)
            row[key+"_yaw_deg"] = np.degrees(np.arctan2(obj.xmat[3], obj.xmat[0]))
            for axis, val in zip("xyz", obj.xpos):
                row[key+"_"+axis] = val
            if pose is not None:
                row[key+"_seen_yaw_deg"] = np.degrees(pose.yaw)
                for axis, val in zip("xyz", pose.p):
                    row[key+"_seen_"+axis] = val
                row[key+"_xy_error_mm"] = 1000*np.linalg.norm(pose.p[:2]-obj.xpos[:2])
                row[key+"_yaw_error_deg"] = abs((np.degrees(pose.yaw)-row[key+"_yaw_deg"]+90)%180-90)
        for key, val in (("lid_slide", det.slide), ("lock_slide", det.bolt)):
            true = float(cell.data.joint(key).qpos[0])
            row[key+"_truth_mm"] = true*1000
            if val is not None:
                row[key+"_seen_mm"] = val*1000
        self.pack_log.append(row)

    def mask(self, since):
        return self.mask_start <= since < self.mask_start + self.mask_duration

    def driver(self, q, servo, frame, phase):
        # A missing command stream holds the actual right-arm command at
        # its measured starting posture. It does not teleport the joints.
        if self.config.right_delay and phase == "Move to pregrasp" and self.start is None:
            self.start = frame.time_s
            self.init_q = frame.position[6:].copy()
        self.delay_now = (self.start is not None and
                          frame.time_s - self.start < self.config.right_delay - 1e-8)
        if self.delay_now:
            self.delayed_s.append(frame.time_s)
            q = q.copy()
            q[6:] = self.init_q
            if servo is not None:
                servo = servo.copy()
                servo[6:] = self.init_q
        return q, servo

    def physics(self, data, since):
        if self.force:
            active = self.push_start - 1e-9 <= since < self.push_start + self.push_duration - 1e-9
            data.xfrc_applied[self.tote, 1] = self.force if active else 0.
            if active:
                self.applied.append(float(data.time))

    def finish(self, folder, ctl):
        if self.pack_log:
            save_csv(folder/"pack_observations.csv", self.pack_log)
        details = dict(config=asdict(self.config), push_requested_n=self.force,
                       push_offset_s=self.push_start, push_duration_s=self.push_duration,
                       push_ticks=len(self.applied), push_impulse_ns=self.force*len(self.applied)*self.dt,
                       first_push_s=self.applied[0] if self.applied else None,
                       mask_times_s=self.blocked, delay_commands=len(self.delayed_s),
                       first_delay_transfer_s=self.start, physics_dt=self.dt)
        if ctl is not None:
            details["resolved_policy"] = asdict(ctl.policy)
            details["entry"] = ctl.entry
            details["controller"] = type(ctl).__name__
            details["probe_samples_in_controller"] = {key:len(ctl.tracks[key].samples) for key in OBSTACLE_COLORS}
            details["plans"] = len(ctl.planning_ms)
            details["guard_checks"] = ctl.guard_checks
            if ctl.planning_ms:
                details["plan_median_ms"] = float(np.median(ctl.planning_ms))
                details["plan_p95_ms"] = float(np.quantile(ctl.planning_ms, .95))
            if self.config.telemetry:
                for key in ("decisions", "planner_events", "dock_events"):
                    entries = list(getattr(ctl, key, []))
                    if entries:
                        save_csv(folder/(key+".csv"), entries)
        save_json(folder/"interventions.json", details)

