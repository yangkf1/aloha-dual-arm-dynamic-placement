"""Compact grasp followed by the original rolling transfer for free spheres.

Only the historical gate experiment estimates a fixed lane and waits for a
descending probe. It is explicitly selected with --rail-probes --planner gate.
"""
import numpy as np
from ruckig import RuckigError
from .transfer import PackedDocking, InvertedGrip, TiltGrip
from .approach import SideApproach, enter_side_grasp, close_on_handles
from improvements.controller.safety import ACCEL, JERK
from improvements.controller.docking import DockingController
from improvements.reference import angle_delta, trajectory

VELOCITY = [.075,.064,.078,.40]


class RailCrossing(PackedDocking):
    def __init__(self,initial,policy,*,entry="compact",planner="docking",rail=False,inverted=False,tilt=0.,bench=False):
        super().__init__(initial,policy,rail=rail)
        self.entry,self.planner = entry,planner
        self.inverted = inverted
        self.bench = bench
        self.measured_radii = {}
        if bench:
            from .bench_queries import BenchKinematics
            self.kin = BenchKinematics(tilt,self.measured_radii)
            self.planning_kin = BenchKinematics(tilt,self.measured_radii)
            self.planning_kin.ik_max_iterations = 52
            self.guard_kin = BenchKinematics(tilt,self.measured_radii)
        elif tilt:
            self.kin = TiltGrip(tilt)
            self.planning_kin = TiltGrip(tilt)
            self.guard_kin = TiltGrip(tilt)
        if inverted:
            self.kin = InvertedGrip()
            self.planning_kin = InvertedGrip()
            self.planning_kin.ik_max_iterations = 52
            self.guard_kin = InvertedGrip()
        self.axis_x = np.mean([self.kin.model.body(s+"/base_link").pos[0] for s in ("left","right")])
        self.committed = False
        self.path_goal = None
        self.next_review = initial.time_s

    def _payload_gap(self,spheres,pose):
        gap = super()._payload_gap(spheres,pose)
        if self.bench:
            from .bench_queries import support_gap
            gap = min(gap,support_gap(self,spheres,pose))
        return gap

    def collision_margin(self,pose,target,motors,time,horizon,*,fresh_only=False):
        if not self.rail:
            # The free spheres need neither the virtual probe shafts nor
            # the additional wrist filter of the rail experiment.
            gap = DockingController.collision_margin(self,pose,target,motors,time,horizon,
                                                     fresh_only=fresh_only)
            if self.bench:
                from .bench_queries import support_gap
                gap = min(gap,support_gap(self,self.spheres(time,horizon,fresh_only),pose))
            return gap
        return super().collision_margin(pose,target,motors,time,horizon,fresh_only=fresh_only)

    def approach(self,time,motors,box,tray):
        before = self.phase
        elapsed = time-self.phase_start
        if self.entry=="compact":
            if before=="Observe" and box is not None and tray is not None and elapsed>.35:
                return enter_side_grasp(self,time,motors,box,tray)
            if before=="Move to pregrasp" and isinstance(self.plan,SideApproach):
                self.target = self.plan.at_time(elapsed)[0]
                if elapsed>=self.plan.duration+.12:
                    if np.max(abs(self.target-motors.position))<.018 and box is not None:
                        self.transition("Align to visual handles",time)
                        self.route_name="side insertion"
                    elif elapsed>self.plan.duration+.75:
                        self.stop("side approach did not settle",time)
                return
            if before=="Align to visual handles" and isinstance(self.plan,SideApproach):
                return close_on_handles(self,time,motors,box)
        super().approach(time,motors,box,tray)
        if before=="Observe" and self.phase=="Move to pregrasp":
            # The IK goal used to construct the trajectory is its *end*.
            # On the transition tick send its start, just like subsequent ticks.
            self.target = np.asarray(self.plan.at_time(0.)[0])

    @staticmethod
    def descending_window(height,vertical_speed,clear_level):
        # Start before the low point. A ram already near the bottom may be
        # about to rise through the right wrist before the tote is past it.
        return vertical_speed < -.024 and clear_level-.060 < height < clear_level+.045

    def _lane(self,now):
        markers = [self.measured(n,now,.22) for n in ("purple","red","yellow")]
        if any(p is None for p in markers):
            return None
        line = float(np.median([p.center[1] for p in markers]))
        half = self.dimensions[1]/2 + max(p.radius for p in markers)
        height = max(p.center[2]+p.radius for p in markers[:2])+.034
        return line,half,height

    def _path_review(self,now,motors,box,receiver,lane):
        line,half,height = lane
        pose,velocity,accel = self.motion_state(now)
        if self.hold_start is not None and np.linalg.norm(motors.velocity,np.inf)<.12:
            pose = self._grasp_pose(motors,box.yaw) - np.r_[self.trim,0.]
            velocity,accel = np.zeros(4),np.zeros(4)
        standoff = line-half-.049
        ready = (abs(box.center[1]-standoff)<.014 and box.center[2]>height-.012 and
                 abs(box.center[0]-self.axis_x)<.014 and abs(velocity[2])<.016 and
                 abs(angle_delta(receiver[3],box.yaw))<np.deg2rad(4.))
        if ready and not self.committed:
            point,_,speed,_ = self.tracks["yellow"].predict(now)
            self.committed = self.descending_window(point[2],speed[2],height)
        if self.committed:
            y = min(receiver[1]-.024,line+half+.071)
            route = "cross rail"
        else:
            y = standoff
            route = "wait for descent" if ready else "raise to clearance"
        goal = np.array([self.axis_x,y,height,pose[3]+angle_delta(receiver[3],pose[3])])
        changed = (self.path_goal is None or self.plan is None or self.hold_start is not None or
                   self.route_name not in ("raise to clearance","wait for descent","cross rail") or
                   np.any(np.abs(goal-self.path_goal)>[.004,.007,.004,.034]))
        if changed:
            try:
                plan = trajectory(pose,velocity,accel,goal,np.zeros(4),VELOCITY,ACCEL,JERK)
            except (RuntimeError,RuckigError):
                return False
            elapsed = 0.
        else:
            plan = self.plan
            elapsed = now-self.plan_start
        correction = np.clip(box.center-pose[:3],-.019,.019)
        if not self._segment_clear(plan,now,motors,self._obstacle_tracks(),correction,
                                   (.048,.124,.20,.28),elapsed):
            return False
        self.end_hold(now)
        if changed:
            self.path_goal = goal
            self.plan,self.plan_start = plan,now
        self.route_name = route
        return True

    def carry(self,now,motors,box,tray):
        if self.planner=="docking" or self.phase!="Carry and avoid":
            return super().carry(now,motors,box,tray)
        if now-self.carry_started>22.:
            return self.stop("no verified crossing within the execution budget",now)
        lane = self._lane(now)
        if lane is None or box is None or tray is None:
            self.brake(now,"stale visual observation")
            if self.visibility_loss_started is None:
                self.visibility_loss_started = now
            if not self.policy.recover_vision or now-self.visibility_loss_started>1.25:
                return self.stop("visual observation unavailable",now)
            self.path_goal = None
        else:
            self.visibility_loss_started = None
            if self.policy.grip=="adaptive" and not self.grip_confirmed(motors):
                self.hold_grip = self.grip = max(.001,self.grip-.00025)
            if self.committed and box.center[1]>lane[0]+lane[1]+.052:
                self.end_hold(now)
                self.transition("Align and lower",now)
                return super().carry(now,motors,box,tray)
            if now>=self.next_review:
                self.next_review = now+.072
                receiver,_ = self.support_goal(now,.15)
                if not self._path_review(now,motors,box,receiver,lane):
                    self.brake(now,"crossing path failed clearance or reachability")
                    self.path_goal = None
                    self._review_carry_hold(now,motors,box)
        if self.plan is not None:
            if not self.ik_command(self.motion_state(now)[0]+np.r_[self.trim,0.],motors):
                self.brake(now,"crossing target unreachable")
                self.path_goal = None

