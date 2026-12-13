"""Packing cell and continuously moving receiver. All lengths are in meters."""
from dataclasses import replace
from .bridge import BASE, TRAY_MATERIAL, look_at_camera, replay, experiments, experiment_for
import mujoco as mj
import numpy as np

# Nominal mechanism dimensions in the tote frame. Slide axes are orthogonal.
SLIDE = .088
TAB = np.array([-.030, .013, .150])
TAB_HALF = np.array([.010, .015, .019])
BOLT = np.array([.011, -.051, .151])
BOLT_HALF = np.array([.009, .008, .015])
THROW = .030
PART_HALF = np.array([.018, .014, .020])
POCKET_X = -.046
FEED = np.array([-.280, -.262, .035])
PARK = np.array([[-.291, -.187, .250], [.273, -.200, .241]])
PACK_CAMERA = "pack_rgbd"
CAMERAS = (*replay.CAMERAS, "markerless_opposite")
STARTS = ("bottom", "middle", "top")
STEEL = (.38, .43, .48, 1.)
GRAPHITE = (.205, .224, .252, 1.)
PALE = (.73, .76, .79, 1.)
ORANGE = (.81, .21, .022, 1.)
BLUE = (.025, .19, .46, 1.)
WHITE = (.96, .966, .946, 1.)


def clip_for(seed, trial):
    template = next(c.clip for c in experiments() if c.stage == 17)
    return replace(template, seed=seed, trial=trial, name=f"packing_{trial:02d}",
                   yellow_start=STARTS[(trial-1) % 3])


def sample(clip,*,front_station=False):
    params = replay.sample_trial(clip.seed, clip.trial)
    params["pick_y_m"] -= .038
    if front_station:
        # Allow a tool to reach the front lock without entering the probe lane.
        params["pick_y_m"] = -.203+(params["pick_y_m"]+.148)*.8
        params["pick_yaw_deg"] *= .70
    rng = np.random.default_rng(np.random.SeedSequence([clip.seed, clip.trial, 7821]))
    params["part_x_m"] = FEED[0] + rng.uniform(-.019, .019)
    params["part_y_m"] = FEED[1] + rng.uniform(-.015, .015)
    params["part_yaw_rad"] = rng.uniform(-.19, .19)
    return params


def box(body, name, pos, half, color, mass=0., *, collision=True, **kwargs):
    return body.add_geom(name=name, type=mj.mjtGeom.mjGEOM_BOX, pos=pos, size=half,
                         rgba=color, mass=mass, contype=int(collision), conaffinity=int(collision), **kwargs)


def add_mechanism(spec):
    tote = spec.body("tote")
    spec.delete(spec.geom("restrained_payload"))
    for g in tote.geoms:
        if not g.name or g.name.startswith(("left_handle", "right_handle")):
            g.rgba = BLUE if abs(g.pos[0]) <= .105 else (.92, .45, .10, 1.)
    for side in ("left", "right"):
        spec.geom(side+"_handle_bar").rgba = (.98, .22, .025, 1.)
    # A shallow, left-offset liner and physical dividers catch the part.
    box(tote, "pocket_floor", [POCKET_X, 0., .026], [.044, .050, .022], GRAPHITE, .005)
    for sign in (-1, 1):
        box(tote, f"liner_x{sign}", [POCKET_X+sign*.039, 0, .074], [.002, .050, .026], STEEL, .001)
        box(tote, f"liner_y{sign}", [POCKET_X, sign*.045, .074], [.037, .002, .026], STEEL, .001)
        box(tote, f"channel_{sign}", [0., sign*.059, .123], [.095, .003, .006], PALE, .001)
    # Passive lid and latch. No actuators, equality constraints or attachment logic.
    lid = tote.add_body(name="lid")
    lid.add_joint(name="lid_slide", type=mj.mjtJoint.mjJNT_SLIDE, axis=[1,0,0], limited=True,
                  range=[0., SLIDE], damping=1.5, frictionloss=.23, armature=.020, solref_limit=[.005, 1.])
    box(lid, "cover", [-.044, 0., .127], [.044, .055, .003], (.16, .18, .20, 1.), .012)
    box(lid, "lid_tab", TAB, TAB_HALF, ORANGE, .006, friction=[.58, .002, .0001], solref=[.006, 1.])
    box(lid, "lid_tab_foot", [TAB[0], TAB[1], .131], [.014, .018, .0015], GRAPHITE, .001)
    box(lid, "keeper", [-.006, -.023, .139], [.006, .008, .009], PALE, .002)
    for i in range(3):
        box(lid, f"lid_flute_{i}", [-.079+.008*i, 0, .1304], [.002, .041, .0004],
            PALE, collision=False)
    # This tongue moves into the keeper's physical path, preventing re-opening.
    bolt = tote.add_body(name="bolt")
    bolt.add_joint(name="lock_slide", type=mj.mjtJoint.mjJNT_SLIDE, axis=[0,1,0], limited=True,
                   range=[0., THROW], damping=1.25, frictionloss=.25, armature=.018,
                   solref_limit=[.005, 1.])
    box(bolt, "lock_push", BOLT, BOLT_HALF, (.075, .38, .19, 1.), .006, solref=[.006, 1.])
    box(bolt, "lock_tongue", [.011, -.065, .138], [.005, .022, .003], STEEL, .002)
    box(tote, "lock_sleeve", [.011, -.059, .131], [.009, .006, .004], GRAPHITE, .001)
    # Low contrast material for the feed pedestal. Its top supports a free rigid part.
    box(spec.worldbody, "feed_base", [*FEED[:2], .007], [.064, .055, .0079], GRAPHITE)
    box(spec.worldbody, "feed_pad", [*FEED[:2], .025], [.058, .049, .010], STEEL)
    for sign in (-1, 1):
        box(spec.worldbody, f"stripe_{sign}", [FEED[0]+.051*sign, FEED[1], .0352],
            [.001, .044, .0002], PALE, collision=False)
    part = spec.worldbody.add_body(name="part", pos=[*FEED[:2], FEED[2]+PART_HALF[2]])
    part.add_freejoint(name="part_free")
    box(part, "workpiece", [0.,0.,0.], PART_HALF, WHITE, .074, condim=6,
        solref=[.005,1.], friction=[1.65, .009, .001])
    for i, w in enumerate([.0015,.0007,.0009,.0013]):
        box(part, f"mark_{i}", [-.009+.005*i, 0., PART_HALF[2]+.00005], [w,.008,.00005],
            GRAPHITE, collision=False)


def make_model(specs, *, rail=False, workcell=False, rugged=False, flat=False,original_balls=False,grip_drop=0.,
               bench=False,alloy=False,uprights=False):
    # Compose the original scene through MjSpec, keeping its assets, joint limits,
    # tray actuators and camera calibration. The packing mechanisms are additional.
    if flat and rugged:
        raise ValueError("Select one case mechanism")
    if bench and not (flat and original_balls):
        raise ValueError("The test bench requires A and the original motion generator.")
    workcell = workcell or flat or rugged
    spec = mj.MjSpec.from_file(str(BASE))
    if alloy:
        if not bench:
            raise ValueError("The full table requires a bench scene")
        from .alloy_rack import frame
        frame(spec,uprights=uprights)
    else:
        for g in list(spec.worldbody.geoms):
            if g.group == 1:
                spec.delete(g)
    add_mechanism(spec)
    if workcell:
        if alloy:
            from .alloy_rack import mount
        else:
            from .receiver import mount
        if flat:
            from .flat import build
            build(spec,box,grip_drop)
        elif rugged:
            from .case import add_case
            add_case(spec,box)
        else:
            from .molded import build
            build(spec,box)
        mount(spec,box)
        rail = True
    if rail and not original_balls:
        from .rail import plate, rod
        plate(spec,box,molded=workcell)
    if bench:
        from .bench import deck, install
        deck(spec,box)
    if not alloy:
        spec.geom("shelf").material = ""
        spec.geom("shelf").rgba = (.042,.355,.114,1.) if rail else TRAY_MATERIAL
        for n in ("front_guide", "back_guide"):
            spec.geom(n).material = ""
            spec.geom(n).rgba = [.026,.50,.49,1.] if rail else [.025,.80,.78,1.]
    rack = spec.body("rack")
    rack.quat = [1.,0.,0.,0.]
    for n, axis, kind, kp, kv in (() if workcell else (
        ("receiver_x", [1,0,0], mj.mjtJoint.mjJNT_SLIDE, 3500.,155.),
        ("receiver_y", [0,1,0], mj.mjtJoint.mjJNT_SLIDE, 3500.,155.),
        ("receiver_yaw", [0,0,1], mj.mjtJoint.mjJNT_HINGE, 65.,3.))):
        rack.add_joint(name=n, axis=axis, type=kind, damping=.08 if n.endswith("yaw") else 1.)
        spec.add_actuator(name=n, target=n, trntype=mj.mjtTrn.mjTRN_JOINT).set_to_position(kp, kv=kv)
    spec.worldbody.add_camera(name="markerless_camera", pos=[0, .025, .97], quat=[1,0,0,0], fovy=54)
    spec.worldbody.add_camera(name=PACK_CAMERA, pos=[-.062, -.173, .86], quat=[1,0,0,0], fovy=33)
    if alloy:
        # Sightlines through the frame instead of through a vertical extrusion.
        look_at_camera(spec, "markerless_oblique", [.33,-.625,.515], [0.,-.015,.155], 54)
        look_at_camera(spec, "markerless_opposite", [-.325,.62,.485], [0.,.018,.147], 52)
    else:
        look_at_camera(spec, "markerless_oblique", [.59,-.45,.53], [0.,-.015,.14], 54)
        look_at_camera(spec, "markerless_opposite", [-.67,.12,.57], [0.,.02,.12], 52)
    look_at_camera(spec, "wide", [.18,-1.10,.72], [0.,-.01,.154], 38)
    look_at_camera(spec, "pack_detail", [.04,-.564,.56], [-.02,-.155,.112], 32)
    look_at_camera(spec, "feed_detail", [-.13,-.66,.43], [-.177,-.195,.108], 36)
    look_at_camera(spec, "tray_detail", [.52,.67,.43], [0.,.16,.13], 38)
    for item in specs:
        body = spec.worldbody.add_body(name=item.name, mocap=True, pos=[.36,-.06,item.z])
        n = "suspended_ball" if item.name == "cart" else "suspended_ball_"+item.name
        r=install(spec,body,item) if bench else item.radius
        body.add_geom(name=n, type=mj.mjtGeom.mjGEOM_SPHERE, size=[r,0,0],
                      rgba=item.rgba, contype=1, conaffinity=1)
        if rail and not original_balls:
            rod(body,item)
    m = spec.compile()
    m.vis.global_.offwidth = 1600
    m.vis.global_.offheight = 1000
    m.vis.quality.shadowsize = 2048
    return m


class Cell:
    def __init__(self, clip, ik, *, rail=False, workcell=False, rugged=False, flat=False,original_balls=None,grip_drop=0.,
                 bench=False,alloy=False):
        self.clip = clip
        self.rugged = rugged
        self.flat = flat
        self.bench = bench
        self.alloy = alloy
        self.original_balls = flat if original_balls is None else original_balls
        self.grip_drop = grip_drop
        workcell = workcell or rugged or flat
        self.workcell = workcell
        self.rail = rail or workcell
        self.experiment = experiment_for(clip)
        self.setup = sample(clip,front_station=rugged or flat)
        specs = replay.scenario_obstacles(self.experiment.scene)
        self.names = tuple(s.name for s in specs)
        m = self.model = make_model(specs,rail=self.rail,workcell=workcell,rugged=rugged,flat=flat,
                                    original_balls=self.original_balls,grip_drop=grip_drop,bench=bench,alloy=alloy)
        robot = self.robot = replay.TrafficRobot(m, self.setup, self.names)
        d = self.data = robot.data
        robot.advance_environment = lambda: None
        self.cargo = ("lid","clasp_left","clasp_right","part") if rugged else ("lid","bolt","part")
        robot.monitored.update(m.body(n).id for n in self.cargo)
        tool_z = max(d.site_xpos[a.site, 2] for a in robot.arms)
        self.specs = replay.expanded_obstacles(specs, tool_z)
        if self.rail and not self.original_balls:
            from .rail import rail_strokes
            self.specs = rail_strokes(self.specs)
        if workcell:
            from .receiver import LinearCellMotion
            self.env = LinearCellMotion(m,clip,self.specs,
                                        original_scene=self.experiment.scene if self.original_balls else None)
        else:
            self.env = replay.ValidationEnvironment(m, clip, self.experiment.scene, self.specs)
        self.env.step(d, initialize=True)
        # These are initial conditions only. After t=0 all object motion is physical.
        yaw = self.setup["part_yaw_rad"]
        d.joint("part_free").qpos[:] = [self.setup["part_x_m"], self.setup["part_y_m"],
                                        FEED[2]+PART_HALF[2]+.0003, np.cos(yaw/2),0,0,np.sin(yaw/2)]
        for i, arm in enumerate(robot.arms):
            home = ik.solve(i, PARK[i], 0.)
            if rugged and i==1:
                from .case import side_pose, SIDE_PARK
                home = side_pose(ik,SIDE_PARK)
            d.qpos[arm.qpos] = robot.target[arm.actuators] = d.ctrl[arm.actuators] = home
            d.qpos[arm.fingers] = .012
            d.ctrl[arm.grip_actuator] = .012
        self.idx = np.concatenate([a.actuators for a in robot.arms])
        self.gripper_idx = np.array([a.grip_actuator for a in robot.arms])
        self.qpos = np.concatenate([a.qpos for a in robot.arms])
        self.dof = np.concatenate([a.dof for a in robot.arms])
        self.kp = m.actuator_gainprm[self.idx,0]
        self.geometry = replay.TrafficGeometry(robot, self.specs)
        mj.mj_forward(m, d)

    def packing_step(self, ctrl, grip):
        d = self.data
        self.env.step(d)
        d.ctrl[self.idx] = ctrl + d.qfrc_bias[self.dof]/self.kp
        d.ctrl[self.gripper_idx] = grip
        mj.mj_step(self.model, d)

    def transfer_step(self):
        self.env.step(self.data)
        self.robot.step()

