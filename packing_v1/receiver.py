"""One-axis shuttle with visible guides parallel to the table's long edge."""
import numpy as np
import mujoco as mj
from .bridge import replay
from visual_validation_scene import VariableClock
from renewed import YELLOW_VERTICAL_PHASES, ball_position

METAL = (.45,.50,.54,1.)
DARK = (.09,.124,.155,1.)
BELT = (.028,.035,.043,1.)


def mount(spec, box):
    rack = spec.body("rack")
    # Preserve the measured seating surface at z=30 mm. Lift its underside
    # to clear the guides. The sole translational joint constrains yaw and Y.
    shelf = spec.geom("shelf")
    shelf.pos = [0.,0.,.022]
    shelf.size = [.178,.105,.008]
    rack.add_joint(name="receiver_x",axis=[1.,0.,0.],type=mj.mjtJoint.mjJNT_SLIDE,
                   damping=1.,limited=True,range=[-.074,.074])
    spec.add_actuator(name="receiver_x",target="receiver_x",
                      trntype=mj.mjtTrn.mjTRN_JOINT).set_to_position(3500.,kv=155.)
    for sign in (-1,1):
        y = rack.pos[1]+sign*.077
        box(spec.worldbody,"guide_base_"+str(sign),[0.,y,.0018],[.301,.013,.0026],DARK)
        box(spec.worldbody,"guide_bar_"+str(sign),[0.,y,.0064],[.296,.006,.002],METAL)
        box(spec.worldbody,"drive_end_"+str(sign),[sign*.30,rack.pos[1],.008],
            [.012,.093,.0085],DARK)
        box(rack,"deck_trim_"+str(sign),[0.,sign*.105,.018],[.177,.001,.003],DARK,collision=False)
        for i in (-1,1):
            box(rack,f"slider_{sign}_{i}",[i*.122,sign*.077,.0115],[.031,.014,.0025],
                DARK,.026)
            for j in (-1,1):
                spec.worldbody.add_geom(name=f"bolt_{sign}_{i}_{j}",type=mj.mjtGeom.mjGEOM_CYLINDER,
                    pos=[i*.30,y+j*.008,.0168],size=[.003,.0006,0.],rgba=METAL,contype=0,conaffinity=0)
        box(rack,"edge_"+str(sign),[.176*sign,0.,.024],[.002,.105,.0045],DARK,collision=False)
    box(spec.worldbody,"shuttle_belt",[0.,rack.pos[1],.005],[.293,.009,.0038],BELT)
    box(spec.worldbody,"drive_motor",[.33,rack.pos[1],.018],[.021,.032,.0185],DARK)
    for i in range(-3,4):
        box(spec.worldbody,"motor_fin_"+str(i),[.33,rack.pos[1]+i*.008,.037],
            [.018,.0018,.0015],METAL,collision=False)


class LinearCellMotion:
    """The receiver rests until a lift command, then moves only along X.

    Obstacle clocks are time-varying and independent of the tray. This class
    drives the environment only. Nothing here is sent to the controller.
    """
    def __init__(self,m,clip,specs,*,original_scene=None):
        self.id = m.actuator("receiver_x").id
        self.address = m.joint("receiver_x").qposadr.item()
        self.obstacles = [(s,m.body(s.name).mocapid.item()) for s in specs]
        random = np.random.default_rng(np.random.SeedSequence([clip.seed,clip.trial,1187]))
        self.xy = [VariableClock(random,(.68,1.25),(.55,1.4)) for _ in specs]
        self.vertical = VariableClock(random,(.65,1.20),(.8,1.7))
        self.reverse = [random.choice((-1.,1.)) for _ in specs]
        self.yellow_phase = YELLOW_VERTICAL_PHASES[clip.yellow_start]
        self.wave_phases = np.random.default_rng(np.random.SeedSequence(
            [clip.seed,clip.trial,819])).uniform(0,2*np.pi,len(specs))
        self.drive = VariableClock(random,(.80,1.18),(1.3,3.1))
        self.period = random.uniform(12.,14.5)
        self.amplitude = random.uniform(.046,.059)*random.choice([-1.,1.])
        self.started = None
        self.original = None
        self.bushing = None
        if original_scene is not None:
            # Run the retained stage-17 generator unmodified. Its own tray
            # clock advances in an isolated data buffer to preserve the random
            # stream. Only the three obstacle positions reach our world.
            template = replay.model_for(0.,.074,replay.scenario_obstacles(original_scene),clear_view=True)
            self.original = replay.ValidationEnvironment(template,clip,original_scene,specs)
            self.buffer = mj.MjData(template)
            self.indices = [(template.body(s.name).mocapid.item(),index) for s,index in self.obstacles]
            if mj.mj_name2id(m,mj.mjtObj.mjOBJ_BODY,"ram_bushing")>=0:
                self.bushing = m.body("ram_bushing").mocapid.item(),m.body("cart_c").mocapid.item()

    def start(self,now):
        if self.started is None:
            self.started = float(now)

    def step(self,d,*,initialize=False):
        now = float(d.time)
        elapsed = 0. if self.started is None else now-self.started
        command = self.amplitude*np.cos(2.*np.pi*self.drive.at(elapsed)/self.period)
        d.ctrl[self.id] = command
        if initialize:
            d.qpos[self.address] = command
        if self.original is not None:
            self.buffer.time = now
            self.original.step(self.buffer,initialize=initialize)
            for src,dst in self.indices:
                d.mocap_pos[dst] = self.buffer.mocap_pos[src]
            if self.bushing is not None:
                bush,ram = self.bushing
                d.mocap_pos[bush,:2]=d.mocap_pos[ram,:2]
            return
        for i,(spec,index) in enumerate(self.obstacles):
            x,y,z = ball_position(spec,self.reverse[i]*self.xy[i].at(now),self.wave_phases[i])
            if spec.amplitude_z:
                z = spec.z + spec.amplitude_z*np.sin(
                    2*np.pi*spec.frequency_z*self.vertical.at(now)+self.yellow_phase)
            d.mocap_pos[index] = (x,y,z)

