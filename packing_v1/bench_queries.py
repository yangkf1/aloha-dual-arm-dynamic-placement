"""Robot-only collision model for the test-bench attachment.

Build support envelopes at the ball centres *measured by RGB-D*. Their offsets
are fixture dimensions. There are no simulated centres, reference radii,
time-dependent motion functions, or access to the environment here.
"""
import numpy as np
import mujoco as mj
from .bench import OFFSET, BEND
from .bridge import CODE
from .transfer import TiltGrip, HandoffKinematics
from .kinematics import TopIK
from improvements.reference import OBSTACLE_COLORS, yaw_matrix
from check_workspace import ARMS, Arm


def enveloping_capsules():
    """Conservative rigid posts and bridge, relative to each observed tip."""
    joint = np.r_[OFFSET,0.]*.001
    corner = np.r_[BEND,0.]*.001
    return {
        "red": (([0.,0.,-.017],[0.,0.,-.40],.011),),
        "purple": ((joint,joint-[0.,0.,.40],.011),
                   (joint,corner,.010),(corner,[0.,0.,0.],.010)),
        "yellow": (([0.,0.,-.012],[0.,0.,-.405],.008),)
    }


ENVELOPES = enveloping_capsules()
ENDS = {k: (np.array([a for a,b,r in seq]),np.array([b for a,b,r in seq]),
            np.array([r for a,b,r in seq])) for k,seq in ENVELOPES.items()}


class BenchKinematics(TiltGrip):
    """The independent ALOHA robot model with queries for the probe mountings."""
    def __init__(self,angle,radii):
        self.pregrasp = False
        self.angle = angle
        self.radii = radii
        self.ik_max_iterations = 150
        spec=mj.MjSpec.from_file(str(CODE/"baseline"/"transfer_project"/"ALOHA"/"aloha.xml"))
        for name in OBSTACLE_COLORS:
            body=spec.worldbody.add_body(name="query_"+name,mocap=True)
            body.add_geom(name=name,type=mj.mjtGeom.mjGEOM_SPHERE,size=[.025,0.,0.],contype=0,conaffinity=0)
            for i,(a,b,r) in enumerate(ENVELOPES[name]):
                body.add_geom(name=f"{name}_{i}",type=mj.mjtGeom.mjGEOM_CAPSULE,
                              fromto=np.r_[a,b],size=[r,0.,0.],contype=0,conaffinity=0)
        m=self.model=spec.compile()
        d=self.data=mj.MjData(m)
        mj.mj_resetDataKeyframe(m,d,0)
        mj.mj_forward(m,d)
        self.arms=[Arm(m,d,n) for n in ARMS]
        self.qpos=np.concatenate([a.qpos for a in self.arms])
        self.fingers=np.concatenate([a.fingers for a in self.arms])
        self.limits=np.vstack([np.concatenate([a.lower for a in self.arms]),
                               np.concatenate([a.upper for a in self.arms])])
        self.links=np.flatnonzero((m.geom_contype!=0)&(m.geom_bodyid!=0))
        self.spheres={n:(m.geom(n).id,m.body("query_"+n).mocapid.item()) for n in OBSTACLE_COLORS}
        self.proxies={n:[m.geom(f"{n}_{i}").id for i in range(len(seq))] for n,seq in ENVELOPES.items()}
        self.ik=TopIK(self)
        self.link_radii=m.geom_rbound[self.links]

    def solve(self,pose,handles,backoff=0.):
        if self.angle:
            return super().solve(pose,handles,backoff)
        return HandoffKinematics.solve(self,pose,handles,backoff)

    def arm_clearance(self,spheres):
        gap=super().arm_clearance(spheres)
        if not spheres:
            return gap
        m,d=self.model,self.data
        links=d.geom_xpos[self.links]
        for name,centre,radius in spheres:
            spread=max(0.,radius-self.radii.get(name,radius))
            a,b,r=ENDS[name]
            delta=links[:,None,:]-centre-(a+b)*.5
            distance=np.maximum(np.abs(delta)-np.abs(a-b)*.5,0.)
            lower=np.linalg.norm(distance,axis=-1)-self.link_radii[:,None]-r-spread
            for i,j in zip(*np.nonzero(lower<min(gap,.045))):
                reach=.045+spread
                gap=min(gap,mj.mj_geomDistance(m,d,int(self.links[i]),self.proxies[name][j],reach,None)-spread)
        return gap


def support_gap(controller,spheres,pose):
    """Bound each post in the tote frame and test shell and both side grips."""
    if not spheres:
        return .25
    start,end,thickness=[],[],[]
    for name,centre,radius in spheres:
        a,b,r=ENDS[name]
        spread=max(0.,radius-controller.measured_radii.get(name,radius))
        start.append(a+centre)
        end.append(b+centre)
        thickness.append(r+spread)
    rotation=yaw_matrix(pose[3])
    a=(np.concatenate(start)-pose[:3]) @ rotation
    b=(np.concatenate(end)-pose[:3]) @ rotation
    radii=np.concatenate(thickness)
    half=controller.dimensions*.5
    # The grippers contact the ends of the handles, including the open space
    # in this conservative bound. Test both side bars independently.
    boxes=[([0.,0.,half[2]],half+.003)]
    for h in controller.handles:
        boxes.append(([np.sign(h[0])*.128,0.,h[2]],[.029,.051,.010]))
    offset=(a+b)*.5
    extent=np.abs(a-b)*.5
    gap=.25
    for centre,wh in boxes:
        separation=np.maximum(np.abs(offset-centre)-extent-wh,0.)
        gap=min(gap,float(np.min(np.linalg.norm(separation,axis=1)-radii)))
    return gap

