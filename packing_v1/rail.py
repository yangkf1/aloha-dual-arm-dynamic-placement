"""Alternative physical cell with rail-mounted moving probes.

The colored tips are still fit by the RGB-D observer. A metal shaft and collar
move with every tip. They exist in MuJoCo, in the camera images, in planning,
and in the independent contact audit. No extra pose is passed to the policy.
"""
from dataclasses import replace
import numpy as np
import mujoco as mj
from .bridge import CODE
from .transfer import HandoffKinematics
from improvements.reference import OBSTACLE_COLORS, yaw_matrix
from check_workspace import ARMS, Arm

STEEL = (.38, .45, .5, 1.)
DARK = (.105, .14, .18, 1.)
LIGHT = (.70, .75, .8, 1.)
TRACK_Y = -.005
ROD_R = .0055
SLEEVE_R = .009
# A single visual tip defines a vertical swept volume down to the worktop.
# The planned radius covers the shaft, its collar, and base.
ENVELOPE_R = .010


def rail_strokes(specs):
    """Keep carriages disjoint and match the previous peak lateral speeds."""
    limits = {"cart": (0., .094), "cart_b": (-.174, .027), "cart_c": (.188, .027)}
    adjusted = []
    for s in specs:
        x,stroke = limits[s.name]
        adjusted.append(replace(s, x=x, amplitude_x=stroke, lane_y=TRACK_Y, amplitude_y=.003,
                                frequency=s.frequency*s.amplitude_x/stroke,frequency_y=s.y_frequency))
    return tuple(adjusted)


def plate(spec, box, *, molded=False):
    # Split the table collider to allow the rightmost ram to retract below
    # the rail. The slot has a low, visible edge on either side.
    table = spec.geom("table")
    x,y,z = table.pos
    w,h,depth = table.size
    table.contype = table.conaffinity = 0
    x0,x1,y0,y1 = .151,.225,TRACK_Y-.0125,TRACK_Y+.0125
    for i,(l,r,b,t) in enumerate(((x-w,x+w,y-h,y0),(x-w,x+w,y1,y+h),
                                   (x-w,x0,y0,y1),(x1,x+w,y0,y1))):
        half = [(r-l)/2,(t-b)/2,depth]
        box(spec.worldbody,"slotted_table_"+str(i),[(l+r)/2,(t+b)/2,z],half,DARK,group=3)
    # A dark recessed slot and narrow rails sit against the original wood mesh.
    box(spec.worldbody,"recess",[0.,TRACK_Y,.0002],[.235,.017,.0006],DARK, collision=False)
    for sign in (-1,1):
        box(spec.worldbody,f"guide_edge_{sign}",[0.,TRACK_Y+sign*.015,.001],
            [.235,.0018,.0014],STEEL)
    for i in range(-11,12):
        box(spec.worldbody,"scale_"+str(i),[i*.020,TRACK_Y-.010,.0009],
            [.0005,.002,.0001],LIGHT,collision=False)
    # Close the unused half of the tote with a stationary deck below the slider.
    if molded:
        return
    box(spec.body("tote"),"fixed_deck",[.046,0,.119],[.045,.055,.002],STEEL,.004)
    for i in range(3):
        box(spec.body("tote"),"deck_rib_"+str(i),[.047+.011*i,0,.1213],
            [.0015,.04,.0003],DARK,collision=False)


def rod(body, item):
    radius = item.radius
    # The telescoping probe passes down through the slot in the worktop.
    bottom = -.385 if item.name=="cart_c" else -item.z+.0009
    def cylinder(tag, lo, hi, r, rgba):
        body.add_geom(name=item.name+"_"+tag,type=mj.mjtGeom.mjGEOM_CYLINDER,
                      pos=[0.,0.,.5*(lo+hi)],size=[r,.5*(hi-lo),0.],
                      rgba=rgba,contype=1,conaffinity=1)
    cylinder("shaft",bottom,-.7*radius,ROD_R,STEEL)
    cylinder("collar",-radius-.009,-.85*radius,SLEEVE_R,DARK)
    cylinder("band",-radius-.012,-radius-.009,SLEEVE_R,LIGHT)
    if item.name!="cart_c":
        cylinder("slide",bottom,bottom+.012,SLEEVE_R,DARK)
        cylinder("bearing",bottom+.012,bottom+.016,SLEEVE_R,LIGHT)


class ProbeKinematics(HandoffKinematics):
    """Robot-only IK model augmented with tip and vertical probe queries."""
    def __init__(self, pregrasp=False):
        self.pregrasp = pregrasp
        self.ik_max_iterations = 150
        xml = CODE/"baseline"/"transfer_project"/"ALOHA"/"aloha.xml"
        spec = mj.MjSpec.from_file(str(xml))
        for name in OBSTACLE_COLORS:
            body = spec.worldbody.add_body(name="query_"+name,mocap=True)
            body.add_geom(name=name,type=mj.mjtGeom.mjGEOM_SPHERE,size=[.025,0,0],
                          contype=0,conaffinity=0)
            body.add_geom(name=name+"_shaft",type=mj.mjtGeom.mjGEOM_CAPSULE,
                          pos=[0.,0.,-.2],size=[ENVELOPE_R,.2,0],contype=0,conaffinity=0)
        m = self.model = spec.compile()
        d = self.data = mj.MjData(m)
        mj.mj_resetDataKeyframe(m,d,0)
        mj.mj_forward(m,d)
        self.arms = [Arm(m,d,name) for name in ARMS]
        self.qpos = np.concatenate([a.qpos for a in self.arms])
        self.fingers = np.concatenate([a.fingers for a in self.arms])
        self.limits = np.vstack([np.concatenate([a.lower for a in self.arms]),
                                 np.concatenate([a.upper for a in self.arms])])
        self.links = np.flatnonzero((m.geom_contype!=0)&(m.geom_bodyid!=0))
        self.spheres = {n:(m.geom(n).id,m.body("query_"+n).mocapid.item()) for n in OBSTACLE_COLORS}
        self.shafts = {n:m.geom(n+"_shaft").id for n in OBSTACLE_COLORS}

    def arm_clearance(self, spheres):
        gap = super().arm_clearance(spheres)
        m,d = self.model,self.data
        for n,p,r in spheres:
            shaft = self.shafts[n]
            # r includes prediction uncertainty in enlarged queries. A rod is
            # slimmer than its head. Use the smallest design tip for inflation.
            r_shaft = ENVELOPE_R + max(0.,r-.020)
            m.geom_size[shaft,0] = r_shaft
            delta = d.geom_xpos[self.links]-p
            delta[:,2] = np.maximum(delta[:,2],0.)
            bounds = np.linalg.norm(delta,axis=1)-m.geom_rbound[self.links]-r_shaft
            for link in self.links[bounds<min(gap,.045)]:
                gap = min(gap,mj.mj_geomDistance(m,d,int(link),shaft,.045,None))
        return gap


def shaft_gap(controller,spheres,pose):
    if not spheres:
        return .25
    # A vertical cylinder can be projected onto the lowest face of each
    # payload component for distance checks. The core spans the whole height.
    centers = (np.asarray([p for _,p,_ in spheres])-pose[:3]) @ yaw_matrix(pose[3])
    radii = np.asarray([ENVELOPE_R+.003+max(0.,r-.020) for _,_,r in spheres])
    half = controller.dimensions/2.
    def clearance(center,extent):
        delta = centers-center
        delta[:,2] = np.minimum(delta[:,2],0.)
        return float(np.min(np.linalg.norm(np.maximum(np.abs(delta)-extent,0.),axis=1)-radii))
    gap = clearance([0.,0.,half[2]],half)
    for handle in controller.handles:
        extension = (abs(handle[0])-half[0])/2.
        center = handle-[np.copysign(extension,handle[0]),0.,0.]
        gap = min(gap,clearance(center,[abs(extension)+.006,half[1]*.64,.007]))
    return gap

