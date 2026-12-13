"""Rugged case with a passive rear hinge, two separate working front clasps
and an overhanging rim that the side gripper can actually take hold of.
"""
from math import sin, cos
import numpy as np
import mujoco as mj
from .molded import rounded, shell
from .kinematics import rz

OPEN_ANGLE = np.deg2rad(84.)
CATCH_TRAVEL = np.deg2rad(48.)
HINGE = np.array([0.,.065,.130])
LIFT_EDGE = np.array([.116,-.132,.012])
PIVOT = np.array([.064,-.079,.103])
SIDE_PARK = np.array([.178,-.250,.210])
BODY = (.094,.106,.125,1.)
LID = (.119,.147,.179,1.)
RUBBER = (.050,.061,.072,1.)
SLATE = (.082,.111,.153,1.)
EDGE = (.059,.081,.106,1.)
METAL = (.36,.39,.41,1.)
AMBER = (.80,.224,.024,1.)
DEEP = (.54,.122,.009,1.)
LINER = (.105,.112,.124,1.)


def rim_point(angle,backoff=0.):
    x,y,z = LIFT_EDGE
    return HINGE + [x+backoff,y*cos(angle)+z*sin(angle),-y*sin(angle)+z*cos(angle)]


def side_pose(ik,tcp,yaw=0.,angle=0.):
    # The gripper points along -X and closes across the rotating lid's normal.
    a = angle-np.pi/2
    rot = rz(yaw+np.pi) @ [[1.,0.,0.],[0.,cos(a),-sin(a)],[0.,sin(a),cos(a)]]
    return ik.solve_rotation(1,tcp,rot,branch=-1)


def add_case(spec,box):
    tote = spec.body("tote")
    # Keep the collision boxes that define the open cavity and both carry bars.
    # The outer moulding is hollow, so a convex mesh collision would fill it in.
    for g in tote.geoms:
        if g.name.startswith(("left_handle","right_handle")) or (not g.name and abs(g.pos[0])>.110):
            g.rgba = RUBBER if g.name else EDGE
        elif not g.name or g.name=="tote_floor":
            g.rgba = [*BODY[:3],0.]
        elif g.name.startswith(("pocket","liner")):
            g.rgba = LINER
    for key in ("lid","bolt"):
        spec.delete(spec.body(key))
    for key in ("channel_1","channel_-1","lock_sleeve"):
        spec.delete(spec.geom(key))

    def form(body,*args,**kw):
        return rounded(spec,body,*args,**kw)
    def pin(body,name,x,y,z,w,r,color):
        body.add_geom(name=name,type=mj.mjtGeom.mjGEOM_CYLINDER,
                      pos=np.array([x,y,z])*.001,size=[r*.001,w*.0005,0.],
                      quat=[.70710678,0,0.70710678,0],rgba=color,contype=0,conaffinity=0,mass=0.)
    # Continuous rounded corners, a raised lip and a subtly tapered lower shell.
    shell(spec,tote,"case_shell",(0,0),(210,140),8.,
          [(6,-4,-90),(3.8,-3.6,-60),(2.2,-1,-17),(1.7,3,0),(0,111,0),
           (.10,124,0),(.5,128,40),(1.5,129,90),(4.8,129,90),(5.6,128,135),
           (6.2,126,180),(6.5,7,180),(8,4,124),(11,3.8,90)],BODY)
    # Curved stiffeners and four corner bumpers, recessed foam on the right.
    form(tote,"foam_right",(46,0),(97,118),(5,85),6.,2.,LINER,.004)
    form(tote,"foam_top",(46,0),(81,98),(84.8,85.4),5.,.25,(.079,.086,.095,1.))
    for side in (-1,1):
        form(tote,f"lip_fb_{side}",(0,side*67),(201,6),(117.,130.),2.9,.8,SLATE)
        form(tote,f"lip_lr_{side}",(side*102,0),(6,131),(117.,130.),2.9,.9,SLATE)
        form(tote,f"trim_{side}",(0,side*69.7),(203,2.5),(114.,117.),1.15,.7,EDGE)
        form(tote,f"foot_{side}",(0,side*68.7),(198,3.2),(2.,6.),1.54,.65,EDGE)
        for i in (-1,1):
            form(tote,f"corner_{side}_{i}",(side*94,i*60),(23,21),(-3.8,116.),6.8,2.8,RUBBER)
            form(tote,f"bumper_{side}_{i}",(side*94,i*60),(24,22),(105.,124.),6.8,2.,RUBBER)
            form(tote,f"rail_{side}_{i}",(side*83,i*69),(8,4),(2,116.),1.98,.92,EDGE)
            # A narrower side of the carry arm is visible beneath its bar.
            form(tote,f"grip_root_{side}_{i}",(side*108,i*43),(17,14),(108.,127.),3.,1.4,EDGE)
        form(tote,f"side_grip_{side}",(side*147,0),(12.25,93.),(115.9,126.2),4.5,2.,RUBBER)
        for j in range(-4,5):
            form(tote,f"grip_ridge_{side}_{j}",(side*147,j*7),(8,1.3),(126.,126.45),.62,.2,EDGE)
        pin(tote,f"hinge_anchor_{side}",side*68,65,130,54,5.5,EDGE)
        pin(tote,f"hinge_pin_{side}",side*68,65,130,57,2.8,METAL)

    lid = tote.add_body(name="lid",pos=HINGE)
    lid.add_joint(name="lid_hinge",type=mj.mjtJoint.mjJNT_HINGE,axis=[-1.,0.,0.],
                  limited=True,range=[0.,OPEN_ANGLE],damping=.008,armature=.00009,
                  frictionloss=.012,solref_limit=[.005,1.],solref_friction=[.006,1.],
                  solimp_friction=[.995,.999,.001,.5,2.])
    # The closed lid sits within the edge trim. Contacts on its top, the
    # protruding grip, and both capture lips all transmit torque to this hinge.
    shell(spec,lid,"cover",(0,-65),(197,126),7.,
          [(2.,.8,-90),(.6,1.3,-45),(0.,2.6,0),(0.,11.,0),(.6,13.,29),
           (2.6,15.,65),(4.2,15.6,90),(9.8,15.6,90),(11,14.95,129),(12,14.6,90)],
          LID,.023,friction=[1.,.004,.001])
    form(lid,"gasket",(0,-65),(191,119),(-.1,1.6),6.,.57,EDGE)
    form(lid,"lining",(0,-65),(177,103),(-.55,.4),6.,.35,LINER)
    form(lid,"finger_lip",(113,-132),(35,20),(6.8,17.2),4.,1.25,RUBBER,.002,
         friction=[1.8,.009,.001],condim=6,solref=[.006,1.])
    form(lid,"ear_connector",(96,-125),(21,18),(6.8,17.2),4.,1.,EDGE,.001)
    for i in (-1,1):
        for j in (-1,1):
            form(lid,f"lid_corner_{i}_{j}",(i*88,-65+j*51),(22,24),(9.2,17.8),5.8,2.,RUBBER)
            form(lid,f"lid_land_{i}_{j}",(i*88,-65+j*51),(14,15),(17.7,18.3),3.,.25,EDGE)
        form(lid,f"lid_flank_{i}",(i*80,-65),(5.,94.),(14.5,16.6),2.3,1.,SLATE)
        form(lid,f"lid_step_{i}",(i*71,-65),(2.7,84.),(14.45,15.35),1.33,.38,EDGE)
        form(lid,f"keeper_{i}",(64*i,-134),(24,14),(5.5,13.),2.,.55,EDGE,.0015)
        pin(lid,f"hinge_bar_{i}",i*27,0,0,24,5.7,RUBBER)
        # Each orange clasp has its own pivot, friction and hard rotational
        # stops. At full stroke the overhang blocks the keeper's upward path.
        bx = i*64
        form(tote,f"latch_base_{i}",(bx,-71.2),(32,7),(80.,113.),3.,1.,RUBBER)
        pin(tote,f"latch_pin_{i}",bx,-79,103,32,4.8,EDGE)
        pin(tote,f"latch_axle_{i}",bx,-79,103,34,2.2,METAL)
        name = "clasp_left" if i<0 else "clasp_right"
        body = tote.add_body(name=name,pos=PIVOT*[i,1,1],
                             quat=[cos(CATCH_TRAVEL/2),sin(CATCH_TRAVEL/2),0.,0.])
        body.add_joint(name=name+"_hinge",type=mj.mjtJoint.mjJNT_HINGE,axis=[-1.,0.,0.],
                       limited=True,range=[0.,CATCH_TRAVEL],armature=.00004,
                       damping=.0028,frictionloss=.006,solref_limit=[.005,1.],
                       solref_friction=[.006,1.],solimp_friction=[.995,.999,.001,.5,2.])
        form(body,name+"_face",(0,0),(26,6),(-4.,46.),2.5,1.5,AMBER,.005,
             friction=[.7,.002,.0001],solref=[.005,1.])
        form(body,name+"_hook",(0,5),(26,16),(41.4,47.3),2.,.65,AMBER,.002,
             solref=[.005,1.])
        pin(body,name+"_barrel",0,0,0,22,5.7,DEEP)
        for j in (10,14,18):
            form(body,name+"_knurl_"+str(j),(0,-3.2),(17,1.05),(j,j+1.3),.48,.44,DEEP)

