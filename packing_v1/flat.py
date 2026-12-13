"""A. One flush, full-length sliding lid with a captive front push lock.

Geometry helpers use mm. Kinematic and sensor parameters use metres.
"""
import numpy as np
import mujoco as mj
from .molded import rounded, shell

NAVY = (.058,.136,.232,1.)
EDGE = (.075,.165,.266,1.)
INK = (.040,.066,.099,1.)
LINER = (.123,.146,.170,1.)
SILVER = (.572,.633,.677,1.)
ALLOY = (.412,.472,.514,1.)
GRAPHITE = (.14,.178,.213,1.)
AMBER = (.894,.284,.042,1.)
RUST = (.650,.175,.018,1.)
STROKE = .012
LOWER_GRIP = .036
PAD_X = -.059
PAD_Y = .003
COVER_Z = .138
PAD_Z = .146
BUTTON_Y = -.0825
BUTTON_Z = .128


def build(spec,box,grip_drop=0.):
    tote = spec.body("tote")
    lid = spec.body("lid")
    bolt = spec.body("bolt")
    for part in (lid,bolt):
        for geom in list(part.geoms):
            spec.delete(geom)
    for name in ("channel_-1","channel_1","lock_sleeve"):
        spec.delete(spec.geom(name))
    # Independent wall and bar colliders preserve the interior cavity and
    # handle openings. The central lock enters through a slot in the front.
    for g in list(tote.geoms):
        if not g.name and g.pos[1]<-.064 and g.size[0]>.09:
            spec.delete(g)
            for s in (-1,1):
                box(tote,f"fascia_{s}",[s*.058,-.067,.065],[.041,.003,.065],[0,0,0,0])
            box(tote,"fascia_base",[0,-.067,.050],[.017,.003,.050],[0,0,0,0])
        elif not g.name or g.name.startswith(("tote_floor","left_handle","right_handle")):
            g.rgba = [*INK[:3],0.]
        elif g.name.startswith(("pocket","liner")):
            g.rgba = LINER

    def form(body,*args,**kw):
        return rounded(spec,body,*args,**kw)
    shell(spec,tote,"bin_shell",(0,0),(210,140),11.,
          [(6,-4,-90),(3.9,-3.3,-53),(2.5,-1.5,-15),(1.9,2,0),(0,111,0),
           (0,127,0),(.55,129,42),(2,130,90),(4.8,130,90),(5.6,129.5,128),
           (6.1,128,180),(6.5,8,180),(7,5.6,130),(10,4,90)],NAVY)
    form(tote,"inlay",(46,0),(96,120),(5.,83.),7.5,2.,LINER,.005)
    form(tote,"inlay_seam",(46,0),(82,105),(82.85,83.6),6.,.31,GRAPHITE)
    # Rounded grip roots meet the existing lateral capture surfaces. All
    # raised trim stays below the travel plane of the single cover.
    for s in (-1,1):
        form(tote,f"side_bar_{s}",(147*s,0),(12.2,96),(115.9,126.1),5.9,2.6,INK)
        form(tote,f"grip_inlay_{s}",(147*s,0),(7.6,72),(125.9,126.6),3.75,.32,GRAPHITE)
        for j in (-1,1):
            form(tote,f"support_{s}_{j}",(s*126,j*43),(54,10.2),(115.9,126.1),5.,2.4,INK)
            form(tote,f"root_{s}_{j}",(s*107,j*43),(16,14),(111,127),5.,2.2,EDGE)
        # Rails with overhanging caps capture both long edges of the lid.
        form(tote,f"rim_{s}",(0,s*67),(209,8),(119,140),3.95,1.65,EDGE,.001)
        form(tote,f"flange_{s}",(0,s*64),(204,7.2),(138.65,141.3),3.55,.83,INK,.0007)
        form(tote,f"base_{s}",(0,s*67.15),(190,3.1),(-1.,2.),1.5,.7,INK)

    form(lid,"cover",(0,0),(205,124.5),(130.85,138.),6.,1.65,(.422,.481,.535,1.),.022,
         friction=[.58,.002,.0001],solref=[.006,1.])
    # Shallow thumb pad moulded into a dark bezel with three grip ribs.
    form(lid,"bezel",(-59,3),(28,52),(137.92,138.65),6.,.31,GRAPHITE)
    form(lid,"lid_tab",(-59,3),(19,43),(138.,146.),4.,1.3,AMBER,.0034,
         friction=[.9,.002,.0001],solref=[.005,1.])
    for j in (-1,0,1):
        form(lid,f"pad_rib_{j}",(-59+4*j,3),(1.35,31),(145.85,146.46),.65,.22,RUST)
    # The tooth moves with the lid. At full button travel the plunger stem
    # obstructs the tooth's path, even if the manipulator lets go of the lid.
    form(lid,"keeper",(-12,-54),(10,12),(117,131.2),1.5,.65,GRAPHITE,.0015)
    joint = spec.joint("lock_slide")
    joint.range = [0.,STROKE]
    joint.frictionloss = .22
    joint.damping[0] = 1.1
    form(bolt,"lock_tongue",(0,-70),(10,16),(118,124),1.25,.47,ALLOY,.002)
    form(bolt,"lock_push",(0,-82.5),(28,9),(106,128),2.8,1.45,ALLOY,.005,solref=[.005,1.])
    form(bolt,"lock_face",(0,-86.95),(23,1.5),(109,125),.73,.48,SILVER)
    for j in (-1,0,1):
        form(bolt,f"button_rib_{j}",(j*4,-87.7),(1.2,.72),(113,121),.34,.25,GRAPHITE)
    form(tote,"socket",(0,-70.15),(44,3.8),(99,129),1.85,1.25,INK)
    form(tote,"socket_ledge",(0,-73.2),(42,8.4),(100,104.6),3.55,1.5,EDGE)
    for j in (-1,1):
        form(tote,f"cheek_{j}",(j*18,-72.7),(6,8),(102,128),2.85,1.1,EDGE)
    if grip_drop:
        # Translate all four supports, both bars and their visual shells
        # together. The fingertip target is derived from the same CAD datum.
        for g in tote.geoms:
            if (g.name.startswith(("left_handle","right_handle","side_bar_","support_",
                                   "grip_inlay_","root_")) or (not g.name and abs(g.pos[0])>.110)):
                g.pos[2] -= grip_drop
        for name in ("left_handle","right_handle"):
            spec.site(name).pos[2] -= grip_drop

