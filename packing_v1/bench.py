"""Instrumented obstacle test bench. Dimensions in this module are mm.

All three carriers are kinematically driven, as in the reference experiment.
The rigid posts and two links are part of the actual collision geometry.
The thin seals, engraved scale, trim and fasteners are decorative.
"""
import numpy as np
import mujoco as mj
from .molded import rounded

INK = (.052,.072,.086,1.)
SLATE = (.147,.187,.218,1.)
ALU = (.495,.547,.576,1.)
STEEL = (.31,.39,.43,1.)
DARK = (.088,.112,.132,1.)
SILVER = (.663,.705,.705,1.)
TIP_MM = {"cart_b":24., "cart":18., "cart_c":16.}
# The centre probe uses a rigid offset. Its post always clears both other
# carriages, even where the red and purple XY projections cross.
OFFSET = (78.,-72.)
BEND = (0.,-72.)
T = mj.mjtGeom


def cylinder(body,tag,xy,z0,z1,r,color,physical=True):
    return body.add_geom(name=tag,type=T.mjGEOM_CYLINDER,pos=np.r_[xy,(z0+z1)*.5]*.001,
                         size=[r*.001,(z1-z0)*.0005,0.],rgba=color,mass=0.,
                         contype=int(physical),conaffinity=int(physical))


def deck(spec,box):
    # A through-table ram travels under a flexible, flush XY seal at right.
    # Replace only the collider of the worktop, preserving its wooden mesh.
    table=spec.geom("table")
    x,y,z = table.pos
    w,h,depth = table.size
    table.contype=table.conaffinity=0
    a,b,c,d=.152,.224,.014,.058
    for i,(lo,hi,front,back) in enumerate(((x-w,x+w,y-h,c),(x-w,x+w,d,y+h),
                                             (x-w,a,c,d),(b,x+w,c,d))):
        box(spec.worldbody,"bench_table_"+str(i),[(lo+hi)/2,(front+back)/2,z],
            [(hi-lo)/2,(back-front)/2,depth],DARK,group=3)
    world=spec.worldbody
    def panel(name,xy,wh,lo,hi,col,r=4.0):
        rounded(spec,world,"bench_"+name,xy,wh,(lo,hi),r,.48,col)
    panel("edge",(6,-11),(480,190),-.85,.72,ALU,10)
    panel("base",(6,-11),(475,185),.50,1.02,INK,8)
    # Flush planar motors left and front, and a sealed XY stage at right.
    for key,xy,wh in [("red",(-142,3),(151,109)),("purple",(81,-48),(291,104)),
                      ("vertical",(188,36),(104,59))]:
        panel(key+"_edge",xy,wh,.89,1.29,STEEL)
        panel(key,xy,(wh[0]-3,wh[1]-3),1.23,1.58,SLATE if key!="vertical" else DARK)
        for u in (-1,1):
            for v in (-1,1):
                p=(xy[0]+u*(wh[0]/2-4.5),xy[1]+v*(wh[1]/2-4.5))
                cylinder(world,f"bolt_{key}_{u}_{v}",p,1.57,1.87,1.83,ALU,False)
                cylinder(world,f"socket_{key}_{u}_{v}",p,1.86,1.92,.83,INK,False)
    for i in range(-21,23):
        line = 6.5 if i%5==0 else 3.5
        box(world,"index_"+str(i),[.01*i,.075-line*.0005,.00115],[.00027,line*.0005,.00009],
            ALU,collision=False)
    for i in range(9):
        box(world,"seal_"+str(i),[.156+.008*i,.036,.00162],[.00034,.024,.00009],
            SLATE,collision=False)
    # Split the thin deck at the same opening. The shaft travels through it.
    for i,(l,r,f,k) in enumerate(((-.234,.246,-.106,c),(-.234,.246,d,.084),
                                   (-.234,a,c,d),(b,.246,c,d))):
        box(world,"plate_contact_"+str(i),[(l+r)/2,(f+k)/2,.00032],
            [(r-l)/2,(k-f)/2,.00123],[0.,0.,0.,0.])
    follower=world.add_body(name="ram_bushing",mocap=True,pos=[.188,.036,0])
    rounded(spec,follower,"ram_follower",(0,0),(24,24),(1.8,3.55),5.,.68,ALU)
    cylinder(follower,"bearing_outer",(0,0),3.5,5.8,9.,INK,False)
    cylinder(follower,"bearing_inner",(0,0),5.74,6.2,6.5,STEEL,False)


def install(spec,body,item):
    name=item.name
    head=TIP_MM[name]
    centre=name=="cart"
    ram=name=="cart_c"
    xy=OFFSET if centre else (0.,0.)
    floor=-1000.*item.z
    shade=tuple(item.rgba)
    def part(key,z0,z1,r,metal,physical=True,where=xy):
        cylinder(body,name+"_"+key,where,z0,z1,r,metal,physical)
    if ram:
        # The lower end remains below a through-bore at maximum extension.
        part("shaft",-405,-11,4.8,ALU)
        part("cap",-18.2,-11,7.0,INK)
        part("seat",-18.6,-17.0,6.3,SILVER,False)
    else:
        # Low-profile moving magnetic puck, no horizontal support rail.
        rounded(spec,body,name+"_foot",xy,(29.,29.),(floor+1.88,floor+10.4),
                5.1,1.3,DARK,.012)
        rounded(spec,body,name+"_base_trim",xy,(27.,27.),(floor+9.85,floor+11.6),
                4.6,.65,ALU)
        part("ferrule",floor+10.,floor+23.,10.,INK)
        part("band",floor+16.,floor+19.,10.1,shade,False)
        part("flange",floor+22.,floor+25.,8.,STEEL)
        part("shaft",floor+24.,-1 if centre else -17,5.5,ALU)
    if not centre and not ram:
        part("cap",-30.,-17.,8.,DARK)
        part("seat",-31.,-28.8,8.1,SILVER,False)
    if centre:
        # The horizontal bridge is above the entire red head. The forward
        # offset also leaves the right-hand ram free to travel vertically.
        for key,p,wh in [("cross",(39.,-72.),(90.,12.)),("reach",(0.,-36.),(12.,84.))]:
            rounded(spec,body,"bridge_"+key,p,wh,(-6.,5.),5.9,1.45,STEEL,.016)
            rounded(spec,body,"inset_"+key,p,(wh[0]-6.,wh[1]-6.),(4.94,5.45),2.95,.24,SLATE)
        for i,p in enumerate([OFFSET,BEND]):
            part("elbow"+str(i),-8.,6.,7.6,DARK,True,p)
            part("screw"+str(i),5.98,6.8,4.3,SILVER,False,p)
            part("thread"+str(i),6.7,6.85,2.,INK,False,p)
        rounded(spec,body,"tip_mount",(0.,-19.),(14.,12.),(-7.,6.),3.,1.2,INK,.003)
    return head*.001

