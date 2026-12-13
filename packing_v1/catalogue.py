"""Three static MuJoCo design studies. These are not trial recordings."""
from pathlib import Path
import numpy as np
from . import bridge
import mujoco as mj
from PIL import Image
from .molded import rounded, shell
from .render import look

INK = (.052,.079,.11,1.)
NAVY = (.048,.145,.246,1.)
DEEP = (.061,.17,.283,1.)
IRON = (.25,.29,.34,1.)
ASH = (.47,.53,.58,1.)
MIST = (.65,.689,.714,1.)
ORANGE = (.92,.30,.04,1.)
RUBBER = (.055,.063,.073,1.)
DARK = (.089,.103,.12,1.)
LATCH = (.14,.16,.18,1.)
STEEL = (.57,.60,.64,1.)


def build(style):
    spec = mj.MjSpec()
    world = spec.worldbody
    world.add_camera(name="product",pos=[0,-.8,.5],quat=[1,0,0,0],fovy=19.)
    world.add_geom(type=mj.mjtGeom.mjGEOM_PLANE,size=[2.,2.,.1],rgba=[.78,.80,.82,1.])
    world.add_light(pos=[-.38,-.4,.95],dir=[.22,.19,-1.],type=mj.mjtLightType.mjLIGHT_DIRECTIONAL,
                    diffuse=[.47,.47,.46],specular=[.10,.10,.10],castshadow=True)
    world.add_light(pos=[.7,.6,.85],dir=[-.8,-.30,-1.],type=mj.mjtLightType.mjLIGHT_DIRECTIONAL,
                    diffuse=[.36,.37,.4],specular=[.16,.16,.16],castshadow=False)
    seq = 0
    def shape(body,x,y,w,h,z1,z2,r,c,bevel=.7):
        nonlocal seq
        seq+=1
        rounded(spec,body,"p"+str(seq),(x,y),(w,h),(z1,z2),r,bevel,c)
    def pin(body,x,y,z,width,r,c):
        body.add_geom(type=mj.mjtGeom.mjGEOM_CYLINDER,
                      pos=[x/1e3,y/1e3,z/1e3],size=[r/1000,width/2000,0],
                      quat=[.70710678,0,.70710678,0],rgba=c,contype=0,conaffinity=0)
    for side in (-1,1):
        pivot = world.add_body(name="bin"+str(side),pos=[side*.148-(.021 if style=="A" else 0),0.,0.],
                               quat=[np.cos(.13),0,0,-np.sin(.13)])
        lid = pivot.add_body(name="panel"+str(side),pos=[0,.070,.107])
        if side==1:
            if style=="A":
                lid.pos[0] += .084
            else:
                theta = np.deg2rad(-68 if style=="B" else -73)
                lid.quat = [np.cos(theta/2),np.sin(theta/2),0,0]
        main,border,plate = {"A":(NAVY,DEEP,MIST),"B":(ASH,MIST,ASH),"C":(DARK,LATCH,DARK)}[style]
        # A continuous thin-walled shell, open at the top.
        shell(spec,pivot,"bin_shell"+str(side),(0,0),(210,140),10.,
              [(6,0,-90),(3.5,.5,-56),(2.5,2,-5),(0,103,0),(.3,105,40),
               (1.4,106,90),(3.1,106,90),(4,104,165),(6.5,10,180),(8,6,130),(10,5,90)],main)
        shape(pivot,0,0,205,135,1.8,7,8,border,1.6)
        if style!="A":
            for sign in (-1,1):
                shape(pivot,0,sign*68.4,201,6.2,96,99,3,border)
                shape(pivot,sign*102,0,8.5,131,96,99,4,border)
            for y in (-1,1):
                for x in (-82,-70,70,82):
                    shape(pivot,x,y*69.8,3,4,8,96,1.3,border)
        # Large unobstructed front face. Corner cover strips on the travel case.
        if style=="C":
            for sign in (-1,1):
                for y in (-1,1):
                    shape(pivot,sign*96,y*61,23,23,3,96,6,RUBBER,2.6)
                    shape(lid,sign*96,y*61-70,23,23,-.2,15,6,RUBBER,2.4)
            shape(pivot,0,0,181,109,9,88,6,RUBBER,4)
            shape(pivot,-27,-5,57,40,87,101,3.9,MIST,1.3)
        if style=="A":
            for sign in (-1,1):
                shape(pivot,0,sign*67,210,8,99,116,3.9,border,1.6)
                shape(pivot,0,sign*64.8,205,5,113.5,116.3,2.2,INK)
            shape(lid,0,-70,206,127,0,7,5,plate,1.65)
            shape(lid,-63,-67,32,57,6.8,7.35,7.,IRON)
            shape(lid,-63,-67,19,46,7.1,11.8,4.,ORANGE,1.8)
            for x in (-68,-63,-58):
                shape(lid,x,-67,1.45,35,11.7,12.4,.7,(.75,.20,.02,1.))
            shape(pivot,0,-70,54,4,85,103,1.95,INK)
            shape(pivot,(-12 if side==1 else 12),-72.5,22,2.7,87,101,1.25,ASH)
        else:
            shape(lid,0,-70,215,145,0,14,10,plate,3.)
            shape(lid,0,-70,194,124,13,15,8,border,1.5)
            shape(lid,0,-70,186,116,14.8,15.4,6,plate,.5)
            shape(lid,0,-70,195,125,-2.4,.1,9,border,.6)
            for sign in (-1,1):
                pin(pivot,sign*66,70,106,42,5,border)
                pin(pivot,sign*66,70,106,44,2.2,STEEL)
            if style=="B":
                for x in (-66,-54,54,66):
                    shape(lid,x,-70,4,95,15,17,1.8,border)
            for x in ((0,) if style=="B" else (-53,53)):
                width=40 if style=="B" else 23
                shape(pivot,x,-72,width+5,5,77,103,2.3,IRON if style=="B" else RUBBER)
                shape(pivot,x,-75,width,6,82 if side<0 else 63,112 if side<0 else 85,2.8,
                      NAVY if style=="B" else ORANGE,2)
                pin(pivot,x,-75,83,width+4,2.6,INK)
                for j in range(3):
                    shape(pivot,x,-78,width-6,1.4,(95 if side<0 else 68)+j*3,
                          (96 if side<0 else 69)+j*3,.6,INK if style=="B" else (.8,.23,.04,1.),.2)
        if style!="C":
            shape(pivot,-40,0,64,91,5.1,15.,6.3,IRON,1.5)
            shape(pivot,-55,8,36,30,15,67,3.4,MIST,1.6)
        for sign in (-1,1):
            if style=="B":
                shape(pivot,sign*104,0,6,82,69,94,2.9,IRON)
                shape(pivot,sign*106,0,5,69,74,89,2.4,INK)
                shape(pivot,sign*108,0,6,77,88,94,2.9,border)
            else:
                for j in (-1,1):
                    shape(pivot,sign*110,j*37,19,11,84,94,3.8,border,2.)
                shape(pivot,sign*119,0,12,85,83,95,4.8,INK if style=="A" else RUBBER,2.)
    m = spec.compile()
    m.vis.global_.offwidth = 1600
    m.vis.global_.offheight = 900
    m.vis.quality.shadowsize = 4096
    m.vis.quality.offsamples = 8
    m.vis.headlight.ambient[:] = [.405,.415,.43]
    m.vis.headlight.diffuse[:] = [.31,.31,.31]
    m.vis.headlight.specular[:] = [.06,.06,.06]
    return m


def render(style,out):
    m = build(style)
    d = mj.MjData(m)
    z = .065 if style=="A" else .105
    look(m,"product",np.array([0.,-1.15,.874]),np.array([0.,0.,z]))
    m.cam_fovy[0] = 16.8 if style=="A" else 16.65
    mj.mj_forward(m,d)
    with mj.Renderer(m,height=900,width=1600) as renderer:
        renderer.update_scene(d,camera="product")
        Image.fromarray(renderer.render()).save(out)


if __name__=="__main__":
    dest = Path(__file__).resolve().parent/"designs"
    dest.mkdir(exist_ok=True)
    for style in "ABC":
        render(style,dest/f"{style}.png")

