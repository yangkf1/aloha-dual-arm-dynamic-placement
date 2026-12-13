"""MuJoCo native studio lighting and materials for recorded data only.

Never import these settings in the sensor loop. The display model is a fresh
copy. All views use mujoco.Renderer and the true mjSTATE_INTEGRATION frames.
"""
from pathlib import Path
import numpy as np
import mujoco as mj
from .render import Film,FLAGS,look,xyz

ARM_WHITE=(.745,.778,.785)
JOINT=(.147,.188,.23)
DARK=(.097,.127,.162)
STEEL=(.508,.582,.64)
ORANGE=(.905,.316,.081)
PALETTE={"bin_shell":(.075,.175,.29),"shelf":(.07,.393,.27),
         "front_guide":(.147,.545,.431),"back_guide":(.147,.545,.431),
         "cover":(.554,.627,.684),"bezel":(.14,.179,.216),"lock_face":(.71,.76,.80),
         "lid_tab":ORANGE,"suspended_ball":(.647,.207,.654),
         "suspended_ball_cart_b":(.838,.166,.128),"suspended_ball_cart_c":(.936,.685,.046),
         "bench_base":(.105,.14,.174),"bench_red":(.213,.264,.306),
         "bench_purple":(.213,.264,.306),"bench_vertical":(.145,.18,.215),
         "workpiece":(.79,.807,.80),"feed_base":(.207,.258,.304),"feed_pad":(.491,.543,.578)}


def setup(m,w=1920,h=1080,shadow=4096,finish="studio"):
    m.vis.global_.offwidth=max(w,1600)
    m.vis.global_.offheight=max(h,1000)
    m.vis.quality.shadowsize=shadow
    m.vis.quality.offsamples=4
    m.vis.quality.numslices=64
    m.vis.quality.numstacks=40
    m.vis.headlight.ambient[:]=[.361,.388,.426]
    m.vis.headlight.diffuse[:]=[.203,.204,.211]
    m.vis.headlight.specular[:]=[.055,.058,.059]
    m.vis.map.shadowscale=.72
    m.vis.map.shadowclip=2.6
    m.vis.map.znear=.017
    m.vis.map.zfar=18.
    # Single shadowing key, low-contrast fill and edge light. No triple
    # silhouettes. Use the stock spot lights in the ALOHA scene.
    lights=[((-.58,-.832,1.68),(.637,.588,.544),(.43,.412,.395),True),
            ((1.1,-.25,1.12),(.229,.243,.26),(.28,.32,.35),False),
            ((.28,1.04,1.20),(.258,.275,.292),(.41,.445,.5),False)]
    for i,(p,diff,spec,shadowed) in enumerate(lights):
        v=np.array([.0,-.015,.10])-p
        m.light_pos[i]=p
        m.light_dir[i]=v/np.linalg.norm(v)
        m.light_diffuse[i]=diff
        m.light_specular[i]=spec
        m.light_castshadow[i]=shadowed
        m.light_cutoff[i]=44.
        m.light_exponent[i]=2.5
    # A clean, seamless studio instead of the lab checkerboard.
    sky=m.tex_data[:m.tex_adr[1]].reshape(6,512,512,3)
    sky[:]=[176,190,202]
    m.vis.rgba.haze[:]=[.687,.746,.793,1.]
    m.vis.rgba.fog[:]=[.687,.746,.793,1.]
    m.vis.map.fogstart=2.46
    m.vis.map.fogend=5.8
    m.geom("floor").size[:2]=[12.,12.]
    m.mat_texid[1,:]=-1
    m.mat_rgba[1]=[.52,.575,.605,1]
    m.mat_reflectance[1]=0.
    m.mat_specular[1]=.025
    if finish=="studio":
        # Native diffuse micrograin texture for a warm grey work surface.
        h0,w0=int(m.tex_height[2]),int(m.tex_width[2])
        noise=np.random.default_rng(724).normal(0.,1.1,(h0,w0,1))
        m.tex_data[m.tex_adr[2]:]=np.clip(np.array([183,181,172])+noise,0,255).astype('uint8').ravel()
    elif finish=="ash":
        m.mat_rgba[2]=[.80,.869,.98,1.]
    m.mat_specular[2]=.048
    m.mat_shininess[2]=.19
    for i in range(m.ngeom):
        g=m.geom(i)
        if not g.rgba[3] or g.group[0]==3:
            continue
        b=m.body(g.bodyid[0]).name
        n=g.name
        if b.startswith(("left/","right/")):
            part=b.split("/")[-1]
            if part in ("upper_arm_link","upper_forearm_link"):
                color=ARM_WHITE
            elif part=="lower_forearm_link":
                color=(.422,.493,.532)
            elif part in ("shoulder_link","base_link","wrist_link"):
                color=JOINT
            elif "finger" in part:
                color=(.201,.243,.279)
            else:
                color=DARK
            g.rgba[:3]=color
        elif n in PALETTE:
            g.rgba[:3]=PALETTE[n]
        elif n.startswith(("rim_","root_","socket","cheek_")):
            g.rgba[:3]=(.105,.215,.325)
        elif n.startswith(("side_bar","support_","flange_","edge_","deck_trim","drive_end_","guide_base")):
            g.rgba[:3]=DARK
        elif n.startswith(("guide_bar","bolt_","motor_fin","bridge_","lock_push")) or n.endswith("_shaft"):
            g.rgba[:3]=STEEL
        elif n.startswith("pad_rib_"):
            g.rgba[:3]=(.69,.17,.042)
        elif i==2 and b=="world":
            g.matid[0]=-1
            g.rgba[:3]=(.311,.374,.406)
    return m


def material_table(m):
    rows=[]
    for i in range(m.ngeom):
        g=m.geom(i)
        n=g.name
        b=m.body(g.bodyid[0]).name
        rgb=None
        if n=="floor":
            spec,shine=.012,.24
        elif n.startswith("suspended_ball"):
            spec,shine=.48,.48
        elif n.endswith("_shaft") or n.startswith(("bolt_","motor_fin","guide_bar_","lock_","bridge_","bearing_","cap_","screw")):
            spec,shine=.67,.37
        elif n in ("bin_shell","cover","workpiece","shelf"):
            spec,shine=(.25,.31) if n!="cover" else (.23,.145)
        elif b.startswith(("left/","right/")):
            spec,shine=.33,.305
            rgb=g.rgba[:3].copy()
        elif i<3:
            spec,shine=.035,.16
        else:
            spec,shine=.189,.294
        rows.append((spec,shine,rgb))
    return rows


def style(sc,materials):
    sc.flags[mj.mjtRndFlag.mjRND_HAZE]=0
    sc.flags[mj.mjtRndFlag.mjRND_REFLECTION]=0
    sc.flags[mj.mjtRndFlag.mjRND_FOG]=1
    for i in range(sc.ngeom):
        g=sc.geoms[i]
        if g.objtype!=mj.mjtObj.mjOBJ_GEOM or g.objid<0:continue
        sp,sh,rgb=materials[g.objid]
        g.specular=sp
        g.shininess=sh
        if rgb is not None:
            g.rgba[:3]=rgb


def paint(renderer,display,idx,camera,materials,shots=1):
    m,d=display.m,display.d
    mj.mj_setState(m,d,display.states[idx],FLAGS)
    if abs(d.time-float(display.rows[idx]["time_s"]))>1.e-5:
        raise ValueError("frame time mismatch")
    eye,aim,fov=camera
    look(m,"wide",np.asarray(eye,dtype=float),np.asarray(aim,dtype=float))
    m.cam_fovy[m.camera("wide").id]=fov
    mj.mj_forward(m,d)
    renderer.update_scene(d,camera="wide",scene_option=display.opt)
    sc=renderer.scene
    if materials is not None:
        style(sc,materials)
    if shots==1:
        return renderer.render()
    # Every contribution is rendered by MuJoCo with a different position
    # on the key-light panel. Fixed symmetric samples avoid flicker.
    centre=sc.lights[1].pos.copy()
    total=None
    for j in range(shots):
        angle=2.399963229728653*j+.214
        radius=np.sqrt((j+.5)/shots)
        p=centre+radius*np.array([.161*np.cos(angle),.155*np.sin(angle),.069*np.sin(angle)])
        v=np.array([0.,0.,.075])-p
        sc.lights[1].pos[:]=p
        sc.lights[1].dir[:]=v/np.linalg.norm(v)
        sample=renderer.render()
        if total is None:
            total=sample.astype(np.uint16)
        else:
            total+=sample
    return ((total+shots//2)//shots).astype(np.uint8)

