"""Display-only ALOHA bench. The original archive and sensing model stay untouched."""
from pathlib import Path
import numpy as np
import mujoco as mj
from .bridge import PROJECT
from .render import Film, FLAGS, look

TRIAL = PROJECT/"packing_v1"/"runs"/"alloy_low_01"/"trial_02"
PREVIEWS = PROJECT/"packing_v1"/"designs"/"alloy"


def lighting(m,width,height,shadow=4096):
    m.vis.global_.offwidth=max(1600,width)
    m.vis.global_.offheight=max(1000,height)
    m.vis.quality.shadowsize=shadow
    m.vis.quality.offsamples=4
    m.vis.quality.numslices=64
    m.vis.quality.numstacks=40
    m.vis.headlight.ambient[:]=[.389,.407,.429]
    m.vis.headlight.diffuse[:]=[.273,.284,.294]
    m.vis.headlight.specular[:]=[.033,.033,.034]
    m.vis.map.shadowscale=.915
    m.vis.map.shadowclip=3.5
    m.vis.map.znear=.016
    m.vis.map.zfar=24.
    lights=[((.60,.67,1.88),(.568,.533,.496),(.53,.505,.456),True),
            ((-1.14,-.34,1.06),(.24,.267,.303),(.405,.49,.565),False),
            ((.21,-1.04,1.28),(.28,.29,.306),(.508,.515,.564),False)]
    for i,(p,diff,spec,shadowed) in enumerate(lights):
        v=np.array([.0,-.035,.15])-p
        m.light_pos[i]=p
        m.light_dir[i]=v/np.linalg.norm(v)
        m.light_diffuse[i]=diff
        m.light_specular[i]=spec
        m.light_castshadow[i]=shadowed
        m.light_cutoff[i]=52.
        m.light_exponent[i]=1.7
    # Matte blue-grey infinity floor with a neutral horizon. Keep the actual
    # wood texture, including the grain and bevel on the ALOHA table edge.
    sky=m.tex_data[m.tex_adr[0]:m.tex_adr[1]].reshape(6,512,512,3)
    # The vertical component of the built-in cube gradient is common
    # across face seams. Tint the horizon without a hard background edge.
    level=sky[...,2].astype(np.float32)/178.
    profile=np.clip((level-.355)*3.5,0.,1.)
    sky[:]=np.rint(np.array([101,123,141])-profile[...,None]*[66.,73.,78.]).astype("uint8")
    m.vis.rgba.haze[:]=[.396,.482,.553,1.]
    m.vis.rgba.fog[:]=[.396,.482,.553,1.]
    m.vis.map.fogstart=3.75
    m.vis.map.fogend=7.25
    m.geom("floor").size[:2]=[16.,16.]
    floor=m.mat("groundplane").id
    m.mat_texid[floor,:]=-1
    m.mat_rgba[floor]=[.324,.387,.447,1.]
    m.mat_specular[floor]=.018
    m.mat_shininess[floor]=.14
    m.mat_reflectance[floor]=0.
    wood=m.mat("table").id
    m.mat_rgba[wood]=[.906,.935,.969,1.]
    m.mat_specular[wood]=.075
    m.mat_shininess[wood]=.29
    black=m.mat("black").id
    m.mat_rgba[black]=[.151,.164,.183,1.]
    m.mat_specular[black]=.41
    m.mat_shininess[black]=.226
    m.geom_matid[2]=m.mat("joint").id
    for i in range(m.ngeom):
        g=m.geom(i)
        if g.group[0]==3 or not g.rgba[3]:continue
        b=m.body(g.bodyid[0]).name
        n=g.name
        if b.startswith(("left/","right/")):
            if b.endswith(("lower_forearm_link","wrist_link")):
                g.matid[0]=m.mat("joint").id
        elif n=="suspended_ball":g.rgba[:3]=[.745,.143,.665]
        elif n=="suspended_ball_cart_b":g.rgba[:3]=[.924,.126,.107]
        elif n=="suspended_ball_cart_c":g.rgba[:3]=[.999,.744,.030]
        elif n=="bin_shell":g.rgba[:3]=[.062,.169,.306]
        elif n=="cover":g.rgba[:3]=[.444,.493,.543]
        elif n=="lid_tab":g.rgba[:3]=[.951,.300,.055]
        elif n=="workpiece":g.rgba[:3]=[.844,.859,.874]
        elif n.startswith(("rim_","root_","socket","cheek_")):g.rgba[:3]=[.092,.216,.345]
        elif n.endswith("_shaft") or n.startswith(("motor_fin","guide_bar_","bridge_","bearing_inner")):
            g.rgba[:3]=[.554,.627,.686]
    return m


class Playback:
    def __init__(self,src=TRIAL,width=1920,height=1080,shadow=4096):
        original=Film(Path(src))
        if not original.summary.get("alloy") or original.summary.get("uprights",True) or not original.summary.get("success"):
            raise ValueError("Choose a completed --alloy trial")
        self.rows=original.rows
        self.film=original
        self.states=original.states
        self.summary=original.summary
        self.opt=original.opt
        self.opt.geomgroup[1]=1
        self.m=lighting(original.m,width,height,shadow)
        self.d=mj.MjData(self.m)
        self.w=width
        self.h=height
        self.material={}
        for i in range(self.m.ngeom):
            n=self.m.geom(i).name
            if n.startswith("suspended_ball"): pair=.55,.44
            elif n.endswith("_shaft") or n.startswith(("motor_fin","bolt_","guide_bar_","bridge_","lock_","bearing_")):
                pair=.63,.285
            elif n=="cover": pair=.26,.17
            elif n in ("bin_shell","shelf","workpiece"): pair=.19,.33
            elif self.m.geom_matid[i]<0:pair=.16,.30
            else:continue
            self.material[i]=pair

    def __enter__(self):
        self.renderer=mj.Renderer(self.m,height=self.h,width=self.w)
        return self

    def __exit__(self,*args):
        self.renderer.close()

    def pose(self,idx,camera):
        eye,focus,fov=camera
        m,d=self.m,self.d
        mj.mj_setState(m,d,self.states[idx],FLAGS)
        if abs(d.time-float(self.rows[idx]["time_s"]))>1.e-5:
            raise ValueError("Recording time mismatch")
        look(m,"wide",np.array(eye,dtype=float),np.array(focus,dtype=float))
        m.cam_fovy[m.camera("wide").id]=fov
        mj.mj_forward(m,d)

    def draw(self,idx,camera,samples=1):
        self.pose(idx,camera)
        r=self.renderer
        r.update_scene(self.d,camera="wide",scene_option=self.opt)
        sc=r.scene
        sc.flags[mj.mjtRndFlag.mjRND_HAZE]=0
        sc.flags[mj.mjtRndFlag.mjRND_REFLECTION]=0
        sc.flags[mj.mjtRndFlag.mjRND_FOG]=1
        for i in range(sc.ngeom):
            g=sc.geoms[i]
            if g.objtype==mj.mjtObj.mjOBJ_GEOM and g.objid in self.material:
                g.specular,g.shininess=self.material[g.objid]
        if samples==1:return r.render()
        # A fixed set of positions on a softbox. All samples use the identical
        # timestamp. Neither the actors nor the camera are interpolated here.
        key=next(sc.lights[j] for j in range(sc.nlight) if sc.lights[j].castshadow)
        source=key.pos.copy()
        total=None
        for j in range(samples):
            a=j*2.399963229728653+.275
            rad=np.sqrt((j+.5)/samples)
            p=source+rad*np.array([.231*np.cos(a),.174*np.sin(a),-.07*np.sin(a)])
            v=np.array([0.,-.035,.15])-p
            key.pos[:]=p
            key.dir[:]=v/np.linalg.norm(v)
            frame=r.render()
            if total is None:total=frame.astype(np.uint16)
            else:total+=frame
        return ((total+samples//2)//samples).astype("uint8")

