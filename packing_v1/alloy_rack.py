"""The Carry-Lab receiver on two full-length, table-parallel guides."""
from xml.etree import ElementTree
import numpy as np
import mujoco as mj
from .bridge import CODE

CARRY_LAB = CODE/"baseline"/"transfer_project"/"Carry-Lab"/"scene.xml"
TABLE_HALF = .610
MOUNT_Z = .034
DARK = (.093,.124,.155,1.)
RAIL = (.515,.567,.604,1.)
TRACK = (.226,.271,.317,1.)


def frame(sp, *, uprights=False):
    """Retain the low extrusions. Support replay of the earlier tall mock-up."""
    sp.add_material(name="brushed",rgba=[.573,.608,.64,1.],specular=.68,shininess=.27)
    sp.add_material(name="bracket",rgba=[.106,.139,.167,1.],specular=.34,shininess=.23)
    sp.add_material(name="joint",rgba=[.183,.21,.232,1.],specular=.44,shininess=.20)
    members = [g for g in sp.worldbody.geoms if g.group==1]
    if len(members)!=31:
        raise ValueError("Unexpected ALOHA frame assets")
    for i,g in enumerate(members):
        if not uprights and g.pos[2]>.060:
            sp.delete(g)
            continue
        g.name = "aloha_frame_%02d_%s"%(i,g.meshname)
        g.material = "brushed" if "extrusion" in g.meshname else "bracket"


def mount(sp,box):
    """Copy all four original rack solids verbatim in the slider coordinate system."""
    root = ElementTree.parse(CARRY_LAB)
    source = root.find(".//worldbody/body[@name='rack']")
    defaults = root.find(".//default[@class='rack']/geom")
    rack = sp.body("rack")
    rack.pos = [0.,.21,MOUNT_Z]
    rack.quat = [1.,0.,0.,0.]
    for geom in list(rack.geoms):
        sp.delete(geom)
    components = source.findall("geom")
    if len(components)!=4:
        raise ValueError("Expected the four Carry-Lab tray geometries")
    for elem,name in zip(components,("shelf","back_guide","left_guide","right_guide"),strict=True):
        attr = {**defaults.attrib,**elem.attrib}
        args = {k:np.fromstring(attr[k],sep=" ") for k in ("pos","size","rgba","friction")}
        rack.add_geom(name=name,type=mj.mjtGeom.mjGEOM_BOX,**args)
    sp.site("rack_target").pos = np.fromstring(source.find("site[@name='rack_target']").get("pos"),sep=" ")
    rack.add_joint(name="receiver_x",axis=[1.,0.,0.],type=mj.mjtJoint.mjJNT_SLIDE,
                   damping=1.,limited=True,range=[-.397,.397])
    sp.add_actuator(name="receiver_x",target="receiver_x",
                    trntype=mj.mjtTrn.mjTRN_JOINT).set_to_position(3500.,kv=155.)
    world=sp.worldbody
    cy=rack.pos[1]
    # Bridge the four longitudinal 20 mm ALOHA extrusions. Seat the guide
    # strips on their top faces with continuous supports in between them.
    def support(name,y,dy,shade):
        for k,(x,hx) in enumerate([(0.,.420),(-.515,.075),(.515,.075)]):
            box(world,f"{name}_support_{k}",[x,y,.010],[hx,dy,.010],shade)
    def screw(tag,x,y,z,r=.0026):
        for mat,d,h,end in [(RAIL,r,.00042,"head"),(DARK,.49*r,.00047,"hex")]:
            world.add_geom(name=f"{tag}_{end}",type=mj.mjtGeom.mjGEOM_CYLINDER,
                        pos=[x,y,z+h],size=[d,h,0.],rgba=mat,contype=0,conaffinity=0,mass=0.)
    for s in (-1,1):
        y = cy+s*.076
        support("track_"+str(s),y,.013,TRACK)
        box(world,f"guide_base_{s}",[0.,y,.022],[TABLE_HALF,.013,.002],DARK)
        box(world,f"guide_bar_{s}",[0.,y,.026],[TABLE_HALF,.006,.002],RAIL)
        for j in (-1,1):
            box(world,f"guide_slot_{s}_{j}",[0.,y+j*.0061,.026],[.594,.00016,.00065],DARK,collision=False)
            # The shell overlaps the rail only laterally. The shoe runs above it.
            box(rack,f"slider_{s}_{j}",[j*.128,s*.076,-.00293],[.033,.014,.00293],DARK,.026)
            for b in (-1,1):
                box(rack,f"wiper_{s}_{j}_{b}",[j*.128+b*.030,s*.076,-.00293],
                    [.0015,.0141,.00287],TRACK,collision=False)
                box(rack,f"chevron_{s}_{j}_{b}",[j*.128,s*.076+b*.010,-.007],
                    [.031,.003,.0011],TRACK,.003)
            box(world,f"limit_{s}_{j}",[j*.595,y,.0345],[.014,.017,.0065],DARK)
            for b in (-1,1):
                screw(f"cap_{s}_{j}_{b}",j*.595,y+b*.009,.041)
        for j in range(-6,7):
            screw(f"rail_screw_{s}_{j}",.089*j,y,.02725,.0019)
    support("belt",cy,.013,DARK)
    box(world,"shuttle_belt",[0.,cy,.0235],[.584,.009,.0035],(.042,.054,.066,1.))
    box(rack,"belt_clamp",[0.,0.,-.00345],[.039,.014,.00345],TRACK,.021)
    for s in (-1,1):
        box(world,f"drive_end_{s}",[s*.595,cy,.024],[.014,.056,.004],DARK)
        box(world,f"pulley_case_{s}",[s*.589,cy,.034],[.020,.031,.006],TRACK)
        for j in (-1,1):
            screw(f"endbolt_{s}_{j}",s*.593,cy+j*.022,.040)
        for j in range(-2,3):
            box(world,f"motor_fin_{s}_{j}",[s*.59,cy+j*.006,.0406],[.015,.0013,.00065],
                RAIL,collision=False)

