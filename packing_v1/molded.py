"""Original moulded tote geometry. Dimensions in this file are in mm.

Surface profiles are revolved around a rounded rectangle. The two panels,
bridge and latch have their own closed meshes, mass and contact surfaces.
Small moulding details do not create extra collision seams.
"""
import numpy as np
import mujoco as mj

LID_TOP = .155
LOCK_TOP = .154
AMBER = (.86,.245,.024,1.)
HONEY = (.63,.145,.016,1.)
GRAPHITE = (.084,.107,.136,1.)
RUBBER = (.039,.056,.070,1.)
PANEL = (.26,.335,.39,1.)
LIGHT = (.46,.55,.60,1.)
METAL = (.525,.575,.60,1.)
BLUE = (.023,.17,.385,1.)
RIM = (.029,.202,.446,1.)
GREEN = (.041,.38,.165,1.)


def shell(spec, body, name, xy, dims, radius, profile, rgba, mass=0., **contact):
    """Closed triangulated surface following (inset, height, normal angle)."""
    w,h = dims
    vertices, normals, faces = [],[],[]
    divisions = 6
    count = 4*(divisions+1)
    for j,(inset,height,angle) in enumerate(profile):
        r = min(max(.14,radius-inset),min(w,h)/2-inset-.01)
        if r <= 0:
            raise ValueError(f"Invalid edge profile for {name}")
        c,s = np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))
        for corner,(u,v) in enumerate(((1,1),(-1,1),(-1,-1),(1,-1))):
            for f in range(divisions+1):
                theta = (corner+f/divisions)*np.pi/2
                x,y = np.cos(theta),np.sin(theta)
                vertices.append([u*(w/2-inset-r)+r*x,v*(h/2-inset-r)+r*y,height])
                normals.append([c*x,c*y,s])
        if j:
            for i in range(count):
                a = (j-1)*count+i
                b = (j-1)*count+(i+1)%count
                faces.extend(((a,b,a+count),(b,b+count,a+count)))
    for top in [False,True]:
        k = (len(profile)-1)*count if top else 0
        center = len(vertices)
        vertices.append([0.,0.,profile[-1 if top else 0][1]])
        normals.append([0.,0.,1. if top else -1.])
        for i in range(count):
            a,b = k+i,k+(i+1)%count
            faces.append((center,a,b) if top else (center,b,a))
    triangles = np.asarray(faces,dtype=int).ravel()
    spec.add_mesh(name=name+"_mesh", uservert=(np.asarray(vertices)*.001).ravel(),
                  usernormal=np.asarray(normals).ravel(),userface=triangles,userfacenormal=triangles,
                  inertia=mj.mjtMeshInertia.mjMESH_INERTIA_CONVEX)
    return body.add_geom(name=name,type=mj.mjtGeom.mjGEOM_MESH,meshname=name+"_mesh",
                         pos=[xy[0]*.001,xy[1]*.001,0],rgba=rgba,mass=mass,
                         contype=int(mass>0),conaffinity=int(mass>0),**contact)


def rounded(spec, body, name, xy, wh, z, radius, bevel, color, mass=0., **options):
    lo,hi = z
    b = min((hi-lo)*.42,bevel)
    rings = [(b,lo,-90),(.29*b,lo+.29*b,-45),(0,lo+b,0),
             (0,hi-b,0),(.29*b,hi-.29*b,45),(b,hi,90)]
    return shell(spec,body,name,xy,wh,radius,rings,color,mass,**options)


def build(spec, box):
    lid,bolt,tote = map(spec.body,("lid","bolt","tote"))
    for name in ("cover","lid_tab","lid_tab_foot","lock_push","keeper","lock_sleeve","lock_tongue",
                 "lid_flute_0","lid_flute_1","lid_flute_2","channel_-1","channel_1"):
        spec.delete(spec.geom(name))
    def form(body,*args,**kwargs):
        return rounded(spec,body,*args,**kwargs)
    # The left cover runs above the stationary panel. Keeping the two layers
    # distinct leaves 2 mm vertical clearance throughout the stroke.
    for moving,x,name in ((True,-44,"cover"),(False,46,"fixed_deck")):
        dz = 0. if moving else -8.
        rings = [(1.,124.,-90),(.32,124.3,-44),(0.,125.,0),
                 (0.,128.45,0),(.32,129.4,40),(1.15,130.,90),
                 (4.85,130.,90),(5.6,129.64,139),(6.6,128.76,135),(7.4,128.5,90)]
        member = lid if moving else tote
        shell(spec,member,name,(x,0),(88 if moving else 92,110),5.5,
              [(a,z+dz,b) for a,z,b in rings],PANEL,.012 if moving else .006)
        for j,xx in enumerate(([-74,-66,-58] if moving else [52,60,68])):
            form(member,name+"_stiffener_"+str(j),(xx,0),(3.2,81),(128.35+dz,129.8+dz),
                 1.58,.55,PANEL)
    # Captive tracks, end stops and a recessed perimeter gasket.
    for sign in (-1,1):
        form(tote,"channel_"+str(sign),(0,sign*60),(198,8),(118,132.8),3.,1.3,BLUE,.001)
        form(tote,"runner_"+str(sign),(0,sign*56.6),(183,1.7),(129.6,131.3),.8,.35,GRAPHITE)
        form(tote,"end_"+str(sign),(sign*94.3,0),(10.6,112),(117.5,131.7),3.6,1.2,BLUE,.001)
        for x in (-92,92):
            tote.add_geom(name=f"cap_{x}_{sign}",type=mj.mjtGeom.mjGEOM_CYLINDER,
                          pos=[x*.001,sign*.060,.1329],size=[.0023,.0003,0.],
                          rgba=METAL,contype=0,conaffinity=0,mass=0.)
            box(tote,f"drive_{x}_{sign}",[x*.001,sign*.060,.13323],[.0013,.00032,.00006],
                RUBBER,collision=False)
    # Short bridge with radiused ends and a grip surface. Only the broad
    # working faces can be pushed, and the gap beneath the bridge stays open.
    form(lid,"lid_tab_foot",(-30,13),(27,46),(128.4,131.6),5.,1.4,GRAPHITE,.001)
    for j,y in enumerate((-1,27)):
        form(lid,"tab_post_"+str(j),(-30,y),(15,10),(131.5,146.),3.5,1.25,HONEY,.0008)
    form(lid,"lid_tab",(-30,13),(20,39),(143.,155.),3.6,1.15,AMBER,.0044,
         friction=[.6,.002,.0001],solref=[.006,1.])
    for j,xx in enumerate((-34,-30,-26)):
        form(lid,"grip_"+str(j),(xx,13),(1.3,27),(154.85,155.42),.62,.22,HONEY)
    # A metal keeper meets the actual tongue. The dark guide is fixed at
    # the front edge of the tote, clear of the moving lid.
    form(lid,"keeper",(-6,-23),(12,16),(128.45,141.),2.4,.6,METAL,.002)
    form(lid,"keeper_insert",(-6,-23),(5,10),(140.96,141.35),1.5,.15,GRAPHITE)
    form(tote,"lock_sleeve",(11,-49.5),(21,31),(130.9,134.),2.6,.75,GRAPHITE,.001)
    form(bolt,"lock_tongue",(11,-56),(10,26),(134.2,138.4),1.4,.42,METAL,.002)
    form(bolt,"lock_push",(11,-51),(18,16),(136.,154.),2.75,.88,GREEN,.006,solref=[.006,1.])
    for j,yy in enumerate((-54,-51,-48)):
        form(bolt,"lock_rib_"+str(j),(11,yy),(12,1.2),(153.9,154.32),.58,.17,(.022,.28,.105,1.))
    for g in tote.geoms:
        if abs(g.pos[0])>.119 and g.pos[2]>.115:
            g.rgba = AMBER
    # Front and rear reinforcement bands and a moulded label recess.
    for sign in (-1,1):
        for j,z in enumerate([9.,112.,122.]):
            form(tote,f"moulding_{j}_{sign}",(0,sign*69.7),(207,4),(z-1.7,z+1.7),1.85,.72,RIM)
        for j,x in enumerate([-99.,-90.,-58.,58.,90.,99.]):
            form(tote,f"rib_{j}_{sign}",(x,sign*69.75),(3.,3.3),(9.4,111.8),1.35,.55,BLUE)
    box(tote,"card_holder",[0.,-.07085,.076],[.043,.0009,.019],(.022,.096,.24,1.),collision=False)
    box(tote,"card",[0.,-.07181,.076],[.040,.0002,.016],(.79,.815,.8,1.),collision=False)
    for j,x in enumerate(range(-32,15,2)):
        w = (.24,.48,.7,.39,.6,.42,.3)[j%7]
        box(tote,"card_line_"+str(j),[x*.001,-.0721,.076],[w*.001,.00015,.009],
            GRAPHITE,collision=False)
    for j in range(3):
        box(tote,"card_code_"+str(j),[.025,-.0721,.082-j*.005],[.006,.00015,.0008],
            GRAPHITE,collision=False)

