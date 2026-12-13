"""Regression checks for the open frame, Carry-Lab geometry and depth fitting."""
from pathlib import Path
import unittest
from zipfile import ZipFile
from xml.etree import ElementTree
import numpy as np
import mujoco as mj

from .bridge import Kinematics, PROJECT, replay
from .kinematics import TopIK
from .scene import Cell, CAMERAS, clip_for
from .run import draw_views
from .alloy_rack import CARRY_LAB
from .rack_vision import localize, measure_rack, measure_back_face


class AlloyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kin=TopIK(Kinematics())

    def setUp(self):
        self.cell=Cell(clip_for(507002,2),self.kin,flat=True,bench=True,alloy=True)
        self.m=self.cell.model
        self.d=self.cell.data
        self.opt=mj.MjvOption()
        self.opt.sitegroup[:]=0

    def test_four_solids_match_transfer_archive(self):
        archive=PROJECT/"ALOHA-Transfer.zip"
        source=CARRY_LAB.read_bytes()
        if archive.is_file():
            with ZipFile(archive) as z:
                self.assertEqual(source,z.read("Carry-Lab/scene.xml"))
        xml=ElementTree.fromstring(source)
        raw=xml.find(".//worldbody/body[@name='rack']")
        paint=xml.find(".//default[@class='rack']/geom")
        for name,g in zip(("shelf","back_guide","left_guide","right_guide"),raw.findall("geom"),strict=True):
            actual=self.m.geom(name)
            self.assertEqual(actual.bodyid[0],self.m.body("rack").id)
            self.assertEqual(actual.type[0],mj.mjtGeom.mjGEOM_BOX)
            for key in ("pos","size","rgba","friction"):
                expected=np.fromstring(g.get(key,paint.get(key)),sep=" ")
                np.testing.assert_allclose(getattr(actual,key),expected,atol=1e-7)
        self.assertLess(mj.mj_name2id(self.m,mj.mjtObj.mjOBJ_GEOM,"front_guide"),0)
        np.testing.assert_allclose(self.d.body("rack").xmat,np.eye(3).ravel(),atol=1e-10)

    def test_rails_no_uprights_and_early_motion(self):
        m,d=self.m,self.d
        frame=[i for i in range(m.ngeom) if m.geom(i).name.startswith("aloha_frame_")]
        self.assertEqual(len(frame),12)
        for i in frame:
            mesh=m.geom_dataid[i]
            adr=m.mesh_vertadr[mesh]
            v=m.mesh_vert[adr:adr+m.mesh_vertnum[mesh]]@d.geom_xmat[i].reshape(3,3).T+d.geom_xpos[i]
            self.assertLess(np.max(v[:,2]),.060)
        self.assertEqual(m.body("rack").jntnum[0],1)
        axle=m.joint("receiver_x")
        self.assertEqual(axle.type[0],mj.mjtJoint.mjJNT_SLIDE)
        np.testing.assert_allclose(axle.axis,[1.,0.,0.])
        for sign in [-1,1]:
            name=f"guide_bar_{sign}"
            self.assertAlmostEqual(m.geom(name).size[0],.610)
            np.testing.assert_allclose(d.geom(name).xmat.reshape(3,3)[:,0],axle.axis)
            self.assertEqual(d.geom(name).xpos[0],0.)
        # Waiting for the grasp command must not move the receiver.
        start=d.body("rack").xpos.copy()
        for _ in range(160):
            self.cell.packing_step(d.qpos[self.cell.qpos].copy(),np.full(2,.012))
        np.testing.assert_allclose(d.body("rack").xpos,start,atol=1.e-8)

    def test_image_only_depth_localization(self):
        m,d,opt=self.m,self.d,self.opt
        with mj.Renderer(m,height=replay.HEIGHT,width=replay.WIDTH) as renderer:
            cal=replay.calibrate(renderer,m,d,opt,CAMERAS)
            for loaded in (False,True):
                errors=[]
                for x in np.linspace(-.074,.074,75):
                    d.joint("receiver_x").qpos[0]=x
                    if loaded:
                        # Independent static test configuration, never applied to a live trial.
                        d.joint("tote_free").qpos[:]=[x,.21,.068,1.,0.,0.,0.]
                    mj.mj_forward(m,d)
                    views=draw_views(renderer,self.cell,opt,CAMERAS,0.).views
                    # A zero RGB image must not affect depth localization.
                    depth_only=[(np.zeros_like(rgb),depth) for rgb,depth in views]
                    measured=localize(depth_only,cal)
                    self.assertIsNotNone(measured,(loaded,x))
                    errors.append(measured.center-[x,.21,.064])
                    self.assertLess(abs(measured.guide_top-.106),.002)
                err=np.max(np.abs(errors),axis=0)
                self.assertLess(np.max(err),.001)
                print("loaded",loaded,"positions",len(errors),"max XYZ error mm",np.round(err*1000,4))
            none=[(rgb,np.full_like(z,np.inf)) for rgb,z in views]
            self.assertIsNone(localize(none,cal))
            self.assertIsNone(measure_rack(none[0][1],cal[0]))
            self.assertIsNone(measure_back_face(none[2][1],cal[2]))
            self.assertIsNotNone(localize([none[0],none[1],views[2]],cal))
            self.assertIsNotNone(localize([views[0],none[1],none[2]],cal))


if __name__=="__main__":
    unittest.main()

