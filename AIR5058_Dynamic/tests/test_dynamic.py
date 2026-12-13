"""Numerical and physical sanity checks. No logged data needed."""
import unittest
import numpy as np
import mujoco as mj

from scene import World, Cameras, model, JOINT
from kinematics import HOME, PAD, top, fk, grasp
from vision import KalmanFilter, Image
from planner import clearance, quintic, candidates, HORIZON


class DynamicChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = model()

    def test_fk_against_mujoco(self):
        d = mj.MjData(self.m)
        for q in ([top(i,p) for i,p in enumerate(HOME)], grasp(np.array([.013,.08,.22,.02]))):
            d.qpos[JOINT] = q
            mj.mj_forward(self.m, d)
            for i,name in enumerate(("left","right")):
                site = d.site(name+"/gripper")
                center, R = fk(i,q[i])
                np.testing.assert_allclose(R,site.xmat.reshape(3,3),atol=1e-6)
                np.testing.assert_allclose(center,site.xpos+R@(PAD-[.199744,0,-.003]),atol=1e-6)

    def test_seed_and_passive_objects(self):
        a,b,c = [World(self.m,n).d for n in (123,123,124)]
        np.testing.assert_array_equal(a.qpos,b.qpos)
        for i in (17,26):
            self.assertGreater(np.linalg.norm(a.qpos[i:i+2]-c.qpos[i:i+2]),1e-5)
        self.assertEqual(self.m.nu, 2*(6+1)+1)
        self.assertFalse(set(self.m.actuator_trnid[:,0]) & {self.m.joint(n).id for n in
                         ("tote_free","part_free","lid_slide","lock_slide")})

    def test_rgbd_calibration_and_mask(self):
        d = World(self.m,507002).d
        c = Cameras(self.m)
        try:
            p = Image(*c.read(d,"pack")).packing()
            np.testing.assert_allclose(p["box"][:3],d.qpos[17:20],atol=.001)
            np.testing.assert_allclose(p["part"][:3],d.qpos[26:29],atol=.001)
            for name in ("top","rear"):
                self.assertIsNone(Image(*c.read(d,name,True)).rack())
            self.assertAlmostEqual(Image(*c.read(d,"rear")).rack()[0],d.body("rack").xpos[0],delta=.002)
            obs = {k:p for k,p,r in Image(*c.read(d,"top")).spheres()}
            np.testing.assert_allclose(obs["yellow"],d.body("cart_c").xpos,atol=.002)
        finally:
            c.close()

    def test_dropout_and_expiry(self):
        k = KalmanFilter()
        for t in np.arange(0,1.01,.04):
            k.update(t,[.024*t,0,0])
        k.update(1.40,None)
        self.assertAlmostEqual(k.at(1.40)[0],.024*1.40,delta=.0001)
        self.assertIsNone(k.at(1.60))
        self.assertTrue(np.all(np.linalg.eigvalsh(k.P) >= 0))

    def test_motion_and_clearance(self):
        u = np.array(list(quintic(1.)))
        self.assertTrue(np.all(np.diff(u)>0))
        self.assertAlmostEqual(u[-1],1.)
        path = np.zeros((3,4))
        probe = [(np.zeros((3,3)),np.full(3,.02))]
        self.assertLess(clearance(path,probe),0.)
        path[:,2] = .10
        self.assertGreater(clearance(path,probe),0.)

    def test_bounded_probe_motion(self):
        worlds = [World(self.m, 1234) for _ in range(2)]
        for a,b in zip(worlds[0].probes, worlds[1].probes):
            t = np.arange(0.,40.,.01)
            path = np.array([a.position(now) for now in t])
            np.testing.assert_array_equal(path, [b.position(now) for now in t])
            self.assertTrue(np.all(abs(path-a.center) <= a.travel + 1.e-8))
            velocity = np.diff(path,axis=0)/.01
            self.assertLessEqual(np.linalg.norm(velocity,axis=1).max(),a.speed)
            self.assertGreater(np.count_nonzero(np.linalg.norm(velocity,axis=1)==0),10)
            self.assertTrue(np.all(velocity[:,a.travel>0].min(0)<0))
            self.assertTrue(np.all(velocity[:,a.travel>0].max(0)>0))

    def test_probe_position_changes_lateral_candidates(self):
        def routes(x):
            return candidates({"purple":(np.tile([x,.02,.148],(len(HORIZON),1)),np.full(3,.018)),
                               "yellow":(np.tile([.19,.03,.30],(len(HORIZON),1)),np.full(3,.016))},0.)
        a,b = routes(-.03), routes(.03)
        self.assertLess(a["left"][0],b["left"][0])
        self.assertGreater(b["right"][0],a["right"][0])
        self.assertGreater(b["right"][0],.05)


if __name__ == "__main__":
    unittest.main()
