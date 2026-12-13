"""Small independent checks for the A mechanism, observer and crossing rule."""
import unittest
from .bridge import Kinematics, MotorFrame, RGBDFrame, replay
from .scene import CAMERAS, PACK_CAMERA, Cell, SLIDE, clip_for
from .kinematics import TopIK
from .vision import PackVision
from .flat_vision import FlatObserver
from .crossing import RailCrossing
from .flat import STROKE
from improvements.reference import Measurement
import numpy as np
import mujoco as mj


class SlidingToteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ik = TopIK(Kinematics())

    def setUp(self):
        self.cell = Cell(clip_for(505801,1), self.ik, flat=True)
        self.m,self.d = self.cell.model,self.cell.data
        self.home = self.d.qpos[self.cell.qpos].copy()

    def step(self):
        self.cell.packing_step(self.home,np.full(2,.012))

    def test_single_axis_and_passive_parts(self):
        m,d = self.m,self.d
        self.assertEqual(m.body("rack").jntnum.item(),1)
        self.assertEqual(m.joint("receiver_x").type.item(),mj.mjtJoint.mjJNT_SLIDE)
        np.testing.assert_allclose(m.joint("receiver_x").axis,[1.,0.,0.])
        for name in ("lid_slide","lock_slide","part_free","tote_free"):
            joint = m.joint(name).id
            self.assertNotIn(joint,m.actuator_trnid[:,0])
        self.assertLess(m.body("lid").mocapid.item(),0)
        self.assertLess(m.body("part").mocapid.item(),0)
        self.assertEqual(m.joint("part_free").type.item(),mj.mjtJoint.mjJNT_FREE)
        for name in ("finger_lip","ear_connector"):
            self.assertEqual(mj.mj_name2id(m,mj.mjtObj.mjOBJ_GEOM,name),-1)
        start = d.body("rack").xpos.copy()
        for _ in range(120):
            self.step()
        np.testing.assert_allclose(d.body("rack").xpos,start,atol=1.e-8)
        self.cell.env.start(d.time)
        for _ in range(800):
            self.step()
        self.assertGreater(abs(d.body("rack").xpos[0]-start[0]),.004)
        np.testing.assert_allclose(d.body("rack").xpos[1:],start[1:],atol=1.e-8)
        np.testing.assert_allclose(d.body("rack").xmat,np.eye(3).ravel(),atol=1.e-8)

    def opening_under_load(self,stroke):
        # Bench fixture only. No applied force or forced stroke in a trial.
        m,d = self.m,self.d
        d.joint("lock_slide").qpos[:]=stroke
        mj.mj_forward(m,d)
        index = m.joint("lid_slide").dofadr.item()
        caught = False
        for i in range(300):
            if i==50:
                d.qfrc_applied[index]=.80
            self.step()
            for contact in d.contact:
                if {m.geom(g).name for g in contact.geom}=={"keeper","lock_tongue"}:
                    caught = True
        return float(d.joint("lid_slide").qpos[0]),caught

    def test_lid_free_before_lock(self):
        slide,caught = self.opening_under_load(0.)
        self.assertGreater(slide,SLIDE-.001)
        self.assertFalse(caught)

    def test_original_scene_motion(self):
        """Compare against an independent, unmodified stage-17 environment."""
        clip=self.cell.clip
        scene=self.cell.experiment.scene
        setup=replay.sample_trial(clip.seed,clip.trial)
        raw=replay.scenario_obstacles(scene)
        original=replay.model_for(setup["payload_x_m"],.074,raw,clear_view=True)
        robot=replay.TrafficRobot(original,setup,tuple(s.name for s in raw))
        z=max(robot.data.site_xpos[a.site,2] for a in robot.arms)
        specs=replay.expanded_obstacles(raw,z)
        reference=replay.ValidationEnvironment(original,clip,scene,specs)
        self.assertEqual(tuple(self.cell.specs),tuple(specs))
        self.assertTrue(self.cell.original_balls)
        self.assertEqual(mj.mj_name2id(self.m,mj.mjtObj.mjOBJ_GEOM,"cart_c_shaft"),-1)
        path=[]
        for i in range(2001):
            t=i*.02
            robot.data.time=self.d.time=t
            if i==550:
                self.cell.env.start(t)
            reference.step(robot.data,initialize=i==0)
            self.cell.env.step(self.d,initialize=i==0)
            path.append(self.d.mocap_pos.copy())
            np.testing.assert_allclose(self.d.mocap_pos,robot.data.mocap_pos,atol=1.e-10)
        travel=np.ptp(path,axis=0)
        self.assertGreater(travel[0,1],.071)
        self.assertGreater(travel[1,1],.059)
        self.assertGreater(travel[2,1],.025)
        self.assertGreater(travel[2,2],.345)

    def test_mechanical_lock(self):
        slide,caught = self.opening_under_load(STROKE-.0014)
        self.assertLess(slide,.003)
        self.assertTrue(caught)

    def test_bench_uses_unmodified_tip_paths(self):
        from .bench import TIP_MM
        mounted=Cell(self.cell.clip,self.ik,flat=True,bench=True)
        model,data=mounted.model,mounted.data
        for name in self.cell.names:
            head="suspended_ball" if name=="cart" else "suspended_ball_"+name
            self.assertAlmostEqual(1000*model.geom(head).size[0],TIP_MM[name])
            self.assertEqual(model.geom(name+"_shaft").contype[0],1)
        self.assertEqual(model.geom("bridge_reach").contype[0],1)
        for t in np.linspace(0.,40.,801):
            data.time=self.d.time=t
            self.cell.env.step(self.d)
            mounted.env.step(data)
            for n in self.cell.names:
                actual=data.mocap_pos[model.body(n).mocapid.item()]
                expected=self.d.mocap_pos[self.m.body(n).mocapid.item()]
                np.testing.assert_allclose(actual,expected,atol=1.e-10,rtol=0.)
            np.testing.assert_allclose(data.mocap_pos[model.body("ram_bushing").mocapid.item(),:2],
                                       data.mocap_pos[model.body("cart_c").mocapid.item(),:2])

    def test_bench_checks_post_even_if_ball_is_clear(self):
        from .bench_queries import support_gap
        from types import SimpleNamespace
        ctl=SimpleNamespace(dimensions=np.array([.210,.140,.148]),
                            handles=np.array([[-.139,0.,.125],[.139,0.,.125]]),
                            measured_radii={"yellow":.016})
        high=[("yellow",np.array([0.,0.,.361]),.016)]
        self.assertLess(support_gap(ctl,high,np.array([0.,0.,.12,0.])),0.)
        self.assertGreater(support_gap(ctl,high,np.array([0.,.22,.12,0.])),.10)

    def test_bench_high_grasp_preserves_contact_centres(self):
        from .bench_queries import BenchKinematics
        from .kinematics import rz
        robot=BenchKinematics(np.deg2rad(16.),{})
        handles=np.array([[-.139,0.,.125],[.139,0.,.125]])
        for height in (.03,.12,.21,.25,.29):
            for y in np.linspace(-.105,.105,15):
                pose=np.array([.007,y,height,.024])
                joints=robot.solve(pose,handles)
                self.assertIsNotNone(joints)
                robot.set_joints(joints,np.full(4,.012))
                np.testing.assert_allclose(robot.tool_centers(),pose[:3]+handles @ rz(pose[3]).T,atol=1.e-6)
                self.assertGreater(min(abs(joints[[4,10]])),.18)

    def test_perception_and_no_image(self):
        m,d = self.m,self.d
        for _ in range(120):
            self.step()
        opt = mj.MjvOption()
        opt.sitegroup[:] = 0
        with mj.Renderer(m,height=replay.HEIGHT,width=replay.WIDTH) as renderer:
            pack = PackVision(replay.calibrate(renderer,m,d,opt,(PACK_CAMERA,))[0],flat=True)
            live = FlatObserver(replay.calibrate(renderer,m,d,opt,CAMERAS))
            for lid,bolt in [(0.,0.),(SLIDE,0.),(0.,STROKE)]:
                # Set known fixtures before measuring each independent still.
                d.joint("lid_slide").qpos[:]=lid
                d.joint("lock_slide").qpos[:]=bolt
                mj.mj_forward(m,d)
                im = tuple(replay.render_views(renderer,d,opt,(PACK_CAMERA,)))
                s = pack.measure(RGBDFrame(0.,im))
                np.testing.assert_allclose(s.tote.p,d.body("tote").xpos,atol=.0015)
                np.testing.assert_allclose(s.supply.p,d.body("part").xpos,atol=.0015)
                self.assertAlmostEqual(s.slide,lid,delta=.0015)
                self.assertAlmostEqual(s.bolt,bolt,delta=.0015)
            views = tuple(replay.render_views(renderer,d,opt,CAMERAS))
            estimate = live.cover(views[0])
            np.testing.assert_allclose(estimate.center,d.body("tote").xpos-[0.,0.,.004],atol=.002)
            empty = tuple(np.zeros_like(a) for a in views[0])
            self.assertIsNone(live.cover(empty))
            self.assertIsNone(pack.measure(RGBDFrame(.1,(empty,))).tote)

    def test_wait_for_observed_direction(self):
        gate = RailCrossing.descending_window
        self.assertTrue(gate(.220,-.071,.208))
        self.assertFalse(gate(.220,+.071,.208))
        self.assertFalse(gate(.312,-.071,.208))
        self.assertFalse(gate(.070,-.071,.208))

    def test_pregrasp_first_tick(self):
        frame = MotorFrame(0.,self.home.copy(),np.zeros(12),np.full(4,.012),np.zeros(2))
        box = Measurement(np.array([.007,-.209,-.001]),np.array([.21,.14,.148]),.052,
                          handles=np.array([[-.139,0.,.125],[.139,0.,.125]]))
        tray = Measurement(np.array([-.053,.210,.030]),np.array([.356,.21,.016]),0.)
        controller = RailCrossing(frame,self.cell.experiment.policy)
        try:
            controller.approach(.36,frame,box,tray)
            self.assertEqual(controller.phase,"Move to pregrasp")
            np.testing.assert_allclose(controller.target,self.home,atol=1.e-7)
            controller.approach(.372,frame,box,tray)
            self.assertLess(np.max(abs(controller.target-self.home)),.001)
        finally:
            controller.close()


if __name__=="__main__":
    unittest.main()
