"""Mechanism, design, policy-boundary and treatment-timing checks."""
from dataclasses import asdict
import unittest
import numpy as np
from pathlib import Path
from types import SimpleNamespace
from .suite import ROBUST, HOLDOUT, EVAL, DEMO, Group
from packing_v1.bridge import Kinematics, RGBDFrame, MotorFrame
from packing_v1.scene import Cell, clip_for, sample
from packing_v1.kinematics import TopIK
from packing_v1.study import Study, Interventions
from packing_v1.transfer import PackedLive
from packing_v1.run import motors
from improvements.reference import OBSTACLE_COLORS
from improvements.controller.tracking import MotionTrack
import mujoco as mj


class StudyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cell=Cell(clip_for(508002,2),TopIK(Kinematics()),flat=True,bench=True,alloy=True)
        cls.groups={g.label:g for g in ROBUST}

    def test_matching(self):
        self.assertEqual([EVAL.task('.',i)[1] for i in EVAL.indices()], list(range(508001,508011)))
        self.assertEqual(DEMO.task('.',2)[1],507002)
        self.assertEqual(len(self.groups),len(ROBUST))
        for g in ROBUST:
            self.assertEqual([(g.task('.',i)[1],i) for i in g.indices()],[(508000+i,i) for i in range(1,11)])
        base=[g.task('.',1)[1] for g in HOLDOUT]
        self.assertEqual(base,[526401,526401])
        self.assertTrue(set(base).isdisjoint(range(508001,508011)))

    def test_intervention_scope(self):
        ref=self.cell.experiment.policy
        changes={"ignore":"detour","wait":"detour","freeze":"freeze_target","box_stop":"recover_vision",
                 "both_stop":"recover_vision","no_trim":"trim"}
        for label,g in self.groups.items():
            other=g.config().policy(ref)
            delta={key for key,val in asdict(ref).items() if val!=getattr(other,key)}
            self.assertEqual(delta,{changes[label]} if label in changes else set())
        for x,y in (("both","both_stop"),("box_mask","box_stop"),("ignore","wait"),("push","no_trim")):
            def environment(key):
                return {k:v for k,v in asdict(self.groups[key]).items() if k not in ("label","profile")}
            self.assertEqual(environment(x),environment(y))

    def test_force_is_physical_and_bounded(self):
        c=self.cell
        data=mj.MjData(c.model)
        lab=Interventions(c,Study(push_n=35.))
        for k in range(800):
            data.time=k*.002
            lab.physics(data,data.time)
            self.assertEqual(data.xfrc_applied[lab.tote,1], 35. if 460<=k<525 else 0.)
        self.assertEqual(len(lab.applied),65)
        self.assertAlmostEqual(len(lab.applied)*lab.dt*lab.force,4.55)
        self.assertEqual(np.count_nonzero(data.xfrc_applied),0)
        self.assertTrue(lab.mask(.86))
        self.assertFalse(lab.mask(1.31))

    def test_lag_only_affects_right_arm(self):
        lab=Interventions(self.cell,Study(right_delay=.18))
        for t in (1.0,1.168,1.18):
            target=np.ones(12)
            q,servo=lab.driver(target,2*target,SimpleNamespace(position=np.zeros(12),time_s=t),"Move to pregrasp")
            np.testing.assert_allclose(q[:6],1.)
            np.testing.assert_allclose(servo[:6],2.)
            np.testing.assert_allclose(q[6:],float(t>=1.18))
            np.testing.assert_allclose(servo[6:],2.*float(t>=1.18))
            np.testing.assert_allclose(target,1.)

    def test_disconnection_only_in_ignore(self):
        for profile in ("ignore","wait","full"):
            st=Study(profile=profile)
            live=PackedLive(motors(self.cell,0.),(),st.policy(self.cell.experiment.policy),
                            flat=True,bench=True,alloy=True,tilt=np.deg2rad(16.))
            try:
                st.connect(live)
                self.assertIs(live.controller.tracks["tray"],live.tracks["tray"])
                for key in OBSTACLE_COLORS:
                    self.assertEqual(live.controller.tracks[key] is live.tracks[key],profile!="ignore")
                self.assertEqual(live.controller.policy.detour,profile=="full")
                with self.assertRaises(TypeError):
                    live.command({"box":self.cell.data.body("tote").xpos})
            finally:
                live.close()

    def test_actual_features_and_bounds(self):
        vals=[]
        for i in range(1,101):
            case=clip_for(526400+i,i)
            p=sample(case,front_station=True)
            self.assertEqual(sample(case,front_station=True),p)
            self.assertTrue(-.015<=p["pick_x_m"]<=.015)
            self.assertTrue(-.215<=p["pick_y_m"]<=-.191)
            self.assertLessEqual(abs(p["pick_yaw_deg"]),5.6)
            self.assertLessEqual(abs(p["part_x_m"]+.280),.019)
            self.assertLessEqual(abs(p["part_y_m"]+.262),.015)
            self.assertLessEqual(abs(p["part_yaw_rad"]),.19)
            t,d,f=Study(random_faults=True).pulse(p)
            self.assertTrue(.9<=t<=1.6 and .15<=d<=.2 and 30<=abs(f)<=42)
            t,d=Study(random_faults=True).blackout(p)
            self.assertTrue(.65<=t<=1.35 and .25<=d<=.65)
            vals.append((p["pick_x_m"],p["part_y_m"],np.sign(f)))
        self.assertTrue((np.ptp(vals,axis=0)>0).all())

    def test_two_six_joint_arms_and_passive_load(self):
        c=self.cell
        self.assertEqual(len(c.robot.arms),2)
        left,right=c.robot.arms
        self.assertEqual([len(arm.qpos) for arm in c.robot.arms],[6,6])
        np.testing.assert_allclose(left.lower,right.lower)
        np.testing.assert_allclose(left.upper,right.upper)
        np.testing.assert_allclose(c.kp[:6],c.kp[6:])
        self.assertEqual(int(c.model.joint("part_free").type[0]),int(mj.mjtJoint.mjJNT_FREE))
        self.assertAlmostEqual(c.model.body("part").mass[0],.074)
        self.assertEqual(c.model.nu,15)
        for j in ("part_free","tote_free","lock_slide","lid_slide"):
            self.assertNotIn(c.model.joint(j).id,c.model.actuator_trnid[:,0])

    def test_depth_does_not_require_known_tip_radius(self):
        from improvements.reference import Observer
        centre=np.array([.023,-.016,.2])
        a=np.linspace(0,2*np.pi,61)
        u,v=np.meshgrid(a,a[:16])
        surface=np.stack((np.sin(v)*np.cos(u),np.sin(v)*np.sin(u),np.cos(v)),axis=-1).reshape(-1,3)
        for r in (.012,.017,.023,.034):
            ball=Observer.sphere(centre+surface*r)
            np.testing.assert_allclose(ball.center,centre,atol=1.e-7)
            self.assertAlmostEqual(ball.radius,r)
        self.assertIsNone(Observer.sphere(surface[:12]))

    def test_wrist_is_separate_and_limit_logged(self):
        from .wrist import WristGroup,angle_at
        a=WristGroup('wrist10')
        self.assertEqual(a.task('.',1)[18],22.)
        self.assertEqual(a.config().peak_deg,22.)
        self.assertEqual(EVAL.task('.',1)[18],16.)
        for x in (-.08,0.,.08):
            for y in (-.3,0.,.3):
                for z in (.02,.10,.25,.40):
                    a=angle_at(x,y,z,np.deg2rad(22.))
                    self.assertTrue(0.<=np.rad2deg(a)<=22.00001)
                    if z<=.10:self.assertEqual(a,0.)
        self.assertAlmostEqual(np.rad2deg(angle_at(.08,0.,.32,np.deg2rad(22.))),22.)
        self.assertAlmostEqual(np.rad2deg(angle_at(0.,0.,.32,np.deg2rad(22.))),16.)

    def test_unique_trial_catalog(self):
        from .catalog import groups
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            self.assertEqual(sum(len(indices) for _,_,indices in groups(root)),174)
            for g in ("wrist10","new_wrist","load"):
                (root/g).mkdir()
            for filename in ("load/pairs.json","force_results.json"):
                (root/filename).write_text("[]")
            paths=[(key,i) for _,key,indices in groups(root) for i in indices]
            self.assertEqual(len(paths),262)
            self.assertEqual(len(set(paths)),len(paths))
            self.assertEqual(sum(n.startswith("force_") for n,_ in paths),60)

