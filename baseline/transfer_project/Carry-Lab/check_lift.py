"""Isolated physical grasp and lift test, initialized at the solved grasp pose."""

import argparse
import time
from contextlib import nullcontext

import mujoco as mj
import numpy as np

from check_workspace import ARMS, ROOT, Arm


def finger_contacts(model, data, arm, side):
    bar = model.geom(f"{side}_handle_bar").id
    pads = set()
    for contact in data.contact:
        first, second = contact.geom
        if contact.dist > 0 or bar not in (first, second):
            continue
        pads.add(second if first == bar else first)
    return all(pads.intersection(arm.pad_ids[start:start + 2]) for start in (0, 2))


def prepare():
    model = mj.MjModel.from_xml_path(str(ROOT / "scene.xml"))
    data = mj.MjData(model)
    mj.mj_resetDataKeyframe(model, data, 0)
    mj.mj_forward(model, data)
    arms = [Arm(model, data, side) for side in ARMS]
    for arm in arms:
        data.qpos[arm.fingers] = 0.025
    for side, arm in zip(ARMS, arms):
        handle = data.site(f"{side}_handle").xpos.copy()
        arm.solve(model, data, handle, 0, 0, arm.sign)
        data.ctrl[arm.actuators] = data.qpos[arm.qpos]
        data.ctrl[arm.grip_actuator] = 0.008
    mj.mj_forward(model, data)
    return model, data, arms


def simulate(model, data, arms, viewer=None):
    grasp = data.ctrl.copy()
    lift = grasp.copy()
    scratch = mj.MjData(model)
    scratch.qpos[:] = data.qpos
    initial_z = data.body("tote").xpos[2]
    for side, arm in zip(ARMS, arms):
        handle = data.site(f"{side}_handle").xpos + [0, 0, 0.070]
        arm.solve(model, scratch, handle, 0, 0, arm.sign)
        lift[arm.actuators] = scratch.qpos[arm.qpos]

    left_and_right = []
    any_support = False
    floor_geom = model.geom("tote_floor").id
    table_geom = model.geom("table").id
    timestep = model.opt.timestep
    for step in range(round(3.0 / timestep)):
        if viewer is not None and not viewer.is_running():
            return False
        start = time.perf_counter()
        ratio = np.clip((data.time - 1.0) / 1.5, 0, 1)
        fraction = ratio**2 * (3 - 2 * ratio)
        target = grasp + fraction * (lift - grasp)
        with viewer.lock() if viewer is not None else nullcontext():
            for arm in arms:
                compensation = data.qfrc_bias[arm.dof] / model.actuator_gainprm[arm.actuators, 0]
                data.ctrl[arm.actuators] = target[arm.actuators] + compensation
            mj.mj_step(model, data)
        if 0.9 <= data.time < 1.0 or data.time > 2.8:
            left_and_right.append(all(
                finger_contacts(model, data, arm, side) for side, arm in zip(ARMS, arms)
            ))
        if data.time > 2.8:
            any_support |= any(
                set(contact.geom) == {floor_geom, table_geom} for contact in data.contact
            )
        if viewer is not None:
            if step % 8 == 0:
                viewer.sync()
            time.sleep(max(0, timestep - (time.perf_counter() - start)))

    height = data.body("tote").xpos[2] - initial_z
    contacts_ok = bool(left_and_right) and all(left_and_right)
    warnings_ok = all(warning.number == 0 for warning in data.warning)
    passed = height >= 0.055 and contacts_ok and not any_support and warnings_ok
    print(f"Lift height: {height * 1000:.1f} mm")
    print(f"Both pads on both handles in observation windows: {contacts_ok}")
    print(f"Table contact in final hold: {any_support}")
    print(f"Physical lift check: {'PASS' if passed else 'FAIL'}")
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--view", action="store_true", help="play the physical test in the viewer")
    args = parser.parse_args()
    model, data, arms = prepare()
    if not args.view:
        return 0 if simulate(model, data, arms) else 1

    from mujoco.viewer import launch_passive

    with launch_passive(model, data, show_left_ui=False, show_right_ui=False) as viewer:
        with viewer.lock():
            viewer.cam.lookat[:] = [0, -0.08, 0.21]
            viewer.cam.distance = 1.45
            viewer.cam.azimuth = 95
            viewer.cam.elevation = -26
        viewer.sync()
        passed = simulate(model, data, arms, viewer)
        while viewer.is_running():
            viewer.sync()
            time.sleep(0.04)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
