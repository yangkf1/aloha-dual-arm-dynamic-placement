"""Resolve the physical scene independently of experimental controller settings."""

from dataclasses import dataclass, replace

from improvements.reference import Policy
from improvements.simulation.reference import Clip, manifest, replay
from renewed import Scenario

OBSTACLE_MODES = {"ignore": (False, False), "wait": (True, False), "detour": (True, True)}


@dataclass(frozen=True)
class Experiment:
    clip: Clip
    scene: Scenario
    policy: Policy
    use_obstacles: bool

    @property
    def stage(self):
        return int(self.clip.stage[:2])


def experiment_for(clip):
    stage = int(clip.stage[:2])
    original = replay.scenario_for(clip)
    use_obstacles, detour = OBSTACLE_MODES.get(clip.mode, (True, original.route_limit != "direct"))
    policy = Policy(
        trim=original.trim, grip=original.grip, freeze_target=original.freeze_target,
        recover_vision=clip.mode != "no_vision_recovery", detour=detour,
        fixed_approach=clip.mode == "locked", elevated_carry=original.route_limit == "elevated",
        low_clearance=original.route_limit == "limited_height", flight_guard=stage >= 13,
    )
    dropout = "tote_transient" if stage == 5 and clip.scene in ("combined", "dropout") else original.dropout
    scene = replace(original, dropout=dropout, trim=True, grip="adaptive", route_limit="", freeze_target=False)
    return Experiment(clip, scene, policy, use_obstacles)


def experiments():
    return [experiment_for(clip) for clip in manifest() if 3 <= int(clip.stage[:2]) <= 17]
