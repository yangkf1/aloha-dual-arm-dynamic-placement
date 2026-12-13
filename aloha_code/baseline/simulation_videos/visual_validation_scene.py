"""Environment-only motion for the independent RGB-D validation trials."""

import numpy as np

from renewed import Environment, YELLOW_VERTICAL_PHASES, ball_position


class VariableClock:
    """Integrate a seeded speed sequence with smooth changes and reversals."""

    def __init__(self, random, speeds, intervals, initial=0.):
        self.random, self.speeds, self.intervals = random, speeds, intervals
        self.time, self.distance = 0., initial
        self.velocity = float(random.uniform(*speeds))
        self.end = 0.
        self.next_velocity = self.velocity

    def at(self, time):
        while time >= self.end:
            self.distance += .5 * (self.velocity + self.next_velocity) * (self.end - self.time)
            self.velocity, self.time = self.next_velocity, self.end
            self.end += self.random.uniform(*self.intervals)
            self.next_velocity = float(self.random.uniform(*self.speeds))
        elapsed = time - self.time
        return self.distance + elapsed * (self.velocity + .5 * elapsed * (self.next_velocity - self.velocity)
                                          / (self.end - self.time))


class FastReceiverEnvironment(Environment):
    """Reproduce the fast-travel and slow docking phases of stage fourteen."""

    def step(self, data, *, initialize=False):
        super().step(data, initialize=initialize)
        time = float(data.time)
        angle = 2 * np.pi * .16 * time + self.tray_phase
        pose = self.rapid_receiver(time, angle)
        data.ctrl[self.tray_controls] = pose
        if initialize:
            data.qpos[self.tray_qpos] = pose


class ValidationEnvironment(Environment):
    """Vary input trajectories without sending their parameters to the controller."""

    def __init__(self, model, clip, scenario, specs):
        super().__init__(model, clip, scenario, specs)
        random = np.random.default_rng(np.random.SeedSequence([clip.seed, clip.trial, 1187]))
        self.xy = [VariableClock(random, (0.68, 1.25), (.55, 1.4)) for _ in specs]
        self.vertical = VariableClock(random, (.65, 1.20), (.8, 1.7))
        self.receiver = VariableClock(random, (-.028, .032), (1.2, 3.2), random.uniform(-.065, .065))
        self.receiver_y = float(random.uniform(-.014, .014))
        self.receiver_yaw = float(random.uniform(13., 27.))
        self.reverse = [random.choice((-1., 1.)) for _ in specs]
        self.receiver_turn = float(random.uniform(0, 2 * np.pi))
        self.yellow_phase = YELLOW_VERTICAL_PHASES[clip.yellow_start]

    def step(self, data, *, initialize=False):
        now = float(data.time)
        position = .075 - abs((self.receiver.at(now) + .075) % .300 - .150)
        pose = [position, self.receiver_y + .009 * np.sin(.29 * now + self.receiver_turn),
                np.deg2rad(self.receiver_yaw + 2.1 * np.sin(.48 * now + self.receiver_turn))]
        data.ctrl[self.tray_controls] = pose
        if initialize:
            data.qpos[self.tray_qpos] = pose
        for i, (spec, mocap) in enumerate(self.obstacles):
            horizontal = self.reverse[i] * self.xy[i].at(now)
            phase = self.wave_phases[i]
            x, y, _ = ball_position(spec, horizontal, phase)
            z = spec.z
            if spec.amplitude_z:
                z += spec.amplitude_z * np.sin(2 * np.pi * spec.frequency_z * self.vertical.at(now) + self.yellow_phase)
            data.mocap_pos[mocap] = (x, y, z)
