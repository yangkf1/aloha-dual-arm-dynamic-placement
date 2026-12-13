"""Metric measurements from RGB, depth and fixed camera calibration only."""
import cv2
import numpy as np

cv2.setNumThreads(1)
PROBES = ("purple", "red", "yellow")


class KalmanFilter:
    """Constant velocity in XYZ. Noise parameters are in m and m/s^2."""
    H = np.eye(3, 6)

    def __init__(self, sigma_p=.001, sigma_a=.35):
        self.R = np.eye(3)*sigma_p**2
        self.acc = sigma_a
        self.x = None
        self.last = -np.inf

    def update(self, t, measurement):
        if self.x is None:
            if measurement is not None:
                self.x = np.r_[measurement, np.zeros(3)]
                self.P = np.diag([self.R[0, 0]]*3 + [.1**2]*3)
                self.t = self.last = t
            return
        dt, I = t-self.t, np.eye(3)
        F = np.eye(6)
        F[:3, 3:] = dt*I
        G = np.vstack([.5*dt**2*I, dt*I])
        Q = self.acc**2 * G @ G.T
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        self.t = t
        if measurement is not None:
            H = self.H
            S = H @ self.P @ H.T + self.R
            K = np.linalg.solve(S, H @ self.P).T
            self.x += K @ (measurement - H @ self.x)
            A = np.eye(6) - K @ H
            self.P = A @ self.P @ A.T + K @ self.R @ K.T
            self.last = t

    def at(self, t, limit=.55):
        if self.x is None or t-self.last > limit:
            return None
        return np.r_[self.x[:3]+(t-self.t)*self.x[3:], self.x[3:]]


class Image:
    def __init__(self, rgb, depth, calibration):
        self.depth = depth
        self.pos, self.R, self.f = calibration
        self.h, self.s, self.v = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))

    def points(self, mask):
        v, u = np.nonzero(mask & np.isfinite(self.depth))
        h, w = self.depth.shape
        z = self.depth[v, u]
        camera = np.column_stack([(u+.5-w/2)*z/self.f, (h/2-v-.5)*z/self.f, -z])
        return self.pos + camera @ self.R.T

    def marks(self, low, high, area):
        mask = (self.h >= low) & (self.h <= high) & (self.s > 140)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype('uint8'))
        marks = []
        for i in range(1, n):
            if stats[i, -1] >= area:
                p = self.points(labels == i)
                if len(p):
                    # Mixed pixels at an occluding edge can carry the foreground
                    # depth but the paint colour. Keep the dominant surface.
                    p = p[np.abs(p[:, 2]-np.median(p[:, 2])) < .0025]
                if len(p) >= area:
                    marks.append(np.mean(p, axis=0))
        return np.array(marks)

    def box(self):
        # Register at least three turquoise rim marks to their four CAD corners.
        p = self.marks(85, 96, 6)
        if len(p) not in (3, 4):
            return None
        xy = p[:, :2]
        corners = np.sign(xy - (xy.max(0)+xy.min(0))/2)*[.079, .064]
        if len(np.unique(corners, axis=0)) != len(p):
            return None
        ex, ey, center = np.linalg.lstsq(np.c_[corners, np.ones(len(p))], p, rcond=None)[0]
        if max(abs(np.linalg.norm(ex)-1), abs(np.linalg.norm(ey)-1)) > .06:
            return None
        up = np.cross(ex, ey)
        center -= .14156*up/np.linalg.norm(up)
        return np.r_[center, np.arctan2(ex[1]-ey[0], ex[0]+ey[1])]

    def packing(self):
        box = self.box()
        obs = dict(box=box)
        white = self.points((self.s < 32) & (self.v > 205))
        part = white[(white[:, 0] < -.205) & (abs(white[:, 2]-.075) < .0015)]
        if len(part) > 90:
            xy, wh, angle = cv2.minAreaRect(part[:, :2].astype('float32'))
            yaw = np.deg2rad(angle + (90 if wh[1] > wh[0] else 0))
            obs["part"] = np.r_[xy, np.median(part[:, 2])-.02, (yaw+np.pi/2)%np.pi-np.pi/2]
        if box is not None:
            c, s = np.cos(box[3]), np.sin(box[3])
            R = np.array([[c, -s], [s, c]])
            for key, mask, axis, offset, z in (
                ("slide", (self.h >= 5) & (self.h <= 16), 0, -.059, .146),
                ("lock", (self.h >= 115) & (self.h <= 130), 1, -.085, .1283)):
                p = self.points(mask & (self.s > 125) & (self.v > 150))
                p = p[np.abs(p[:, 2] - box[2] - z) < .00075]
                if len(p) > 5:
                    obs[key] = float(np.median((p[:, :2]-box[:2]) @ R[:, axis])-offset)
            loaded = white[np.abs(white[:, 2]-box[2]-.088) < .003]
            if len(loaded) > 70:
                rel = (np.median(loaded[:, :2], axis=0)-box[:2]) @ R
                obs["loaded"] = np.linalg.norm(rel-[-.046, 0]) < .022
        return obs

    def rack(self):
        p = self.marks(62, 78, 50)
        if len(p):
            # The two paint strips are on opposite sides of the centre line
            # over the full operating stroke. Either one can recover the pose.
            p = p[abs(p[:, 2]-.1063) < .003]
            if len(p):
                p[:, 0] -= .129*np.sign(p[:, 0])
                return p.mean(0)-[0, .101, .0383]

    def spheres(self):
        # Fit ||p-c||^2 = r^2 to the visible cap. No configured height or radius.
        for name, hue in zip(PROBES, [(self.h > 140) & (self.h < 160),
                                     (self.h < 4) | (self.h > 172),
                                     (self.h > 23) & (self.h < 36)]):
            mask = (hue & (self.s > 145) & (self.v > 108)).astype('uint8')
            p = self.points(cv2.erode(mask, np.ones((3, 3), 'uint8')).astype(bool))
            if len(p) < 16:
                continue
            p = p[np.linalg.norm(p - np.median(p, 0), axis=1) < .027]
            if len(p) < 16:
                continue
            depth = (p - self.pos) @ self.R[:, 2]
            p = p[depth < np.percentile(depth, 90) + .002]
            q = p - p.mean(0)
            A = np.column_stack((2*q, np.ones(len(q))))
            x = np.linalg.lstsq(A, (q*q).sum(1), rcond=None)[0]
            distance = np.linalg.norm(q-x[:3], axis=1)
            rad = np.median(distance)
            if .008 < rad < .036 and np.std(distance) < .002:
                yield name, p.mean(0)+x[:3], rad


class Vision:
    def __init__(self):
        self.kf = {n: KalmanFilter(.0012, .65) for n in PROBES}
        self.kf["rack"] = KalmanFilter(.00065, .05)
        self.kf["box"] = KalmanFilter(.001, .75)
        self.radius, self.pack = {}, {}
        self.yaw, self.last_pack = 0., -1.

    def survey(self, t, frame):
        self.pack = Image(*frame).packing()
        self.last_pack = t

    def track(self, t, frame, rear=None):
        view = Image(*frame)
        box = view.box()
        if box is not None:
            self.yaw = box[3]
        self.kf["box"].update(t, None if box is None else box[:3])
        reverse = Image(*rear) if rear is not None else None
        rack = reverse.rack() if reverse else None
        self.kf["rack"].update(t, view.rack() if rack is None else rack)
        balls = {}
        for camera in ([view] if reverse is None else [view, reverse]):
            for name, center, radius in camera.spheres():
                if name not in balls:
                    balls[name] = center
                    self.radius[name] = radius
        for name in PROBES:
            self.kf[name].update(t, balls.get(name))
