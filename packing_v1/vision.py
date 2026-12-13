"""RGB-D measurements at the packing station. No MuJoCo data is read here."""
from dataclasses import dataclass
import cv2
import numpy as np
from .kinematics import rz
from .scene import BOLT, BOLT_HALF, FEED, PART_HALF, POCKET_X, SLIDE, TAB, TAB_HALF, THROW
from .molded import LID_TOP, LOCK_TOP


@dataclass(frozen=True)
class Pose:
    p: np.ndarray
    yaw: float

    def world(self, local):
        return self.p + rz(self.yaw) @ local


@dataclass(frozen=True)
class Detection:
    t: float
    tote: Pose | None
    supply: Pose | None
    slide: float | None
    bolt: float | None
    packed_xy: np.ndarray | None
    hinge_angle: float | None = None
    clasps: tuple | None = None


def rectangle(x, y, mask, dims, tolerance):
    if np.count_nonzero(mask) < 45:
        return None
    pts = np.column_stack((x[mask], y[mask])).astype(np.float32)
    center, sides, angle = cv2.minAreaRect(pts)
    if max(abs(a-b) for a, b in zip(sorted(sides, reverse=True), dims)) > tolerance:
        return None
    angle = np.deg2rad(angle + (90 if sides[1] > sides[0] else 0))
    return np.array(center), float((angle+np.pi/2) % np.pi - np.pi/2)


class PackVision:
    def __init__(self, calibration, *, molded=False, rugged=False, flat=False):
        self.rugged = rugged
        self.flat = flat
        self.tab_top = LID_TOP if molded else TAB[2]+TAB_HALF[2]
        self.lock_top = LOCK_TOP if molded else BOLT[2]+BOLT_HALF[2]
        rx, ry, self.origin, rot = calibration
        if not np.allclose(rot, np.eye(3), atol=1.e-5):
            raise ValueError("The packing measurement expects a vertical camera.")
        self.x = rx[None, :].astype(np.float32)
        self.y = -ry[:, None].astype(np.float32)

    def measure(self, frame):
        (img, depth), = frame.views
        x = self.origin[0] + self.x * depth
        y = self.origin[1] + self.y * depth
        z = self.origin[2] - depth
        r, g, b = np.moveaxis(img.astype(np.int16), -1, 0)
        # The upper blue rim is 130 mm above the tote origin. A little tolerance
        # covers contact settling and sub-pixel anti-aliasing, without using a
        # commanded (or simulator) pose to discover the random tote transform.
        rim = ((b-r > 52) & (b-g > 16) & (np.abs(z-.1335) < .00135)
               & (np.abs(x) < .14) & (y < -.045) & (y > -.26))
        if self.rugged:
            rim = ((b-r>12)&(b-g>5)&(np.abs(z-.1335)<.00135)&
                   (np.abs(x)<.135)&(y<-.060)&(y>-.311))
            _,labels,stats,_ = cv2.connectedComponentsWithStats(rim.astype(np.uint8),8)
            rim &= stats[labels,cv2.CC_STAT_AREA]>15
        if self.flat:
            rim = ((b-r>16)&(b-g>8)&(np.abs(z-.1444)<.00105)&
                   (np.abs(x)<.135)&(y<-.069)&(y>-.317))
            _,labels,stats,_ = cv2.connectedComponentsWithStats(rim.astype(np.uint8),8)
            rim &= stats[labels,cv2.CC_STAT_AREA]>30
        fit = rectangle(x, y, rim, (.204,.135) if self.flat else (.210, .140),
                        .019 if self.rugged else .006)
        if self.flat and fit is not None:
            # Both long rail caps remain visible when the cover overhangs.
            normal = np.array([-np.sin(fit[1]),np.cos(fit[1])])
            mid = np.quantile(x[rim]*normal[0]+y[rim]*normal[1],[.04,.96]).mean()
            fit = (fit[0]+normal*(mid-fit[0]@normal),fit[1])
        if self.rugged and fit is not None:
            # The open lid can hide the rear lip. Locate the tray from the
            # front edge that stays visible throughout the operation.
            normal = np.array([-np.sin(fit[1]),np.cos(fit[1])])
            edge = np.quantile(x[rim]*normal[0]+y[rim]*normal[1],.012)
            fit = (fit[0]+normal*(edge+.0693-fit[0]@normal),fit[1])
        tote = None
        slide = bolt = packed_xy = None
        angle = catches = None
        white = (np.minimum(r, np.minimum(g,b)) > 105) & (np.abs(r-b)<40)
        src = ((np.abs(z-FEED[2]-2.*PART_HALF[2])<.0016) & white &
               (np.abs(x-FEED[0])<.06) & (np.abs(y-FEED[1])<.052))
        piece = rectangle(x, y, src, 2.*PART_HALF[:2], .004)
        supply = None if piece is None else Pose(np.r_[piece[0], np.median(z[src])-PART_HALF[2]],piece[1])
        if fit is not None:
            tote = Pose(np.r_[fit[0], np.median(z[rim])-(.1413 if self.flat else .130)],fit[1])
            co, si = np.cos(tote.yaw), np.sin(tote.yaw)
            # Limit further work to the part of the cloud above the opening.
            region = (np.abs(x-tote.p[0])<.136)&(np.abs(y-tote.p[1])<.14)&(z>.052)
            dx,dy = x[region]-tote.p[0], y[region]-tote.p[1]
            u,v = co*dx+si*dy, -si*dx+co*dy
            h = z[region]-tote.p[2]
            if self.rugged:
                from .case_vision import inspect_case
                angle,catches = inspect_case(u,v,h,r[region],g[region],b[region])
            # A raised orange pusher on the cover, and a smaller green bolt.
            tab_pixels = ((np.abs(h-self.tab_top)<.0018) & (np.abs(v-TAB[1])<.019)
                          & (u>TAB[0]-.014) & (u<TAB[0]+SLIDE+.014) & ((r-b)[region]>62))
            lock_pixels = ((np.abs(h-self.lock_top)<.0018) & (np.abs(u-BOLT[0])<.013)
                           & (v>BOLT[1]-.012) & (v<BOLT[1]+THROW+.012) & ((g-r)[region]>42))
            for points, length, kind in ((u[tab_pixels], .020, "slide"), (v[lock_pixels], .016, "lock")):
                if len(points)<38:
                    continue
                lo,hi = np.quantile(points,[.02,.98])
                if abs(hi-lo-length)>.004:
                    continue
                if kind=="slide":
                    slide = float(.5*(lo+hi)-TAB[0])
                else:
                    bolt = float(.5*(lo+hi)-BOLT[1])
            if self.flat:
                from .flat import PAD_X, PAD_Y, PAD_Z, BUTTON_Y, BUTTON_Z
                slide = bolt = None
                pad = ((np.abs(h-PAD_Z)<.0018)&(np.abs(v-PAD_Y)<.023)&
                       (u>PAD_X-.013)&(u<PAD_X+SLIDE+.013)&((r-b)[region]>60))
                if np.count_nonzero(pad)>=60:
                    lo,hi = np.quantile(u[pad],[.025,.975])
                    if .014<hi-lo<.021:
                        slide = float(.5*(lo+hi)-PAD_X)
                # At full travel the button disappears under the fascia except
                # for its leading edge. Measure that edge in both positions.
                face = ((np.abs(u)<.0125)&(v<-.071)&(v>-.090)&(np.abs(h-BUTTON_Z)<.0017))
                if np.count_nonzero(face)>=12 and np.ptp(u[face])>.018:
                    bolt = float(np.quantile(v[face],.04)-(BUTTON_Y-.00385))
            inside = (np.abs(u-POCKET_X)<.034)&(np.abs(v)<.039)&(np.abs(h-.088)<.004)&white[region]
            item = rectangle(u,v,inside,2.*PART_HALF[:2],.0055)
            if item is not None:
                packed_xy = item[0]
        return Detection(frame.time_s,tote,supply,slide,bolt,packed_xy,angle,catches)

