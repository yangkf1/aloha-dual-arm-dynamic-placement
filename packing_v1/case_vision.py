"""Camera measurements for the hinged case. All poses are reconstructed from RGB-D."""
import cv2
import numpy as np
from .case import HINGE, LIFT_EDGE, CATCH_TRAVEL, PIVOT
from improvements.controller.multiview import MultiviewObserver
from improvements.reference import Measurement


def inspect_case(u,v,h,r,g,b):
    # Use the visible rim of the lifted side tab to estimate hinge angle.
    high = (u>.105)&(u<.132)&(v>.002)&(h>.237)&(h<.285)&(b>=r)
    closed = (np.abs(u)<.060)&(np.abs(v)<.042)&(b-r>13)&(np.abs(h-.1446)<.004)
    angle = None
    if np.count_nonzero(high)>18:
        y = np.mean(np.quantile(v[high],[.03,.97]))-HINGE[1]
        z = np.median(h[high])-HINGE[2]
        angle = np.arctan2(z,-y)-np.arctan2(LIFT_EDGE[2],-LIFT_EDGE[1])
    elif np.count_nonzero(closed)>250:
        angle = np.arctan2(np.median(h[closed])-.1446,HINGE[1])
    catches = []
    for sign in (-1,1):
        orange = ((np.abs(u-sign*PIVOT[0])<.016)&(v<-.061)&(v>-.13)&
                  (r-g>55)&(g-b>18)&(h>.108)&(h<.155))
        if np.count_nonzero(orange)<18:
            return angle,None
        # The near edge of the clasp face sweeps a circular arc about the pin.
        near = PIVOT[1]-np.quantile(v[orange],.015)
        tilt = np.arcsin(np.clip(near/.0465,-1.,1.))-np.arctan2(.0027,.0464)
        catches.append(float(np.clip(CATCH_TRAVEL-tilt,0.,CATCH_TRAVEL)))
    return angle,tuple(catches)


class CaseObserver(MultiviewObserver):
    """Fit the broad, dark lid at the top of the colored depth cloud."""
    def case_measurement(self, view):
        img,depth = view
        ray_x,ray_y,origin,rotation = self.calibrations[0]
        r,g,b = np.moveaxis(img.astype(np.int16),-1,0)
        z = origin[2]-depth
        mask = ((b-r>14)&(g-r>5)&(b-g>6)&(b-r<.52*b)&(z>.115)&(z<.53))
        n,ids,stats,_ = cv2.connectedComponentsWithStats(mask.astype(np.uint8),8)
        if n<2:
            return None
        index = 1+np.argmax(stats[1:,cv2.CC_STAT_AREA])
        ys,xs = np.nonzero(ids==index)
        if len(ys)<320:
            return None
        depth = depth[ys,xs]
        points = origin+np.column_stack((ray_x[xs]*depth,-ray_y[ys]*depth,-depth)) @ rotation.T
        top = np.quantile(points[:,2],.95)
        keep = points[:,2] > top-.008
        if np.count_nonzero(keep)<250:
            return None
        surface = points[keep]
        # Suppress the single narrow lifting ear and projecting latch hooks.
        area = np.zeros_like(mask,dtype=np.uint8)
        area[ys[keep],xs[keep]] = 1
        width_px = max(9,2*round(.014/(np.median(depth)*abs(ray_x[1]-ray_x[0])))+1)
        core = cv2.morphologyEx(area,cv2.MORPH_OPEN,cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,(width_px,width_px)))
        surface = points[core[ys,xs]>0]
        if len(surface)<250:
            return None
        center,wh,angle = cv2.minAreaRect(surface[:,:2].astype(np.float32))
        length,width = sorted(wh,reverse=True)
        if not (.173<length<.233 and .101<width<.155):
            return None
        yaw = (np.deg2rad(angle+(90 if wh[1]>wh[0] else 0))+np.pi/2)%np.pi-np.pi/2
        co,si = np.cos(yaw),np.sin(yaw)
        local = (surface[:,:2]-center) @ [[co,-si],[si,co]]
        center_patch = (np.abs(local[:,0])<.062)&(np.abs(local[:,1])<.041)
        if np.count_nonzero(center_patch)<100:
            return None
        base = float(np.median(surface[center_patch,2]))-.1486
        # Nominal tool capture points on the two moulded side grips are known
        # from the case design. Their world transform is entirely camera based.
        return Measurement(np.array([*center,base]),np.array([.21,.14,.154]),float(yaw),
                           handles=np.array([[-.139,0.,.125],[.139,0.,.125]]))

    def candidates(self, views):
        measurements = super().candidates(views)
        measurements.pop("box",None)
        case = self.case_measurement(views[0])
        if case is not None:
            measurements["box"] = [(case,1)]
        return measurements

