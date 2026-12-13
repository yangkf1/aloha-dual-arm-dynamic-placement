"""Depth-only localization of an unpainted, three-sided Carry-Lab receiver."""
import numpy as np
from .flat_vision import FlatObserver
from improvements.controller.multiview import sphere_candidates
from improvements.reference import Measurement, OBSTACLE_COLORS


def measure_rack(depth, calibration):
    """Fit the three level sets of the shelf, two side lips and rear rail.

    Dimensions are from the receiver drawing. The measured top determines
    world Z. The guideway constrains yaw, not the x coordinate of the rack.
    No simulator data, motion clock or previously predicted position is used.
    """
    rx,ry,origin,R = calibration
    if not np.allclose(R[2], [0.,0.,1.], atol=1.e-6):
        raise ValueError("The rack camera should look down")
    rows,cols = np.nonzero((depth>origin[2]-.120)&(depth<origin[2]-.046))
    if len(rows)<80:
        return None
    z=depth[rows,cols]
    points=origin+np.column_stack((rx[cols]*z,-ry[rows]*z,-z))@R.T
    points=points[(points[:,1]>.09)&(points[:,1]<.345)]
    # Detect a horizontal plane even when the box hides its central patch.
    heights=np.rint(points[:,2]*1000.).astype(int)
    bins=np.bincount(heights, minlength=122)
    fits=[]
    for h in range(48,77):
        count=bins[h]
        if count<80 or bins[h+24]<20 or bins[h+42]<18:
            continue
        fits.append((min(count,800)+bins[h+24]+bins[h+42],h))
    if not fits:
        return None
    _,height=max(fits)
    top=np.median(points[heights==height,2])
    side=points[np.abs(points[:,2]-(top+.024))<.00065]
    rear=points[(np.abs(points[:,2]-(top+.042))<.00065)&(points[:,1]>.265)]
    if len(side)<20 or len(rear)<18:
        return None
    y_mid=np.median(rear[:,1])
    rear=rear[np.abs(rear[:,1]-y_mid)<.007]
    if len(rear)<15 or np.ptp(rear[:,0])<.022:
        return None
    y0=.5*(np.min(rear[:,1])+np.max(rear[:,1]))-.101
    # Two longitudinal ribs, 10 mm wide at +/-173 mm. A transverse
    # cross-section through a loaded carrier still exposes its outer edges.
    side=side[np.abs(side[:,1]-y0)<.103]
    if len(side)<20:
        return None
    a,b=np.quantile(side[:,0],[.012,.988])
    mid=(a+b)*.5
    x_est=[]
    if .343<b-a<.36:
        for sign in (-1,1):
            rib=side[np.abs(side[:,0]-mid-sign*.173)<.007]
            if len(rib)>9 and np.ptp(rib[:,1])>.022:
                x_est.append(.5*(rib[:,0].min()+rib[:,0].max())-sign*.173)
    lo,hi=np.quantile(rear[:,0],[.002,.998])
    if .348<hi-lo<.360:
        x_est.append(.5*(lo+hi))
    if not x_est or np.ptp(x_est)>.006:
        return None
    cx=float(np.mean(x_est))
    plane=points[heights==height,:2]-[cx,y0]
    if np.count_nonzero((np.abs(plane[:,0])<.18)&(np.abs(plane[:,1])<.106))<80:
        return None
    return Measurement(np.array([cx,y0,top]),np.array([.356,.206]),0.,
                       guide_top=float(np.median(rear[:,2])))


def measure_back_face(depth,calibration):
    """The back camera sees the outer end-stop face even under a raised box."""
    rx,ry,origin,R=calibration
    ys,xs=np.nonzero((depth>.31)&(depth<.956))
    if len(xs)<150:
        return None
    z=depth[ys,xs]
    pts=origin+np.column_stack((rx[xs]*z,-ry[ys]*z,-z))@R.T
    cloud=pts[(pts[:,1]>.255)&(pts[:,1]<.365)&(pts[:,2]>.05)&(pts[:,2]<.125)]
    if len(cloud)<150:
        return None
    peak=np.bincount(np.rint(cloud[:,1]*1000).astype(int)).argmax()*.001
    face=cloud[np.abs(cloud[:,1]-peak)<.0007]
    if len(face)<150:
        return None
    low,high=np.quantile(face,[.002,.998],axis=0)
    if abs(high[0]-low[0]-.356)>.004 or abs(high[2]-low[2]-.044)>.003:
        return None
    mid=(low+high)*.5
    return Measurement(np.array([mid[0],mid[1]-.106,mid[2]-.020]),
                       np.array([.356,.206]),0.,guide_top=mid[2]+.022)


def localize(views,calibrations):
    top=measure_rack(views[0][1],calibrations[0])
    rear=measure_back_face(views[2][1],calibrations[2])
    if top is None:return rear
    if rear is None:return top
    if abs(top.center[0]-rear.center[0])>.006:
        return None
    return Measurement(np.array([.25*top.center[0]+.75*rear.center[0],rear.center[1],top.center[2]]),
                       top.size,0.,guide_top=top.guide_top)


class RackObserver(FlatObserver):
    def candidates(self,views):
        result={}
        box=self.cover(views[0])
        if box is not None:
            result["box"]=[(box,1)]
        tray=localize(views,self.calibrations)
        if tray is not None:
            result["tray"]=[(tray,1)]
        # There is no longer a yellow or cyan guide strip on this workcell.
        # The existing three independent sphere fits use the raw RGB-D data.
        clouds=[self.clouds(rgb,z,cal) for (rgb,z),cal in zip(views,self.calibrations,strict=True)]
        for name in OBSTACLE_COLORS:
            fits = [self.sphere(v[name]) for v in clouds]
            if name=='yellow':
                self.yellow_fits = fits  # retained for read-only comparisons
            proposals=sphere_candidates(fits)
            if proposals:
                result[name]=proposals
        return result

