"""Locate the loaded tote from the upper RGB-D view of its closed cover."""
import cv2
import numpy as np
from .flat import COVER_Z
from improvements.controller.multiview import MultiviewObserver
from improvements.reference import Measurement


class FlatObserver(MultiviewObserver):
    def __init__(self,calibrations,grip_drop=0.):
        super().__init__(calibrations)
        self.grip_height = .125-grip_drop

    def cover(self,view):
        rgb,depth = view
        rx,ry,origin,rotation = self.calibrations[0]
        r,g,b = np.moveaxis(rgb.astype(np.int16),-1,0)
        z = origin[2]-depth
        mask = ((b>=r-5)&(b-r<57)&(r>78)&(b>108)&(np.abs(g-r)<38)&(z>.104)&(z<.52))
        mask = cv2.morphologyEx(mask.astype(np.uint8),cv2.MORPH_OPEN,
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))
        count,labels,stats,_ = cv2.connectedComponentsWithStats(mask.astype(np.uint8),8)
        if count<2:
            return None
        # The bright plate is bounded by dark long rails. Reject small glare
        # patches on the robot and pixels from different depth layers.
        for key in 1+stats[1:,-1].argsort()[::-1][:3]:
            if stats[key,-1]<1100:
                break
            ys,xs = np.nonzero(labels==key)
            dist = depth[ys,xs]
            points = origin+np.column_stack((rx[xs]*dist,-ry[ys]*dist,-dist)) @ rotation.T
            # A bright reflection on either guide can merge with the silver
            # panel. Fit the physical top plane before estimating its outline.
            # The fit also follows small load-dependent pitch and roll.
            plane = points[np.abs(points[:,2]-np.median(points[:,2]))<.027]
            for threshold in (.0025,.00115):
                if len(plane)<1100:
                    break
                plane_center = plane.mean(axis=0)
                coeff = np.linalg.lstsq(plane[:,:2]-plane_center[:2],plane[:,2]-plane_center[2],
                                        rcond=None)[0]
                residual = (plane-plane_center) @ np.r_[-coeff,1.]
                plane = plane[np.abs(residual)<threshold]
            if len(plane)<1100:
                continue
            center,wh,angle = cv2.minAreaRect(plane[:,:2].astype(np.float32))
            length,width = sorted(wh,reverse=True)
            if not (.188<length<.217 and .108<width<.131):
                continue
            yaw = (np.deg2rad(angle+(90 if wh[1]>wh[0] else 0))+np.pi/2)%np.pi-np.pi/2
            normal = np.r_[-coeff,1.]
            normal /= np.linalg.norm(normal)
            top = np.median(plane[:,2]-(plane[:,:2]-center) @ coeff)
            base = np.r_[center,top] - normal*(COVER_Z+.004)
            # Express the estimated pose at the contact floor. The grasp height
            # comes from the selected handle geometry, relative to that floor.
            return Measurement(base,np.array([.21,.14,.148]),float(yaw),
                               handles=np.array([[-.139,0.,self.grip_height],[.139,0.,self.grip_height]]))
        return None

    def candidates(self,views):
        candidates = super().candidates(views)
        candidates.pop("box",None)
        item = self.cover(views[0])
        if item is not None:
            candidates["box"] = [(item,1)]
        return candidates
