"""Manipulate the full sliding lid and the flush front button by contact."""
from .policy import PackController, RIGHT, PUSH_GRIP
from .vision import PackVision
from .scene import SLIDE
from .flat import PAD_X, PAD_Y, COVER_Z, STROKE, BUTTON_Y


class FlatPack(PackController):
    def __init__(self,kinematics,calibration):
        super().__init__(kinematics,calibration)
        self.vision = PackVision(calibration,flat=True)

    def slide(self,opening):
        self.side = RIGHT
        self.grip[RIGHT] = PUSH_GRIP
        tote = self.seen.tote
        sign = 1 if opening else -1
        start = PAD_X + self.seen.slide - sign*.025
        # The two faces of the oblique right finger have different offsets.
        end = PAD_X + (SLIDE-.0140 if opening else .013)
        def point(x,z):
            return tote.world([x,PAD_Y,z])
        self.mark("Approach thumb pad")
        yield from self.move(point(start,.177),tote.yaw,speed=.34)
        self.mark("Align with pad")
        yield from self.move(point(start,COVER_Z+.0044),tote.yaw,speed=.088,settle=.085)
        self.mark("Slide open" if opening else "Slide closed")
        yield from self.move(point(end,COVER_Z+.0044),tote.yaw,speed=.109,tol=.007)
        self.mark("Clear cover")
        yield from self.move(point(end-sign*.011,.163),tote.yaw,speed=.109)
        yield from self.park()
        self.mark("Inspect cover")
        yield from self.check("open" if opening else "closed",
            lambda s:s.tote is not None and s.slide is not None and
            (s.slide>SLIDE-.0045 if opening else abs(s.slide)<.003))

    def lock(self):
        self.side = RIGHT
        self.grip[RIGHT] = PUSH_GRIP
        yield from self.check("button visible",lambda s:s.tote is not None and s.bolt is not None)
        tote = self.seen.tote
        def point(y,z):
            return tote.world([0.,y,z])
        # Face the finger obliquely so its knuckle clears the upper rail.
        entry = BUTTON_Y+self.seen.bolt-.0155
        end = BUTTON_Y+STROKE-.0045-.007
        press_yaw = tote.yaw-.90
        self.mark("Approach front lock")
        yield from self.move(point(entry,.180),tote.yaw)
        self.mark("Align with lock")
        yield from self.move(point(entry,.122),press_yaw,speed=.15)
        self.mark("Seat lock")
        yield from self.move(point(end,.122),press_yaw,speed=.058,tol=.006)
        self.mark("Clear lock")
        yield from self.move(point(entry,.122),press_yaw,speed=.11)
        yield from self.move(point(entry,.180),tote.yaw)
        yield from self.park()
        self.mark("Verify interlock")
        yield from self.check("locked",lambda s:s.slide is not None and abs(s.slide)<.003
                              and s.bolt is not None and s.bolt>STROKE-.0025)

