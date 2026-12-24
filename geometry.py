"""Pure geometry and gesture state, independent of camera or ML runtime."""
from dataclasses import dataclass
from math import acos, atan2, cos, degrees, hypot, isfinite, radians, sin

ALL_LAMPS = "ALL"
TOGGLE_ALL = "TOGGLE_ALL"
TOGGLE_HANDS = ("CLOSED_FIST","SHAKA")
DEFAULT_SELECTION_HOLD = .4
DEFAULT_TOGGLE_HOLD = .5
DEFAULT_POINTING_TOLERANCE = 18.0


def distance(a, b):
    return hypot(a[0] - b[0], a[1] - b[1])


def elbow_angle(shoulder, elbow, wrist):
    a = (shoulder[0] - elbow[0], shoulder[1] - elbow[1])
    b = (wrist[0] - elbow[0], wrist[1] - elbow[1])
    length = hypot(*a) * hypot(*b)
    if length < 1e-6:
        return 0.0
    cosine = sum(x*y for x, y in zip(a, b)) / length
    return degrees(acos(max(-1.0, min(1.0, cosine))))


def target_for(elbow, wrist, targets, tolerance=DEFAULT_POINTING_TOLERANCE, margin=4.0, min_span=15):
    """Compare projected rays in pixel coordinates. Ignore targets behind wrist.
    Return no target when two candidate angles are too similar."""
    dx, dy = wrist[0] - elbow[0], wrist[1] - elbow[1]
    if hypot(dx, dy) < min_span:
        return None
    ranked = []
    for name, point in targets.items():
        tx, ty = point[0] - wrist[0], point[1] - wrist[1]
        dot = dx*tx + dy*ty
        if dot <= 0 or hypot(tx, ty) < 12:
            continue
        angle = degrees(atan2(abs(dx*ty-dy*tx), dot))
        if angle <= tolerance:
            ranked.append((angle, name))
    ranked.sort()
    if not ranked or (len(ranked) > 1 and ranked[1][0] - ranked[0][0] < margin):
        return None
    return ranked[0][1]


@dataclass
class Lamp:
    on: bool = False
    brightness: int = 50


def _sub(a, b):
    return tuple(x-y for x, y in zip(a, b))


def _dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def _cross(a, b):
    return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])


def _unit(a):
    n = hypot(*a)
    return tuple(x/n for x in a) if n > 1e-8 else None


def _joint_angle(a, b, c):
    u, v = _unit(_sub(a,b)), _unit(_sub(c,b))
    return degrees(acos(max(-1., min(1., _dot(u,v))))) if u and v else None


@dataclass(frozen=True)
class ThumbPose:
    spread: float
    clearance: float
    bend: float

    @property
    def raised(self):
        return (self.spread >= .30
                or (self.spread >= .16 and self.clearance >= .43 and self.bend >= 110))


def _two_fingers_in_depth(points, holding):
    if len(points) != 21 or not all(isfinite(x) for i in (0,*range(5,21)) for x in points[i]):
        return False
    directions = []
    for base in (5,9,13,17):
        a,b,c,d = points[base:base+4]
        pip, dip = _joint_angle(a,b,c), _joint_angle(b,c,d)
        if pip is None or dip is None:
            return False
        if base < 13:
            axis = _unit(_sub(d,a))
            if axis is None or pip < (135 if holding else 145) or dip < (120 if holding else 130):
                return False
            directions.append(axis)
        elif pip > 128 and dip > 115:
            return False
    return _dot(*directions) >= .80


def _two_fingers_in_image(pixels):
    if not hand_large_enough(pixels,8):
        return False
    reach = max(distance(pixels[0],pixels[i]) for i in (5,9,13,17))
    directions, lengths = [], []
    for i in (5,9):
        a,b,c,d = pixels[i:i+4]
        length = distance(a,d)
        if length < max(6,.55*reach,.87*(distance(a,b)+distance(b,c)+distance(c,d))):
            return False
        lengths.append(length)
        directions.append(_unit(_sub(d,a)))
    if _dot(*directions) < .90:
        return False
    forward = directions[0]
    return all(_dot(_sub(pixels[i+3],pixels[i]),forward) < .50*min(lengths) for i in (13,17))


def two_finger_thumb(points, *, pixels=None, holding=False):
    """Keep the pointing pose when its image is clear and estimated depth is noisy."""
    pointing = _two_fingers_in_depth(points,holding) or (pixels is not None and _two_fingers_in_image(pixels))
    return pointing,measure_thumb(points) if pointing else None


def measure_thumb(points):
    if len(points) != 21:
        return None
    mcp,ip,tip = points[2:5]
    if not all(isfinite(x) for joint in (mcp,ip,tip) for x in joint):
        return None
    bend = _joint_angle(mcp,ip,tip)
    palm = _sub(points[5],points[17])
    width = hypot(*palm)
    thumb_length = hypot(*_sub(ip,mcp))+hypot(*_sub(tip,ip))
    if bend is None or not isfinite(width) or width < 1e-8 or thumb_length < .3*width:
        return None
    spread = _dot(_sub(tip,mcp),palm)/width**2
    clearance = hypot(*_sub(tip,points[5]))/width
    return ThumbPose(spread,clearance,bend)


def palm_yaw(points, up):
    axis = _unit(_sub(points[9],points[0]))
    forward = _unit(_cross(up,(1.,0.,0.)))
    if axis is None or forward is None:
        return None
    x,y = _dot(axis,_cross(forward,up)),_dot(axis,forward)
    return degrees(atan2(x,y)) if hypot(x,y) >= .30 else None


def global_hand_state(points):
    """Distinguish the three middle fingers extended, a fist, and other poses."""
    if len(points) != 21 or not all(isfinite(x) for p in points[5:] for x in p):
        return "UNKNOWN"
    bent = 0
    extended = 0
    pinky_bent = False
    for m in (5,9,13,17):
        pip = _joint_angle(points[m],points[m+1],points[m+2])
        dip = _joint_angle(points[m+1],points[m+2],points[m+3])
        if pip is None or dip is None:
            return "UNKNOWN"
        chain = sum(hypot(*_sub(points[i+1],points[i])) for i in range(m,m+3))
        compactness = hypot(*_sub(points[m+3],points[m]))/chain
        if pip <= 120 or dip <= 110 or (m == 17 and compactness <= .78):
            bent += 1
            pinky_bent = m == 17
        elif pip >= 135 and dip >= 120 and compactness >= .90:
            extended += 1
    if bent == 4:
        return "CLOSED_FIST"
    if extended == 3 and pinky_bent:
        thumb = measure_thumb(points)
        if thumb is not None and thumb.spread <= .12 and (thumb.bend <= 140 or thumb.clearance <= .40):
            return "THREE_FINGERS"
    if extended:
        return "NOT_FIST"
    return "UNKNOWN"


def toggle_hand_state(points):
    """Recognize an overhead fist or shaka from hand landmarks in 3D."""
    if len(points) != 21:
        return None
    valid = 0
    bent, extended = [], []
    for m in (5,9,13,17):
        base,pip_joint,dip_joint,tip = points[m:m+4]
        if not all(isfinite(x) for joint in (base,pip_joint,dip_joint,tip) for x in joint):
            continue
        pip = _joint_angle(base,pip_joint,dip_joint)
        dip = _joint_angle(pip_joint,dip_joint,tip)
        if pip is None or dip is None:
            continue
        valid += 1
        length = sum(hypot(*_sub(b,a)) for a,b in zip(points[m:m+3],points[m+1:m+4]))
        compactness = hypot(*_sub(tip,base))/length
        if pip <= 128 or dip <= 115 or compactness <= .78:
            bent.append(m)
        elif pip >= 145 and dip >= 130:
            extended.append(m)
    if valid < 3:
        return None
    # Tolerate one unreliable finger, but never a visibly extended fourth finger.
    if len(bent) >= 3 and not extended:
        return "CLOSED_FIST"
    if bent == [5,9,13] and extended == [17]:
        cmc,mcp,ip,tip = points[1:5]
        if all(isfinite(x) for joint in (cmc,mcp,ip,tip) for x in joint):
            mcp_angle = _joint_angle(cmc,mcp,ip)
            ip_angle = _joint_angle(mcp,ip,tip)
            palm = _sub(points[5],points[17])
            thumb_side = _unit(palm)
            if (mcp_angle is not None and mcp_angle >= 130 and ip_angle is not None and ip_angle >= 145
                    and thumb_side is not None and _dot(_sub(tip,mcp),thumb_side) >= .2*hypot(*palm)):
                return "SHAKA"
    if extended:
        return "NOT_FIST"
    return "UNKNOWN"


def global_hand_usable(state):
    return state in ("THREE_FINGERS","NOT_FIST","OPEN_HAND","POINTING")


def camera_vertical(tilt):
    """Up in camera coordinates for a downward tilt measured from horizontal."""
    angle = radians(tilt)
    return 0., -cos(angle), -sin(angle)


def upper_arm_horizontal(shoulder, elbow, ground_up, limit):
    axis, vertical = _unit(_sub(elbow,shoulder)), _unit(ground_up)
    if axis is None or vertical is None:
        return None
    return abs(_dot(axis,vertical)) <= sin(radians(limit))+1e-9


def arm_lifted(shoulder, elbow, wrist, up):
    """Recognize a raised second arm without depending on its hand shape."""
    vertical = _unit(up)
    upper = _sub(elbow,shoulder)
    length = hypot(*upper)
    if vertical is None or length < 1e-8:
        return False
    if _dot(upper,vertical) >= .30*length:
        return True
    if wrist is None:
        return False
    height = _dot(_sub(wrist,shoulder),vertical)
    forearm = _unit(_sub(wrist,elbow))
    return height >= .15*length or (height >= -.12*length and forearm is not None
                                    and _dot(forearm,vertical) >= .60)


def raised_arm(shoulder, elbow, wrist, angle, up, relaxed=False):
    """Require a bent elbow and an upward forearm near/above shoulder level."""
    if shoulder is None or up is None or not isfinite(angle):
        return False
    if not (55 <= angle <= 125 if relaxed else 65 <= angle <= 115):
        return False
    if not all(isfinite(x) for v in (shoulder,elbow,wrist,up) for x in v):
        return False
    forearm = _sub(wrist,elbow)
    axis, vertical = _unit(forearm), _unit(up)
    length = hypot(*forearm)+hypot(*_sub(elbow,shoulder))
    if axis is None or vertical is None or length < 1e-8:
        return False
    return (_dot(axis,vertical) >= (.30 if relaxed else .50)
            and _dot(_sub(wrist,shoulder),vertical) >= (-.25 if relaxed else -.12)*length)


def head_top_height(shoulder, up, torso_length, face_points=()):
    """Approximate the top of the head along up, using visible eyes/ears if possible.
    A shoulder/torso proportion is the fallback when the face is obscured.
    Return None instead of fabricating a reference from invalid geometry.
    """
    if up is None or shoulder is None or not isfinite(torso_length) or torso_length <= 0:
        return None
    vertical = _unit(up)
    if vertical is None or not all(isfinite(x) for x in (*shoulder,*up)):
        return None
    heights = [_dot(point,vertical) for point in face_points
               if len(point)==len(vertical) and all(isfinite(x) for x in point)]
    if heights:
        return max(heights)+.12*torso_length
    return _dot(shoulder,vertical)+.60*torso_length


def overhead_arm(wrist, angle, up, head_height, torso_length, relaxed=False):
    """Only elbow extension and wrist height relative to the head matter."""
    if (wrist is None or up is None or head_height is None
            or not all(isfinite(x) for x in (*wrist,*up,angle,head_height,torso_length))
            or torso_length <= 0):
        return None
    vertical = _unit(up)
    if vertical is None:
        return None
    # A small height/angle hysteresis prevents tremor from cancelling an active hold.
    threshold = head_height-(.06*torso_length if relaxed else 0.)
    return angle >= (120 if relaxed else 130) and _dot(wrist,vertical) >= threshold


def arm_rest(shoulder, elbow, wrist, up):
    """Arm has been lowered, not merely moved from straight to bent overhead."""
    if shoulder is None or up is None:
        return None
    if not all(isfinite(x) for v in (shoulder,elbow,wrist,up) for x in v):
        return None
    vertical = _unit(up)
    length = hypot(*_sub(elbow,shoulder))+hypot(*_sub(wrist,elbow))
    if vertical is None or length < 1e-8:
        return None
    return (_dot(_sub(wrist,shoulder),vertical) <= -.12*length
            and _dot(_sub(elbow,shoulder),vertical) <= -.08*length)


def arm_posture(arm, angle, world_arm=None, body_up=None):
    """Return the raised, sustained, and lowered states of a tracked arm."""
    points, up = arm, (0.,-1.)
    if world_arm is not None:
        points, up = world_arm, body_up if body_up is not None else (0.,-1.,0.)
    return (raised_arm(*points, angle, up),
            raised_arm(*points, angle, up, relaxed=True),
            arm_rest(*points, up))


def dial_angle(points):
    """Clockwise angle of the palm in display coordinates, independent of translation."""
    dx, dy = _sub(points[9], points[0])[:2]
    return degrees(atan2(dx, -dy)) if hypot(dx, dy) >= 10 else None


def axial_angle(points):
    """Estimate axial palm roll from 3D points; undefined when viewing down its axis."""
    axis = _unit(_sub(points[9], points[0]))
    if axis is None:
        return None
    reference = _cross(axis, (0.,0.,1.))
    if hypot(*reference) < .25:
        return None
    u = _unit(reference)
    v = _cross(axis, u)
    across = _sub(points[5], points[17])
    x, y = _dot(across,u), _dot(across,v)
    return degrees(atan2(y,x)) if hypot(x,y) > 1e-6 else None


def _scale(v, k):
    return tuple(x*k for x in v)


def _add(a, b):
    return tuple(x+y for x,y in zip(a,b))


def _project(v, axis):
    return _sub(v, _scale(axis, _dot(v,axis)))


def _transport(v, start, end):
    """Rotate a vector by the shortest rotation carrying unit start to unit end."""
    c = _dot(start,end)
    if c < -.95:
        return None  # Near 180 degrees, swing axis not unique.
    k = _cross(start,end)
    return _add(_add(v,_cross(k,v)),_scale(_cross(k,_cross(k,v)),1/(1+c)))


def torso_frame(left_shoulder, right_shoulder, up):
    """Right-handed body frame using shoulder line and hip-to-shoulder vector."""
    if not all(isfinite(x) for v in (left_shoulder,right_shoulder,up) for x in v):
        return None
    lateral = _sub(right_shoulder,left_shoulder)
    if hypot(*lateral) < .08 or hypot(*up) < .08:
        return None
    x = _unit(lateral)
    u = _unit(up)
    perpendicular = _project(u,x)
    if hypot(*perpendicular) < .35:
        return None
    y = _unit(perpendicular)
    return x,y,_cross(x,y)


def anatomical_rotation(hand, elbow, wrist, body):
    """Represent palm roll in torso or camera coordinates, compensating wrist bend.
    Hand and pose world landmarks have different origins: use directions only.
    """
    if len(hand) != 21:
        return None
    palm_points = (hand[0],hand[5],hand[9],hand[13],hand[17],elbow,wrist)
    if not all(isfinite(x) for v in palm_points for x in v):
        return None
    arm = _sub(wrist,elbow)
    axis = _unit(arm)
    # Average the central knuckles rather than relying on a single landmark.
    knuckles = tuple(sum(hand[i][k] for i in (5,9,13,17))/4 for k in range(3))
    longitudinal = _sub(knuckles,hand[0])
    palm_axis = _unit(longitudinal)
    across = _sub(hand[5],hand[17])
    if (axis is None or palm_axis is None or hypot(*arm) < .06
            or hypot(*longitudinal) < .015 or hypot(*across) < .015
            or _dot(axis,palm_axis) < .30):
        return None
    across = _project(across,palm_axis)
    if hypot(*across) < .012:
        return None
    across = _transport(_unit(across),palm_axis,axis)
    if across is None:
        return None
    across = _unit(_project(across,axis))
    if across is None:
        return None
    if body is None:
        return axis,across
    return (tuple(_dot(axis,b) for b in body),tuple(_dot(across,b) for b in body))


def rotation_valid(value):
    if isinstance(value, tuple):
        return (len(value) == 2 and all(len(v) == 3 and all(isfinite(x) for x in v)
                                       and .9 < hypot(*v) < 1.1 for v in value)
                and abs(_dot(*value)) < .1)
    return value is not None and isfinite(value)


def rotation_step(current, previous):
    """Signed twist increment; remove the change in forearm direction first."""
    if isinstance(current,tuple) and isinstance(previous,tuple):
        axis, across = current
        old_axis, old_across = previous
        if _dot(old_axis,axis) < .5:
            return None  # Too much swing in one frame; rebase without dimming.
        reference = _transport(old_across,old_axis,axis)
        if reference is None:
            return None
        return degrees(atan2(_dot(axis,_cross(reference,across)),_dot(reference,across)))
    if isinstance(current,tuple) or isinstance(previous,tuple):
        return None
    return angle_delta(current,previous)


def elbow_angle_3d(shoulder, elbow, wrist):
    return _joint_angle(shoulder,elbow,wrist)


def hand_large_enough(points, minimum=16):
    """Guard against distant hands; use several palm dimensions (pixels)."""
    return (len(points) == 21 and all(isfinite(x) for p in points for x in p)
            and max(distance(points[a],points[b]) for a,b in
                    ((0,5),(0,9),(0,13),(0,17),(5,17))) >= minimum)


def toggle_observation(pixels, world, minimum):
    # A sideways fist needs less visible palm width than a wrist-rotation measurement.
    if hand_large_enough(pixels,max(8,.65*minimum)):
        return toggle_hand_state(world)
    return None


def angle_delta(current, previous):
    return (current - previous + 180) % 360 - 180


def match_hands(wrists, hands):
    """Mutual nearest wrist matching, rejecting ambiguous overlapping hands.
    wrists: side -> (pixel wrist, torso scale); hands: list of pixel wrists.
    """
    pairs = []
    for side, (point, scale) in wrists.items():
        for i, hand in enumerate(hands):
            d = distance(point, hand)
            if d <= max(18, .35 * scale):
                pairs.append((d, side, i, scale))
    matches = {}
    for d, side, i, scale in pairs:
        rivals = [p for p in pairs if p[1] == side or p[2] == i]
        if all(p[0] - d > max(5, .06 * scale) for p in rivals if p[1:3] != (side,i)):
            matches[side] = i
    return matches


class Gesture:
    """Control one lamp by hand gestures, or all lamps by raised-arm posture."""
    def __init__(self, hold=DEFAULT_SELECTION_HOLD, release=.2, loss=.5, sensitivity=1., reverse=False,
                 global_hold=.5, toggle_hold=DEFAULT_TOGGLE_HOLD, toggle_grace=.35):
        self.hold, self.release, self.loss = hold, release, loss
        self.sensitivity = sensitivity * (-1 if reverse else 1)
        self.global_hold = global_hold
        self.toggle_hold = toggle_hold
        self.toggle_grace = toggle_grace
        self.reset()

    def reset(self):
        self.candidate = None
        self.since = 0.
        self.locked = None
        self.arm = None
        self.adjusting = False
        self.initial = {}
        self.rotation = 0.
        self.filtered = 0.
        self.previous = None
        self.global_rotation_source = None
        self.two_finger_lock = False
        self.thumb_armed = False
        self.thumb_rearm_at = 0.
        self.thumb_reference = None
        self.thumb_source = None
        self.thumb_status = "lift to arm"
        self.release_since = None
        self.release_kind = None
        self.last_seen = None
        self.blocked = False
        self.blocked_arm = None
        self.blocked_global = False
        self.rearm_at = None
        self.toggle_result = None
        self._reset_toggle_hold()
        self.paused = False

    @property
    def global_committed(self):
        return self.rearm_at is not None and not self.toggle_committed

    @property
    def toggle_committed(self):
        return self.toggle_result is not None

    @property
    def candidate_hold(self):
        if self.candidate:
            if self.candidate[1] == ALL_LAMPS:
                return self.global_hold
            if self.candidate[1] == TOGGLE_ALL:
                return self.toggle_hold
        return self.hold

    @property
    def global_tracking_arm(self):
        if self.locked == ALL_LAMPS:
            return self.arm
        if self.candidate and self.candidate[1] in (ALL_LAMPS,TOGGLE_ALL):
            return self.candidate[0]
        return None

    def _reset_toggle_hold(self):
        self.toggle_elapsed = 0.
        self.toggle_last_valid = None
        self.toggle_last_seen = None
        self.toggle_paused = False

    @property
    def toggle_prompt(self):
        progress = min(100,int(100*self.toggle_elapsed/self.toggle_hold))
        return f"hold gesture: {progress}%" + (" (paused)" if self.toggle_paused else "")

    def _update_toggle_hold(self, now, side, valid, lamps):
        if self.toggle_last_seen is not None and now-self.toggle_last_seen > self.toggle_grace:
            self._reset_toggle_hold()
        if not valid:
            self.toggle_paused = True
            self.toggle_last_valid = None
            if self.toggle_last_seen is None:
                self.candidate = None
            return
        self.toggle_paused = False
        if self.toggle_last_valid is not None:
            self.toggle_elapsed += max(0.,now-self.toggle_last_valid)
        self.toggle_last_valid = self.toggle_last_seen = now
        if self.toggle_elapsed + 1e-9 >= self.toggle_hold:
            self._toggle_all(now,side,lamps)

    def _release(self, now, kind, hold=None):
        if self.release_kind != kind:
            self.release_kind, self.release_since = kind, now
        return now - self.release_since >= (self.release if hold is None else hold)

    def _begin(self, data, lamps):
        self.adjusting = True
        self.initial = {name: lamp.brightness for name,lamp in lamps.items()}
        self.previous = data["rotation"]
        self.global_rotation_source = data.get("rotation_source")

    def _commit_global(self, now):
        # Freeze the current levels and discard pending rotation during the cooldown.
        side = self.arm
        self.reset()
        self.blocked = True
        self.blocked_arm = side
        self.blocked_global = True
        self.rearm_at = now + 1.

    def _toggle_all(self, now, side, lamps):
        # A mixed group becomes all OFF; a fully off group becomes all ON.
        turn_on = not any(lamp.on for lamp in lamps.values())
        for lamp in lamps.values():
            lamp.on = turn_on
        self.reset()
        self.blocked = True
        self.blocked_arm = side
        self.toggle_result = turn_on
        self.rearm_at = now + 5.

    def _pause(self, now):
        self.paused = True
        self.previous = None
        # Drop pending filter motion so returning to tracking cannot change brightness.
        self.rotation = self.filtered
        self.release_since = self.release_kind = None
        if now - self.last_seen >= self.loss:
            self.reset()

    def _update_two_finger_lock(self, now, data, lamps):
        lamp = lamps.get(self.locked)
        if lamp is None or now-self.last_seen >= self.loss:
            self.reset()
            return
        self.paused = data is None
        if data is not None:
            self.last_seen = now
        thumb = data["thumb"] if data is not None else None
        source = data.get("thumb_source") if data is not None else None
        if thumb is None or source != self.thumb_source:
            self.thumb_armed = False
            self.thumb_reference = None
            self.release_since = self.release_kind = None
            self.thumb_source = source
        if thumb is None:
            self.previous = None
            self.thumb_status = "not seen"
            return

        reference = self.thumb_reference or thumb
        spread_drop = reference.spread-thumb.spread
        clearance_drop = reference.clearance-thumb.clearance
        flexion = reference.bend-thumb.bend
        pressed = spread_drop >= .16 or clearance_drop >= .18 or flexion >= 30
        raised = thumb.raised and spread_drop < .08 and clearance_drop < .10 and flexion < 15
        if now < self.thumb_rearm_at:
            self.release_since = self.release_kind = None
        elif raised and not self.thumb_armed:
            if self._release(now,"thumb_up",.10):
                self.thumb_armed = True
                self.thumb_reference = thumb
        elif pressed and self.thumb_armed:
            if self._release(now,"thumb_down",.10):
                lamp.on = not lamp.on
                self.thumb_rearm_at = now + .5
                self.release_since = self.release_kind = None
                self.previous = None
        else:
            self.release_since = self.release_kind = None

        cooldown = now < self.thumb_rearm_at
        if cooldown:
            self.thumb_status = f"ready in {self.thumb_rearm_at-now:.1f}s"
        else:
            self.thumb_status = ("lift to arm" if not self.thumb_armed else "pressing" if pressed else "ready")
        yaw = data["yaw"]
        if not lamp.on or yaw is None or (pressed and self.thumb_armed and not cooldown):
            self.previous = None
            return
        if self.previous is None or abs(angle_delta(yaw,self.previous)) > 65:
            self.previous = self.rotation = yaw
            self.filtered = 0.
            self.initial[self.locked] = lamp.brightness
            return
        self.previous = yaw
        shift = angle_delta(yaw,self.rotation)*self.sensitivity
        self.filtered += .35 * (shift-self.filtered)
        delta = max(0,abs(self.filtered)-5) * (1 if self.filtered >= 0 else -1)
        lamp.brightness = max(1,min(100,round(self.initial[self.locked]+delta)))

    def update(self, now, arms, lamps, finger_hands=None, *, lifted_arms=()):
        finger_hands = finger_hands or {}
        if self.two_finger_lock:
            self._update_two_finger_lock(now,finger_hands.get(self.arm),lamps)
            return
        if self.blocked:
            if now >= self.rearm_at:
                self.reset()
            return
        if self.locked == ALL_LAMPS:
            data = arms.get(self.arm)
            if data is None:
                self._pause(now)
                return
            hand,rotation = data.get("hand"),data.get("rotation")
            # Check the fist before using orientation or any remaining filter motion.
            if hand == "CLOSED_FIST":
                self._commit_global(now)
                return
            pose = data.get("global_sustain")
            level = data.get("global_level_sustain")
            if pose is False or level is False or any(side != self.arm for side in lifted_arms):
                self.last_seen = now
                self.paused = True
                self.previous = None
                self.rotation = self.filtered
                if self._release(now,"global_end"):
                    self.reset()
                return
            if pose is None or level is None or hand != "THREE_FINGERS" or not rotation_valid(rotation):
                self._pause(now)
                return
            self.last_seen = now
            self.paused = False
            self.release_kind = self.release_since = None
            source = data.get("rotation_source")
            if source != self.global_rotation_source:
                self.global_rotation_source = source
                self.previous = None
                self.rotation = self.filtered
            if self.previous is None:
                self.previous = rotation
                return
            step = rotation_step(rotation, self.previous)
            self.previous = rotation
            if step is None or abs(step) > 65:
                self.rotation = self.filtered
                return  # reject implausible single-frame orientation flips
            self.rotation += step
            limit = 110 / abs(self.sensitivity)
            self.rotation = max(-limit, min(limit, self.rotation))
            self.filtered += .35 * (self.rotation - self.filtered)
            delta = self.filtered * self.sensitivity
            shift = max(0, abs(delta)-5) * (1 if delta >= 0 else -1)
            for name, initial in self.initial.items():
                lamp = lamps.get(name)
                if lamp is None or not lamp.on:
                    continue
                lamp.brightness = max(1, min(100, round(initial + shift)))
            return
        overhead = [side for side,data in arms.items()
                    if lamps and data.get("toggle_pose") and data.get("toggle_hand") in
                    TOGGLE_HANDS + ("NOT_FIST","OPEN_HAND","POINTING")]
        raised = [side for side,data in arms.items()
                  if lamps and data.get("global_eligible") and global_hand_usable(data.get("hand"))
                  and rotation_valid(data.get("rotation"))]
        # Keep an in-progress hold through brief uncertainty; never count unseen time.
        if self.candidate and self.candidate[1] == TOGGLE_ALL:
            side = self.candidate[0]
            data = arms.get(side,{})
            sustain = data.get("toggle_sustain",data.get("toggle_pose"))
            hand = data.get("toggle_hand")
            if (not lamps or (self.toggle_last_seen is not None
                              and now-self.toggle_last_seen > self.toggle_grace)
                    or any(s != side for s in overhead+raised) or sustain is False
                    or hand in ("NOT_FIST","OPEN_HAND","POINTING")):
                self.candidate = None
                self._reset_toggle_hold()
            else:
                self._update_toggle_hold(now,side,sustain is True and hand in TOGGLE_HANDS,lamps)
                return
        key = None
        toggle_arms = [side for side in overhead if arms[side]["toggle_hand"] in TOGGLE_HANDS]
        if toggle_arms:
            # Only a second tracked arm in a global pose makes the gesture ambiguous.
            if len(overhead) == 1 and not any(side != toggle_arms[0] for side in raised):
                key = (toggle_arms[0],TOGGLE_ALL)
        finger_keys = [(side,data["target"]) for side,data in finger_hands.items()
                       if data["target"] in lamps]
        if key is None and len(finger_keys) == 1:
            key = finger_keys[0]
        elif not toggle_arms and not finger_keys and len(raised) == 1:
            side = raised[0]
            if (arms[side].get("global_level") and arms[side].get("hand") == "THREE_FINGERS"
                    and not any(other != side for other in lifted_arms)):
                key = (side,ALL_LAMPS)
        if key != self.candidate:
            self._reset_toggle_hold()
            self.candidate, self.since = key, now
        if key and key[1] == TOGGLE_ALL:
            self._update_toggle_hold(now,key[0],True,lamps)
            return
        hold = self.candidate_hold
        if key and now - self.since >= hold:
            self.arm, self.locked = key
            self.last_seen = now
            if self.arm in finger_hands:
                self.two_finger_lock = True
                data = finger_hands[self.arm]
                thumb = data["thumb"]
                if thumb is not None and thumb.raised:
                    self.thumb_reference, self.thumb_armed = thumb, True
                self.thumb_source = data.get("thumb_source")
                self._update_two_finger_lock(now,data,lamps)
                return
            self._begin(arms[self.arm],lamps)
