"""Local webcam prototype. No streaming, no lamp network calls."""
import argparse
import time
from math import isfinite, hypot
import urllib.request
from pathlib import Path

from geometry import (Gesture, Lamp, ALL_LAMPS, TOGGLE_ALL, TOGGLE_HANDS, DEFAULT_SELECTION_HOLD, DEFAULT_TOGGLE_HOLD,
                      arm_posture, arm_points_away_from_rest, camera_vertical,
                      overhead_arm, head_top_height, pointing_height_ok, distance, elbow_angle, target_for, DEFAULT_POINTING_TOLERANCE,
                      hand_state, toggle_observation, global_hand_state, global_hand_usable, dial_angle, axial_angle, match_hands,
                      anatomical_rotation, torso_frame, elbow_angle_3d, hand_large_enough,
                      two_finger_thumb, measure_thumb, palm_yaw)

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "pose_landmarker_lite.task"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
             "pose_landmarker_lite/float16/1/pose_landmarker_lite.task")
HAND_MODEL = ROOT / "hand_landmarker.task"
HAND_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
                  "hand_landmarker/float16/1/hand_landmarker.task")
HAND_EDGES = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
              (5,9),(9,10),(10,11),(11,12),(9,13),(13,14),(14,15),(15,16),
              (13,17),(17,18),(18,19),(19,20),(0,17)]
WINDOW = "Gesture Home - webcam prototype"
EDGES = [(11,12),(11,13),(13,15),(12,14),(14,16),(11,23),(12,24),
         (23,24),(23,25),(25,27),(24,26),(26,28)]
ARMS = {"left": (11,13,15), "right": (12,14,16)}
POSE_ANCHORS = (0,2,5,7,8,11,12,13,14,15,16,23,24,25,26)


def download_model():
    for path, url in ((MODEL, MODEL_URL), (HAND_MODEL, HAND_MODEL_URL)):
        if path.is_file():
            print("Model already present:", path)
            continue
        tmp = path.with_suffix(".part")
        try:
            urllib.request.urlretrieve(url, tmp)
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
        print("Model downloaded:", path)


def open_camera(cv2, args):
    camera = cv2.VideoCapture(args.camera)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError("Webcam inaccessible. Try --camera 1 and close Teams/Discord.")
    camera.set(cv2.CAP_PROP_FRAME_WIDTH,args.width)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT,{640:480,1280:720,1920:1080}[args.width])
    return camera


def lamp_labels(room):
    width,height = room.size
    points = room.camera_targets()
    ahead = {name: point for name,point in points.items() if point[2] > 0}
    projections = room.project(list(ahead.values())) if ahead else []
    positions = {name: (x/width,y/height) for name,(x,y) in zip(ahead,projections)
                 if 0 <= x < width and 0 <= y < height}
    outside = [name for name in points if name not in positions]
    columns = max(1,width//185)
    for i,name in enumerate(outside):
        row,column = divmod(i,columns)
        positions[name] = ((20+185*column)/width,(height-24-30*row)/height)
    return positions,set(outside)


def wrist_crop_hand(rgb, wrist, forearm_span, detect, *, hand_pixels=None):
    import cv2

    height,width = rgb.shape[:2]
    x,y = wrist
    radius = int(min(.18*min(width,height),max(22,.7*forearm_span)))
    if hand_pixels is not None:
        xs,ys = zip(*hand_pixels)
        span = max(max(xs)-min(xs),max(ys)-min(ys))
        radius = max(22,int(.8*span))
        x,y = int((min(xs)+max(xs))/2),int((min(ys)+max(ys))/2)
    left,top = max(0,x-radius),max(0,y-radius)
    crop = rgb[top:max(0,y+radius),left:max(0,x+radius)]
    h,w = crop.shape[:2]
    if min(h,w) < 16:
        return None
    scale = max(1.,224/max(h,w))
    result = detect(cv2.resize(crop,None,fx=scale,fy=scale,interpolation=cv2.INTER_LINEAR))
    if len(result.hand_landmarks) != 1 or len(result.hand_world_landmarks) != 1:
        return None
    pixels = [(left+p.x*w,top+p.y*h) for p in result.hand_landmarks[0]]
    if not pixels or distance(wrist,pixels[0]) > max(8,.45*radius):
        return None
    world = [(p.x,p.y,p.z) for p in result.hand_world_landmarks[0]]
    return pixels,world


def retry_toggle_hand(rgb, wrist, forearm_span, detect, minimum):
    hand = wrist_crop_hand(rgb,wrist,forearm_span,detect)
    return toggle_observation(*hand,minimum) if hand is not None else None


def visible_landmark(point, confidence):
    return (point.visibility is not None and point.visibility >= confidence
            and 0 <= point.x <= 1 and 0 <= point.y <= 1)


def pose_arms_near_hands(result, hands, width, height, confidence):
    if not result.pose_landmarks:
        return set()
    marks = result.pose_landmarks[0]
    wrists = {side: ((marks[r].x*width,marks[r].y*height),30.)
              for side,(s,e,r) in ARMS.items()
              if all(visible_landmark(marks[i],confidence) for i in (s,e,r))}
    return set(match_hands(wrists,[hand[0] for hand in hands]))


def recover_partial_pose(rgb, hands, confidence, detect):
    height,width = rgb.shape[:2]
    result = detect(rgb)
    matched = pose_arms_near_hands(result,hands,width,height,confidence)
    if matched:
        return result,matched
    # Leave more room toward the center of the image for the shoulder and torso.
    for hand in sorted(hands,key=lambda p:distance(p[0],p[9]),reverse=True):
        x,y = hand[0]
        span = int(max(.55*min(width,height),11*distance(hand[0],hand[9])))
        x_fraction = .30 if x < width/2 else .70
        for width_hint,height_hint,y_fraction in ((span,span,.55),(int(.85*width),int(.75*height),.25)):
            w,h = min(width_hint,width),min(height_hint,height)
            if (w,h) == (width,height):
                continue
            left = max(0,min(width-w,int(x-w*x_fraction)))
            top = max(0,min(height-h,int(y-h*y_fraction)))
            result = detect(rgb[top:top+h,left:left+w].copy())
            for landmarks in result.pose_landmarks:
                for point in landmarks:
                    point.x = (left+point.x*w)/width
                    point.y = (top+point.y*h)/height
                    point.z *= w/width
            matched = pose_arms_near_hands(result,hands,width,height,confidence)
            if matched:
                return result,matched
    return None,set()


def keep_global_arm(result, matched, expected, last_wrist, width, height):
    if expected is None or expected in matched or len(matched) != 1 or last_wrist is None:
        return False
    side, = matched
    marks = result.pose_landmarks[0]
    wrist = marks[ARMS[side][2]]
    if distance(last_wrist,(wrist.x*width,wrist.y*height)) > max(18,.07*min(width,height)):
        return False
    # A recovered half-body can be labeled as the opposite side by the pose model.
    for group in (result.pose_landmarks,result.pose_world_landmarks):
        for landmarks in group:
            for left,right in ((11,12),(13,14),(15,16),(23,24)):
                landmarks[left],landmarks[right] = landmarks[right],landmarks[left]
    return True


def run(args):
    import cv2
    import mediapipe as mp

    room = None
    if args.room:
        from pointing3d import Room, coordinates, spatial_target

        room = Room.load(args.room)
    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.6,
        min_pose_presence_confidence=0.6,
        min_tracking_confidence=0.6,
    )
    partial_pose_options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,num_poses=1,
        min_pose_detection_confidence=.25,min_pose_presence_confidence=.30,
    )
    hand_options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(HAND_MODEL)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=2, min_hand_detection_confidence=.6,
        min_hand_presence_confidence=.6, min_tracking_confidence=.6,
    )
    crop_options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(HAND_MODEL)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_hands=1, min_hand_detection_confidence=.5, min_hand_presence_confidence=.5,
    )
    lamps, targets = {}, {}
    gesture = Gesture(hold=args.hold, sensitivity=args.sensitivity, reverse=args.reverse_rotation, global_hold=args.global_hold, toggle_hold=args.toggle_hold, toggle_grace=args.toggle_grace)
    frame_size = [0, 0]
    counter = 0
    pending_lamp, distance_text, room_error = None, "", ""
    distance_guess, room_notice = None, ""
    placing_coordinates = False
    outside_lamps = set()
    manual = room is not None and room.world_pose is not None
    if room and room.targets:
        targets,outside_lamps = lamp_labels(room)
        lamps = {name: Lamp() for name in room.targets}
        counter = max(int(name[1:]) for name in room.targets)
    mirror = not args.no_mirror and room is None
    camera_up = room.world_pose[0][:,2] if manual else camera_vertical(args.camera_tilt)
    last_ts = -1
    had_body_frame = False
    dim_in_camera = False
    global_used_partial = False
    last_global_wrist = None
    last_global_seen = None
    fps = 0.0
    last_time = time.monotonic()

    def mouse(event, x, y, flags, userdata):
        nonlocal counter, pending_lamp, distance_text, room_error, distance_guess, room_notice
        nonlocal placing_coordinates, targets, outside_lamps
        if event == cv2.EVENT_LBUTTONDOWN and frame_size[0] and 0 <= x < frame_size[0] and 0 <= y < frame_size[1]:
            if room:
                pending_lamp, distance_text, room_error = (x,y), "", ""
                distance_guess = room.estimated_distance(pending_lamp)
                room_notice = ""
                placing_coordinates = False
                gesture.reset()
                return
            gesture.reset()
            counter += 1
            name = f"L{counter}"
            # Store normalized coordinates; geometry works in actual pixels.
            targets[name] = (x/frame_size[0], y/frame_size[1])
            lamps[name] = Lamp()
        if event == cv2.EVENT_RBUTTONDOWN and targets:
            gesture.reset()
            name = min(targets, key=lambda n: distance(
                (x,y), (targets[n][0]*frame_size[0],targets[n][1]*frame_size[1])))
            p = targets[name]
            if distance((x,y),(p[0]*frame_size[0],p[1]*frame_size[1])) < 45:
                if room:
                    try:
                        room.save({key: value for key,value in room.targets.items() if key != name})
                        room_error = ""
                    except (OSError,ValueError) as error:
                        room_error = str(error)
                        return
                    targets,outside_lamps = lamp_labels(room)
                else:
                    targets.pop(name)
                lamps.pop(name)

    def label(frame, text, x, y, color=(240,240,240)):
        cv2.putText(frame, text, (int(x),int(y)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.48, (15,15,15), 3, cv2.LINE_AA)
        cv2.putText(frame, text, (int(x),int(y)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.48, color, 1, cv2.LINE_AA)

    cap = open_camera(cv2,args)
    try:
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(WINDOW, mouse)
        with (mp.tasks.vision.PoseLandmarker.create_from_options(options) as model,
              mp.tasks.vision.PoseLandmarker.create_from_options(partial_pose_options) as partial_model,
              mp.tasks.vision.HandLandmarker.create_from_options(hand_options) as hand_model,
              mp.tasks.vision.HandLandmarker.create_from_options(crop_options) as crop_model):
            def detect_crop(rgb):
                return crop_model.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb))

            def detect_partial(rgb):
                return partial_model.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb))

            while True:
                ok, frame = cap.read()
                if not ok:
                    print("Webcam disconnected or frame unavailable.")
                    break
                if mirror:
                    frame = cv2.flip(frame, 1)
                h,w = frame.shape[:2]
                if room and (w,h) != room.size:
                    raise ValueError(f"Room calibrated at {room.size[0]}x{room.size[1]}, camera delivered {w}x{h}. Use the same camera and resolution.")
                frame_size[:] = [w,h]
                now = time.monotonic()
                dt = max(0.001, now-last_time)
                last_time = now
                fps = 0.9*fps + 0.1/dt if fps else 1/dt
                # monotonic timestamps, even if consecutive frames arrive in same ms
                ts = max(last_ts+1, int(now*1000))
                last_ts = ts
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = model.detect_for_video(image, ts)
                hand_result = hand_model.detect_for_video(image, ts)
                hand_pixels = [[(p.x*w,p.y*h) for p in hand] for hand in hand_result.hand_landmarks]
                hand_world = [[(p.x,p.y,p.z) for p in hand] for hand in hand_result.hand_world_landmarks]
                observed_hands = [hand for hand in hand_pixels if hand_large_enough(hand,8)]
                recovered_arms = set()
                pose_confidence = args.confidence
                matched_arms = pose_arms_near_hands(result,observed_hands,w,h,args.confidence) if observed_hands else set()
                if observed_hands and not matched_arms:
                    partial_confidence = min(args.confidence,.38)
                    recovered,recovered_arms = recover_partial_pose(rgb,observed_hands,partial_confidence,detect_partial)
                    if recovered is not None:
                        result,pose_confidence = recovered,partial_confidence
                        matched_arms = recovered_arms
                expected_arm = gesture.global_tracking_arm
                if expected_arm is None:
                    global_used_partial = False
                    last_global_wrist = last_global_seen = None
                global_used_partial = global_used_partial or bool(recovered_arms)
                if (global_used_partial and last_global_seen is not None and now-last_global_seen <= gesture.loss
                        and keep_global_arm(result,matched_arms,expected_arm,last_global_wrist,w,h)):
                    if recovered_arms:
                        recovered_arms = {expected_arm}
                points = {k:(int(p[0]*w),int(p[1]*h)) for k,p in targets.items()}
                spatial_lamps = room.camera_targets() if room else {}
                arms = {}
                wrists = {}
                body = None
                pose_world = None
                finite_world = set()
                camera_pose = None
                camera_arms = {}
                up3d = camera_up
                global_up = camera_up
                head3d, torso3d = None, None
                if result.pose_landmarks:
                    lm = result.pose_landmarks[0]
                    def visible(i, confidence=None):
                        return visible_landmark(lm[i],pose_confidence if confidence is None else confidence)
                    def px(i):
                        return (int(lm[i].x*w), int(lm[i].y*h))
                    # The far shoulder can still provide a reference from the side.
                    torso_conf = min(args.confidence,.30)
                    shoulders = [i for i in (11,12) if visible(i,torso_conf)]
                    hips = [i for i in (23,24) if visible(i,torso_conf)]
                    face = [i for i in range(1,9) if visible(i,torso_conf)]
                    hips3d, face3d = [], []
                    if result.pose_world_landmarks:
                        pose_world = [(p.x,p.y,p.z) for p in result.pose_world_landmarks[0]]
                        finite_world = {i for i,p in enumerate(pose_world) if all(isfinite(x) for x in p)}
                        if room and targets and not recovered_arms:
                            anchors = [i for i in POSE_ANCHORS if i in finite_world and visible(i)]
                            camera_pose = room.pose_transform([pose_world[i] for i in anchors],
                                                              [(lm[i].x*w,lm[i].y*h) for i in anchors])
                        shoulders3d = [pose_world[i] for i in shoulders if i in finite_world]
                        hips3d = [pose_world[i] for i in hips if i in finite_world]
                        face3d = [pose_world[i] for i in face if i in finite_world]
                        up_vectors = [tuple(a-b for a,b in zip(pose_world[s],pose_world[hip]))
                                      for s,hip in ((11,23),(12,24))
                                      if s in shoulders and hip in hips and {s,hip} <= finite_world]
                        if up_vectors:
                            up = tuple(sum(axis)/len(up_vectors) for axis in zip(*up_vectors))
                            length = hypot(*up)
                            if length >= .08:
                                torso3d = length
                                if len(shoulders3d) == 2:
                                    body = torso_frame(*shoulders3d,up)
                                up3d = body[1] if body else tuple(x/length for x in up)
                        if torso3d is None and len(shoulders3d) == 2:
                            width3d = hypot(*(a-b for a,b in zip(*shoulders3d)))
                            if width3d >= .08:
                                torso3d = 1.25*width3d
                        if not (manual or args.camera_tilt or recovered_arms):
                            global_up = up3d
                        if torso3d is not None and shoulders3d:
                            center3d = tuple(sum(axis)/len(shoulders3d) for axis in zip(*shoulders3d))
                            head3d = head_top_height(center3d,global_up,torso3d,face3d)
                    scales = [distance(px(s),px(hip)) for s,hip in ((11,23),(12,24))
                              if visible(s,.3) and visible(hip,.3)]
                    if not scales and all(visible(i,.3) for i in (11,12)):
                        scales = [1.25*distance(px(11),px(12))]
                    torso_scale = max([30.,*scales])
                    shoulders2d = [px(i) for i in shoulders]
                    shoulder_center2d = (tuple(sum(v[k] for v in shoulders2d)/len(shoulders2d) for k in range(2))
                                         if shoulders2d else None)
                    head2d = head_top_height(shoulder_center2d,(0.,-1.),torso_scale,[px(i) for i in face])
                    for a,b in EDGES:
                        if visible(a) and visible(b):
                            cv2.line(frame,px(a),px(b),(180,180,180),2)
                    for i in {i for edge in EDGES for i in edge}:
                        if visible(i):
                            cv2.circle(frame,px(i),4,(220,160,40),-1)
                    for side,(s,e,r) in ARMS.items():
                        if recovered_arms and side not in recovered_arms:
                            continue
                        active = (gesture.locked is not None and gesture.arm == side
                                  or gesture.blocked and gesture.blocked_arm == side
                                  or gesture.candidate == (side,TOGGLE_ALL))
                        wrist_conf = min(pose_confidence,.45) if active else pose_confidence
                        if not all(visible(i,wrist_conf) for i in (e,r)):
                            continue
                        elbow, wrist = px(e),px(r)
                        forearm_span = distance(elbow,wrist)
                        shoulder = px(s) if visible(s,wrist_conf) else None
                        angle = elbow_angle(shoulder,elbow,wrist) if shoulder else 180.
                        world_arm = None
                        if shoulder is not None and {s,e,r} <= finite_world:
                            points3d = (pose_world[s],pose_world[e],pose_world[r])
                            angle3d = elbow_angle_3d(*points3d)
                            if angle3d is not None and isfinite(angle3d):
                                angle = angle3d
                                world_arm = points3d
                        # Pixel heights are only a fallback for a level camera.
                        if (args.camera_tilt or manual) and world_arm is None:
                            continue
                        eligible = False
                        global_eligible, global_sustain = False, None
                        toggle_pose, toggle_sustain = False, None
                        if shoulder is not None:
                            global_eligible, global_sustain, _ = arm_posture(
                                (shoulder,elbow,wrist),angle,world_arm,global_up)
                            if world_arm is not None:
                                s3,e3,r3 = world_arm
                                # shortcut: use upper-arm proportions until torso calibration is available.
                                scale = torso3d or 1.6*hypot(*(a-b for a,b in zip(s3,e3)))
                                head = head3d if head3d is not None else head_top_height(s3,global_up,scale,face3d)
                                height_ok = pointing_height_ok(s3,r3,hips3d,up3d,scale)
                                overhead_args = (r3,angle,global_up,head,scale)
                            else:
                                height_ok = pointing_height_ok(shoulder,wrist,[px(i) for i in hips],(0.,-1.),torso_scale)
                                overhead_args = (wrist,angle,(0.,-1.),head2d,torso_scale)
                            eligible = not recovered_arms and height_ok and angle >= args.angle and forearm_span >= 15
                            toggle_pose = overhead_arm(*overhead_args) is True
                            toggle_sustain = overhead_arm(*overhead_args,relaxed=True)
                        name = target_for(elbow,wrist,points,args.tolerance) if eligible else None
                        if room:
                            name, eligible = None, False
                            if world_arm is not None and camera_pose is not None:
                                observed = [(lm[i].x*w,lm[i].y*h) for i in (s,e,r)]
                                camera_arm = room.arm_in_camera(world_arm,observed,camera_pose)
                                if camera_arm is not None:
                                    camera_arms[side] = camera_arm
                                    eligible = (angle >= args.angle
                                                and arm_points_away_from_rest(world_arm[0],world_arm[2],up3d))
                                    if eligible:
                                        name = spatial_target(*camera_arm[1:],spatial_lamps,args.tolerance)
                        arms[side] = dict(angle=angle,target=name,eligible=eligible,
                                          global_eligible=global_eligible,global_sustain=global_sustain,
                                          toggle_pose=toggle_pose,toggle_sustain=toggle_sustain,
                                          forearm_span=forearm_span)
                        if side in camera_arms:
                            camera_arm = camera_arms[side]
                            arms[side].update(spatial=True,upper_arm=camera_arm[1]-camera_arm[0])
                        wrists[side] = (wrist,torso_scale)
                        color = ((255,200,80) if toggle_pose else (80,230,80) if name
                                 else (60,180,255) if eligible else (160,160,160))
                        if shoulder:
                            cv2.line(frame,shoulder,elbow,color,3)
                        cv2.line(frame,elbow,wrist,color,3)
                        label(frame,f"{side} {angle:.0f} deg" + (" ALL ON/OFF" if toggle_pose else ""),
                              wrist[0]+5,wrist[1]-8,color)
                        if room is None and eligible and not toggle_pose:
                            dx,dy = wrist[0]-elbow[0],wrist[1]-elbow[1]
                            length = max(1,forearm_span)
                            end = (int(wrist[0]+dx/length*2*w),int(wrist[1]+dy/length*2*w))
                            cv2.line(frame,wrist,end,color,2,cv2.LINE_AA)
                if recovered_arms:
                    body = None
                has_body_frame = body is not None
                body_frame_changed = has_body_frame != had_body_frame
                dim_frame_changed = False
                if gesture.locked == ALL_LAMPS:
                    # Once the torso is lost, stay in camera coordinates until this adjustment ends.
                    using_camera = dim_in_camera or not (has_body_frame and had_body_frame)
                    dim_frame_changed = using_camera and not dim_in_camera and had_body_frame
                    dim_in_camera = using_camera
                else:
                    dim_in_camera = False
                had_body_frame = has_body_frame
                matches = match_hands(wrists, [p[0] for p in hand_pixels])
                finger_hands = {}
                finger_indices = set()
                if lamps and not gesture.blocked and (gesture.locked is None or gesture.two_finger_lock):
                    hand_labels = [h[0].category_name if h else None for h in hand_result.handedness]
                    sides = {i:side for side,i in matches.items()}
                    for i,(pixels,world,hand_label) in enumerate(zip(hand_pixels,hand_world,hand_labels)):
                        if not hand_label or hand_labels.count(hand_label) != 1 or not hand_large_enough(pixels,8):
                            continue
                        key = f"fingers:{hand_label}"
                        if gesture.two_finger_lock and key != gesture.arm:
                            continue
                        holding = gesture.two_finger_lock
                        pointing,thumb = two_finger_thumb(world,pixels=pixels,holding=holding)
                        source = "frame"
                        if pointing or holding or not hand_large_enough(pixels,args.min_hand_pixels):
                            crop = wrist_crop_hand(rgb,tuple(map(int,pixels[0])),
                                                   3*distance(pixels[0],pixels[9]),detect_crop,hand_pixels=pixels)
                            if crop is not None and hand_large_enough(crop[0],8):
                                recovered_pointing,recovered_thumb = two_finger_thumb(crop[1],pixels=crop[0],holding=holding)
                                if pointing and recovered_thumb is None:
                                    recovered_thumb = measure_thumb(crop[1])
                                keep_frame = holding and gesture.thumb_armed and gesture.thumb_source == "frame" and thumb is not None
                                if (not keep_frame and recovered_thumb is not None
                                        and all(0 <= x < w and 0 <= y < h for x,y in crop[0][2:5])):
                                    thumb,source = recovered_thumb,"crop"
                                if recovered_pointing and not pointing:
                                    (pixels,world),pointing = crop,True
                        if not pointing:
                            continue
                        finger_indices.add(i)
                        if source == "frame" and any(not (0 <= x < w and 0 <= y < h) for x,y in pixels[2:5]):
                            thumb = None
                        base = tuple((a+b)/2 for a,b in zip(pixels[5],pixels[9]))
                        tip = tuple((a+b)/2 for a,b in zip(pixels[8],pixels[12]))
                        name = gesture.locked if gesture.two_finger_lock else None
                        if name is None and room:
                            camera_arm = camera_arms.get(sides.get(i))
                            ray = room.two_finger_ray(pixels,world,camera_arm[2] if camera_arm is not None else None)
                            if ray is not None:
                                name = spatial_target(*ray,spatial_lamps,args.tolerance)
                        elif name is None:
                            name = target_for(base,tip,points,args.tolerance,min_span=6)
                        finger_hands[key] = dict(target=name,thumb=thumb,thumb_source=source,yaw=palm_yaw(world,camera_up))
                        color = (80,230,80) if name else (60,180,255)
                        cv2.line(frame,tuple(map(int,base)),tuple(map(int,tip)),color,2,cv2.LINE_AA)
                        label(frame,f"TWO FINGERS | {name or 'aim'}",tip[0]+5,tip[1]-8,color)
                for side, i in matches.items():
                    if i >= len(hand_world):
                        continue
                    p = hand_pixels[i]
                    if arms[side]["toggle_sustain"]:
                        arms[side]["toggle_hand"] = toggle_observation(p,hand_world[i],args.min_hand_pixels)
                    if i in finger_indices:
                        arms[side].update(eligible=False,global_eligible=False)
                    if not hand_large_enough(p,args.min_hand_pixels):
                        if not arms[side]["toggle_sustain"]:
                            label(frame,"HAND TOO SMALL",p[0][0]+5,p[0][1]+18)
                        continue
                    local_hand = hand_state(hand_world[i])
                    if side in camera_arms and local_hand == "POINTING":
                        ray = room.index_ray(p,hand_world[i],camera_arms[side][2])
                        if ray is not None:
                            name = spatial_target(*ray,spatial_lamps,args.tolerance)
                            arms[side].update(target=name,eligible=name is not None)
                            if name is not None and gesture.locked is None:
                                arms[side]["global_eligible"] = False
                    # In global mode, only distinguish a fist from a usable non-fist.
                    global_arm = (gesture.locked == ALL_LAMPS and gesture.arm == side
                                  or gesture.locked is None and arms[side]["global_eligible"]
                                  or gesture.blocked_global and gesture.blocked_arm == side)
                    state = global_hand_state(hand_world[i]) if global_arm else local_hand
                    rotation = None
                    if (global_arm and global_hand_usable(state) and not gesture.blocked
                            or not global_arm and state == "OPEN_HAND"):
                        if args.rotation_mode == "dial":
                            rotation = dial_angle(p)
                        elif args.rotation_mode == "axial":
                            rotation = axial_angle(hand_world[i])
                        else:
                            _,e,r = ARMS[side]
                            global_dim = gesture.locked == ALL_LAMPS and gesture.arm == side
                            changed = dim_frame_changed if global_dim else gesture.locked and body_frame_changed
                            if {e,r} <= finite_world and not changed:
                                basis = None if global_dim and dim_in_camera else body
                                rotation = anatomical_rotation(hand_world[i],pose_world[e],pose_world[r],basis)
                    arms[side].update(hand=state, rotation=rotation)
                    color = ((220,100,255) if global_arm else
                             (100,235,100) if state == "OPEN_HAND" else (255,180,90))
                    for a,b in HAND_EDGES:
                        cv2.line(frame,tuple(map(int,p[a])),tuple(map(int,p[b])),color,2,cv2.LINE_AA)
                    for point in p:
                        cv2.circle(frame,tuple(map(int,point)),3,color,-1)
                    hand_label = (("ALL: fist closed" if state == "CLOSED_FIST" else
                                   "ALL: hand uncertain" if state == "UNKNOWN" else "ALL: ready")
                                  if global_arm else state)
                    if not arms[side]["toggle_sustain"]:
                        label(frame,hand_label, p[0][0]+5,p[0][1]+18,color)
                if not arms:
                    for hand in observed_hands:
                        x,y = hand[0]
                        label(frame,"HAND SEEN - show shoulder and elbow",x+5,y+18,(255,200,80))
                overhead = [side for side,data in arms.items() if data["toggle_sustain"]]
                if (len(overhead) == 1 and lamps and gesture.locked is None and not gesture.blocked
                        and pending_lamp is None and not placing_coordinates):
                    side = overhead[0]
                    data = arms[side]
                    has_pose = data["toggle_pose"] or gesture.candidate == (side,TOGGLE_ALL)
                    if has_pose and data.get("toggle_hand") in (None,"UNKNOWN"):
                        retry = retry_toggle_hand(rgb,wrists[side][0],data["forearm_span"],detect_crop,args.min_hand_pixels)
                        if retry is not None:
                            data["toggle_hand"] = retry
                for side in overhead:
                    hand = arms[side].get("toggle_hand")
                    x,y = wrists[side][0]
                    hand_label = {"CLOSED_FIST":"ALL: fist closed", "SHAKA":"ALL: shaka",
                                  "UNKNOWN":"ALL: hand uncertain"}.get(hand,"ALL: show fist or shaka")
                    label(frame,hand_label,x+5,y+18,(255,200,80))
                if pending_lamp is None and not placing_coordinates:
                    gesture.update(now,arms,lamps,finger_hands)
                active_arm = gesture.global_tracking_arm
                if active_arm in matches or (active_arm in arms and arms[active_arm].get("toggle_hand") in TOGGLE_HANDS):
                    last_global_wrist,last_global_seen = wrists[active_arm][0],now
                for name,p in points.items():
                    lamp = lamps[name]
                    locked = gesture.locked in (name,ALL_LAMPS)
                    candidate = gesture.candidate and gesture.candidate[1] in (name,ALL_LAMPS,TOGGLE_ALL)
                    toggle_candidate = candidate and gesture.candidate[1] == TOGGLE_ALL
                    color = ((255,200,80) if toggle_candidate else (70,235,70) if locked or candidate
                             else (0,210,255) if lamp.on else (180,180,180))
                    fill = (0,int(lamp.brightness*1.9),int(lamp.brightness*2.55)) if lamp.on else (45,45,45)
                    cv2.circle(frame,p,13,fill,-1)
                    cv2.circle(frame,p,18,color,3)
                    name_label = f"{name} (offscreen)" if name in outside_lamps else name
                    label(frame,f"{name_label} {'ON' if lamp.on else 'OFF'} {lamp.brightness}%",p[0]+20,p[1],color)
                if gesture.toggle_committed:
                    result = "ON" if gesture.toggle_result else "OFF"
                    status = f"ALL {result} - ready in {gesture.rearm_at-now:.1f}s"
                elif gesture.global_committed:
                    status = "ALL SAVED - rearming"
                elif gesture.paused:
                    status = f"PAUSED {gesture.locked} - show {'hand' if gesture.two_finger_lock else 'hand and arm'}"
                elif gesture.two_finger_lock:
                    status = f"LOCK {gesture.locked} | thumb: {gesture.thumb_status}"
                    status += " | swing wrist: dim" if lamps[gesture.locked].on else " | lamp off"
                elif gesture.adjusting:
                    if gesture.locked == ALL_LAMPS:
                        levels = [lamps[n].brightness for n in gesture.initial if n in lamps and lamps[n].on]
                        status = (f"ROTATE ALL | {len(levels)} lit | {min(levels)}-{max(levels)}% | close fist to save"
                                  if levels else "ALL OFF | close fist to exit")
                    elif lamps[gesture.locked].on:
                        status = f"ROTATE {gesture.locked} | {lamps[gesture.locked].brightness}% | close fist to stop"
                    else:
                        status = f"{gesture.locked} OFF | close fist to exit"
                elif gesture.locked:
                    status = f"LOCK {gesture.locked} - open hand to dim / bend to toggle"
                elif gesture.blocked:
                    status = ("Tracking lost - lower active arm" if gesture.blocked_global
                              else "Tracking lost - release gesture or close fist")
                elif gesture.candidate:
                    progress = min(100,int(100*(now-gesture.since)/gesture.candidate_hold))
                    status = (f"ALL ON/OFF: {gesture.toggle_prompt}" if gesture.candidate[1] == TOGGLE_ALL
                              else f"Selecting {gesture.candidate[1]}: {progress}%")
                else:
                    status = "Point: lamp | Bent arm: dim all | Raised arm + fist or shaka: ON/OFF all"
                if placing_coordinates:
                    status = f"Lamp X Y Z above floor (m): {distance_text}_ | Enter: save"
                elif pending_lamp is not None:
                    cv2.circle(frame,pending_lamp,10,(0,210,255),2,cv2.LINE_AA)
                    if manual:
                        status = f"Lamp height above floor (m): {distance_text}_ | Enter: save"
                    elif distance_guess is not None:
                        if room.depth_check.get("verified"):
                            status = f"Depth {distance_guess:.2f} m | Enter: use or type distance: {distance_text}_"
                        else:
                            status = f"Depth {distance_guess:.2f} m | Type measured distance: {distance_text}_"
                    else:
                        status = f"Distance from camera (m): {distance_text}_ | Enter: save | Esc: cancel"
                elif room and lamps and camera_pose is None and not (gesture.blocked or gesture.locked or gesture.candidate):
                    status = "3D pointing: aim with two fingers or show more of the upper body"
                if room_notice and not (gesture.blocked or gesture.locked or gesture.candidate):
                    status = room_notice
                if room_error:
                    status = room_error
                cv2.rectangle(frame,(0,0),(w,48),(22,22,22),-1)
                label(frame,f"{fps:.1f} FPS | {status}",8,18)
                controls = "Left click: lamp | P: lamp by coordinates | Right click: remove | Q: quit" if manual else "Left click: lamp | Right click: remove | C: clear | Q: quit"
                label(frame,controls,8,39)
                cv2.imshow(WINDOW,frame)
                key = cv2.waitKey(1)&0xff
                if key == ord("q") or cv2.getWindowProperty(WINDOW,cv2.WND_PROP_VISIBLE) < 1:
                    break
                if pending_lamp is not None or placing_coordinates:
                    if key == 27:
                        pending_lamp, distance_text, room_error = None, "", ""
                        placing_coordinates = False
                    elif key in (10,13):
                        try:
                            depth_check, notice = room.depth_check, ""
                            if placing_coordinates:
                                point = coordinates(distance_text)
                                if point[2] < 0:
                                    raise ValueError("Enter a Z height at or above the floor")
                            elif manual:
                                point = room.target_at_height(pending_lamp,float(distance_text.replace(",",".")))
                            elif distance_text:
                                measured = float(distance_text.replace(",","."))
                                point = room.place_target(pending_lamp,measured)
                                depth_check, notice = room.check_distance(pending_lamp,measured)
                            elif distance_guess is not None and depth_check.get("verified"):
                                point = room.place_target(pending_lamp,distance_guess)
                            else:
                                raise ValueError("Type the measured distance from the lens in meters.")
                            name = f"L{counter+1}"
                            room.save({**room.targets,name:point},depth_check)
                        except (OSError,ValueError) as error:
                            room_error = str(error)
                        else:
                            counter += 1
                            targets,outside_lamps = lamp_labels(room)
                            lamps[name] = Lamp()
                            pending_lamp, distance_text, room_error = None, "", ""
                            placing_coordinates = False
                            room_notice = notice
                    elif key in (8,127):
                        distance_text, room_error = distance_text[:-1], ""
                    elif key in (b"0123456789.,- " if placing_coordinates else b"0123456789.,") and len(distance_text) < 40:
                        distance_text, room_error = distance_text+chr(key), ""
                    continue
                if key == 27:
                    break
                if manual and key == ord("p"):
                    placing_coordinates, distance_text, room_error, room_notice = True, "", "", ""
                    gesture.reset()
                if key == ord("c"):
                    if room:
                        try:
                            room.save({},depth_check={})
                            room_error, room_notice = "", ""
                        except (OSError,ValueError) as error:
                            room_error = str(error)
                            continue
                    targets.clear()
                    outside_lamps.clear()
                    lamps.clear()
                    gesture.reset()
                    counter = 0
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera",type=int,default=0)
    parser.add_argument("--camera-tilt",type=float,default=0.,help="Downward camera tilt in degrees from horizontal (0 to 90).")
    room_options = parser.add_mutually_exclusive_group()
    room_options.add_argument("--calibrate-camera",type=Path,metavar="ROOM_JSON",help="Capture a checkerboard calibration for a new room file.")
    room_options.add_argument("--calibrate-points",type=Path,metavar="ROOM_JSON",help="Calibrate the fixed camera using measured room coordinates.")
    room_options.add_argument("--estimate-room",type=Path,metavar="ROOM_JSON",help="Estimate focal length and depth locally from one webcam frame.")
    room_options.add_argument("--room",type=Path,metavar="ROOM_JSON",help="Use calibrated 3D pointing and persistent lamp positions.")
    optics = parser.add_mutually_exclusive_group()
    optics.add_argument("--horizontal-fov",type=float,metavar="DEGREES",help="Initial horizontal field of view for --calibrate-points.")
    optics.add_argument("--intrinsics",type=Path,metavar="ROOM_JSON",help="Reuse the camera optics of a room file with --calibrate-points.")
    parser.add_argument("--width",type=int,choices=[640,1280,1920],default=640)
    parser.add_argument("--hold",type=float,default=DEFAULT_SELECTION_HOLD,
                        help="Seconds to hold before selecting one lamp (default: %(default)s).")
    parser.add_argument("--toggle-hold",type=float,default=DEFAULT_TOGGLE_HOLD,help="Verified seconds holding a fist or shaka overhead (default: %(default)s).")
    parser.add_argument("--toggle-grace",type=float,default=.35,help="Maximum tolerated uncertainty; paused time does not count.")
    parser.add_argument("--global-hold",type=float,default=0.5,help="Seconds to hold raised bent-arm pose.")
    parser.add_argument("--angle",type=float,default=150)
    parser.add_argument("--tolerance",type=float,default=DEFAULT_POINTING_TOLERANCE,
                        help="Maximum angle from the pointing direction in degrees (default: %(default)s).")
    parser.add_argument("--confidence",type=float,default=0.6)
    parser.add_argument("--no-mirror",action="store_true")
    parser.add_argument("--rotation-mode",choices=["anatomical","dial","axial"],default="anatomical")
    parser.add_argument("--min-hand-pixels",type=int,default=16,help="Minimum visible palm extent in camera pixels.")
    parser.add_argument("--sensitivity",type=float,default=1.0,help="Brightness points per degree.")
    parser.add_argument("--reverse-rotation",action="store_true")
    parser.add_argument("--download-model",action="store_true",help="Download the official model once, then exit.")
    args = parser.parse_args()
    if not 0 <= args.camera_tilt <= 90:
        parser.error("--camera-tilt must be between 0 and 90 degrees.")
    if args.horizontal_fov is not None and not 0 < args.horizontal_fov < 180:
        parser.error("--horizontal-fov must be between 0 and 180 degrees, exclusive.")
    if bool(args.calibrate_points) != (args.horizontal_fov is not None or args.intrinsics is not None):
        parser.error("--calibrate-points requires --horizontal-fov or --intrinsics.")
    if not 8 <= args.min_hand_pixels <= 100 or not 0 < args.sensitivity <= 10 or not .5 <= args.toggle_hold <= 10 or not 0 < args.toggle_grace <= 1 or not 0 < args.global_hold <= 10 or args.hold <= 0 or not 0 < args.angle <= 180 or not 0 < args.tolerance < 90 or not 0 <= args.confidence <= 1:
        parser.error("Invalid detection settings.")
    if args.download_model:
        download_model()
        return
    setup_path = args.calibrate_camera or args.estimate_room or args.calibrate_points
    if setup_path:
        import cv2

        if setup_path.exists():
            parser.error("The room file already exists. Choose a new room file.")
        setup_options = {}
        if args.estimate_room:
            from room_depth import capture_room_depth as setup_room
        elif args.calibrate_points:
            from pointing3d import Room
            from room_calibration import capture_room_points as setup_room

            try:
                setup_options = dict(horizontal_fov=args.horizontal_fov,
                                     intrinsics=Room.load(args.intrinsics) if args.intrinsics else None)
            except ValueError as error:
                parser.error(str(error))
        else:
            from pointing3d import calibrate_room as setup_room

            print("Print this checkerboard and place it in front of the webcam:",ROOT / "calibration-board.svg")
        camera = open_camera(cv2,args)
        try:
            if setup_room(setup_path,camera,**setup_options):
                print("Room saved:",setup_path)
        except (OSError,ValueError) as error:
            parser.error(str(error))
        finally:
            camera.release()
        return
    if not MODEL.is_file() or not HAND_MODEL.is_file():
        parser.error("Model missing. First run: python main.py --download-model")
    run(args)


if __name__ == "__main__":
    main()
