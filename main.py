"""Local webcam prototype. No streaming, no lamp network calls."""
import argparse
import time
from math import isfinite, hypot
import urllib.request
from pathlib import Path

from geometry import (Gesture, Lamp, ALL_LAMPS, TOGGLE_ALL, raised_arm, overhead_arm, head_top_height, arm_rest, distance, elbow_angle, target_for,
                      hand_state, toggle_hand_state, global_hand_state, global_hand_usable, dial_angle, axial_angle, match_hands,
                      anatomical_rotation, torso_frame, elbow_angle_3d, hand_large_enough)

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
ARMS = {"left": (11,13,15,23), "right": (12,14,16,24)}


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


def run(args):
    import cv2
    import mediapipe as mp

    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.6,
        min_pose_presence_confidence=0.6,
        min_tracking_confidence=0.6,
    )
    hand_options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(HAND_MODEL)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=2, min_hand_detection_confidence=.6,
        min_hand_presence_confidence=.6, min_tracking_confidence=.6,
    )
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError("Webcam inaccessible. Try --camera 1 and close Teams/Discord.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, {640:480,1280:720,1920:1080}[args.width])
    lamps, targets = {}, {}
    gesture = Gesture(hold=args.hold, sensitivity=args.sensitivity, reverse=args.reverse_rotation, global_hold=args.global_hold, toggle_hold=args.toggle_hold, toggle_grace=args.toggle_grace)
    frame_size = [0, 0]
    counter = 0
    mirror = not args.no_mirror
    last_ts = -1
    had_body_frame = False
    fps = 0.0
    last_time = time.monotonic()

    def mouse(event, x, y, flags, userdata):
        nonlocal counter
        if event == cv2.EVENT_LBUTTONDOWN and frame_size[0] and 0 <= x < frame_size[0] and 0 <= y < frame_size[1]:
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
                targets.pop(name)
                lamps.pop(name)

    def label(frame, text, x, y, color=(240,240,240)):
        cv2.putText(frame, text, (int(x),int(y)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.48, (15,15,15), 3, cv2.LINE_AA)
        cv2.putText(frame, text, (int(x),int(y)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.48, color, 1, cv2.LINE_AA)

    try:
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(WINDOW, mouse)
        with (mp.tasks.vision.PoseLandmarker.create_from_options(options) as model,
              mp.tasks.vision.HandLandmarker.create_from_options(hand_options) as hand_model):
            while True:
                ok, frame = cap.read()
                if not ok:
                    print("Webcam disconnected or frame unavailable.")
                    break
                if mirror:
                    frame = cv2.flip(frame, 1)
                h,w = frame.shape[:2]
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
                points = {k:(int(p[0]*w),int(p[1]*h)) for k,p in targets.items()}
                arms = {}
                wrists = {}
                body = None
                pose_world = None
                head3d, torso3d = None, None
                if result.pose_landmarks:
                    lm = result.pose_landmarks[0]
                    def visible(i, confidence=None):
                        confidence = args.confidence if confidence is None else confidence
                        p = lm[i]
                        return (p.visibility is not None and p.visibility >= confidence
                                and isfinite(p.x) and isfinite(p.y)
                                and 0 <= p.x <= 1 and 0 <= p.y <= 1)
                    def px(i):
                        return (int(lm[i].x*w), int(lm[i].y*h))
                    if result.pose_world_landmarks:
                        pose_world = [(p.x,p.y,p.z) for p in result.pose_world_landmarks[0]]
                        # Lower confidence for torso anchors only: on a profile view,
                        # the model may still estimate the far shoulder fairly well.
                        torso_conf = min(args.confidence,.30)
                        if all(visible(i,torso_conf) for i in (11,12)):
                            up_vectors = [tuple(a-b for a,b in zip(pose_world[s],pose_world[hip]))
                                          for s,hip in ((11,23),(12,24)) if visible(hip,torso_conf)]
                            if up_vectors:
                                up = tuple(sum(v[k] for v in up_vectors)/len(up_vectors) for k in range(3))
                                body = torso_frame(pose_world[11],pose_world[12],up)
                                if body is not None:
                                    torso3d = hypot(*up)
                                    shoulder_center = tuple((a+b)/2 for a,b in zip(pose_world[11],pose_world[12]))
                                    face = [pose_world[i] for i in range(1,9) if visible(i,torso_conf)]
                                    head3d = head_top_height(shoulder_center,body[1],torso3d,face)
                    scales = [distance(px(s),px(hip)) for s,hip in ((11,23),(12,24))
                              if visible(s,.3) and visible(hip,.3)]
                    if not scales and all(visible(i,.3) for i in (11,12)):
                        scales = [1.25*distance(px(11),px(12))]
                    torso_scale = max([30.,*scales])
                    shoulders2d = [px(i) for i in (11,12) if visible(i,.30)]
                    shoulder_center2d = (tuple(sum(v[k] for v in shoulders2d)/len(shoulders2d) for k in range(2))
                                         if shoulders2d else None)
                    face2d = [px(i) for i in range(1,9) if visible(i,.30)]
                    head2d = head_top_height(shoulder_center2d,(0.,-1.),torso_scale,face2d)
                    for a,b in EDGES:
                        if visible(a) and visible(b):
                            cv2.line(frame,px(a),px(b),(180,180,180),2)
                    for i in {i for edge in EDGES for i in edge}:
                        if visible(i):
                            cv2.circle(frame,px(i),4,(220,160,40),-1)
                    for side,(s,e,r,hip) in ARMS.items():
                        active = (gesture.locked is not None and gesture.arm == side
                                  or gesture.blocked and gesture.blocked_arm == side
                                  or gesture.candidate == (side,TOGGLE_ALL))
                        wrist_conf = min(args.confidence,.45) if active else args.confidence
                        if not all(visible(i,wrist_conf) for i in (e,r)):
                            continue
                        elbow, wrist = px(e),px(r)
                        shoulder = px(s) if visible(s,wrist_conf) else None
                        angle = elbow_angle(shoulder,elbow,wrist) if shoulder else 180.
                        if pose_world is not None and shoulder is not None:
                            angle3d = elbow_angle_3d(pose_world[s],pose_world[e],pose_world[r])
                            if angle3d is not None and isfinite(angle3d):
                                angle = angle3d
                        # For selection only, require shoulder and a non-vertical-low arm.
                        hips = [px(i)[1] for i in (hip, 24 if hip == 23 else 23) if visible(i,.30)]
                        eligible = (shoulder is not None and angle >= args.angle
                                    and distance(elbow,wrist) >= 15
                                    and (wrist[1] < max(hips)+.1*torso_scale if hips
                                         else wrist[1] < shoulder[1]+.65*torso_scale))
                        name = target_for(elbow,wrist,points,args.tolerance) if eligible else None
                        global_eligible, global_sustain = False, None
                        toggle_pose, toggle_sustain, rest_pose = False, None, None
                        if shoulder is not None:
                            if pose_world is not None and body is not None:
                                pose_args = (pose_world[s],pose_world[e],pose_world[r],angle,body[1])
                            else:
                                pose_args = (shoulder,elbow,wrist,angle,(0.,-1.))
                            global_eligible = raised_arm(*pose_args)
                            global_sustain = raised_arm(*pose_args,relaxed=True)
                            # ON/OFF no longer checks the orientation of either arm segment.
                            if pose_world is not None and body is not None and head3d is not None:
                                overhead_args = (pose_world[r],angle,body[1],head3d,torso3d)
                            else:
                                overhead_args = (wrist,angle,(0.,-1.),head2d,torso_scale)
                            toggle_pose = overhead_arm(*overhead_args) is True
                            toggle_sustain = overhead_arm(*overhead_args,relaxed=True)
                            rest_pose = arm_rest(*pose_args[:3],pose_args[4])
                        arms[side] = dict(angle=angle,target=name,eligible=eligible,
                                          global_eligible=global_eligible,global_sustain=global_sustain,
                                          toggle_pose=toggle_pose,toggle_sustain=toggle_sustain,arm_rest=rest_pose)
                        wrists[side] = (wrist,torso_scale)
                        color = ((255,200,80) if toggle_pose else (80,230,80) if name
                                 else (60,180,255) if eligible else (160,160,160))
                        if shoulder:
                            cv2.line(frame,shoulder,elbow,color,3)
                        cv2.line(frame,elbow,wrist,color,3)
                        label(frame,f"{side} {angle:.0f} deg" + (" ALL ON/OFF" if toggle_pose else ""),
                              wrist[0]+5,wrist[1]-8,color)
                        if eligible and not toggle_pose:
                            dx,dy = wrist[0]-elbow[0],wrist[1]-elbow[1]
                            length = max(1,distance(elbow,wrist))
                            end = (int(wrist[0]+dx/length*2*w),int(wrist[1]+dy/length*2*w))
                            cv2.line(frame,wrist,end,color,2,cv2.LINE_AA)
                has_body_frame = body is not None
                body_frame_changed = has_body_frame != had_body_frame
                had_body_frame = has_body_frame
                matches = match_hands(wrists, [p[0] for p in hand_pixels])
                for side, i in matches.items():
                    if i >= len(hand_world):
                        continue
                    p = hand_pixels[i]
                    if not hand_large_enough(p,args.min_hand_pixels):
                        label(frame,"HAND TOO SMALL",p[0][0]+5,p[0][1]+18)
                        continue
                    # In global mode, only distinguish a fist from a usable non-fist.
                    global_arm = (gesture.locked == ALL_LAMPS and gesture.arm == side
                                  or gesture.locked is None and arms[side]["global_eligible"]
                                  or gesture.blocked_global and gesture.blocked_arm == side)
                    state = global_hand_state(hand_world[i]) if global_arm else hand_state(hand_world[i])
                    rotation = None
                    if (global_arm and global_hand_usable(state) and not gesture.blocked
                            or not global_arm and state == "OPEN_HAND"):
                        if args.rotation_mode == "dial":
                            rotation = dial_angle(p)
                        elif args.rotation_mode == "axial":
                            rotation = axial_angle(hand_world[i])
                        # Pause a locked gesture for one frame to rebase when its rotation frame changes.
                        elif pose_world is not None and not (gesture.locked and body_frame_changed):
                            _,e,r,_ = ARMS[side]
                            rotation = anatomical_rotation(hand_world[i],pose_world[e],pose_world[r],body)
                    toggle_hand = toggle_hand_state(hand_world[i]) if arms[side]["toggle_sustain"] else None
                    arms[side].update(hand=state, rotation=rotation,toggle_hand=toggle_hand)
                    color = ((220,100,255) if global_arm else
                             (100,235,100) if state == "OPEN_HAND" else (255,180,90))
                    for a,b in HAND_EDGES:
                        cv2.line(frame,tuple(map(int,p[a])),tuple(map(int,p[b])),color,2,cv2.LINE_AA)
                    for point in p:
                        cv2.circle(frame,tuple(map(int,point)),3,color,-1)
                    hand_label = (("ALL: fist closed" if state == "CLOSED_FIST" else
                                   "ALL: hand uncertain" if state == "UNKNOWN" else "ALL: ready")
                                  if global_arm else state)
                    if arms[side]["toggle_sustain"]:
                        hand_label = ("ALL: fist closed" if toggle_hand == "CLOSED_FIST" else
                                      "ALL: hand not tracked" if toggle_hand is None else "ALL: non-closed")
                    label(frame,hand_label, p[0][0]+5,p[0][1]+18,color)
                gesture.update(now,arms,lamps)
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
                    label(frame,f"{name} {'ON' if lamp.on else 'OFF'} {lamp.brightness}%",p[0]+20,p[1],color)
                if gesture.toggle_committed:
                    status = f"ALL {'ON' if gesture.toggle_result else 'OFF'} - lower arm to rearm"
                elif gesture.global_committed:
                    status = "ALL SAVED - lower arm to rearm"
                elif gesture.paused:
                    status = f"PAUSED {gesture.locked} - show hand and arm"
                elif gesture.adjusting:
                    if gesture.locked == ALL_LAMPS:
                        levels = [lamps[n].brightness for n in gesture.initial if n in lamps]
                        level = f"{min(levels)}-{max(levels)}%" if levels else "--"
                        status = f"ROTATE ALL | {len(levels)} lamps | {level} | close fist to save"
                    else:
                        status = f"ROTATE {gesture.locked} | {lamps[gesture.locked].brightness}% | close fist to stop"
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
                    status = "Point: lamp | Bent arm: dim all | Raised arm + hold fist: ON/OFF all"
                cv2.rectangle(frame,(0,0),(w,48),(22,22,22),-1)
                label(frame,f"{fps:.1f} FPS | {status}",8,18)
                label(frame,"Left click: lamp | Right click: remove | C: clear | Q: quit",8,39)
                cv2.imshow(WINDOW,frame)
                key = cv2.waitKey(1)&0xff
                if key in (ord("q"),27):
                    break
                if cv2.getWindowProperty(WINDOW,cv2.WND_PROP_VISIBLE) < 1:
                    break
                if key == ord("c"):
                    targets.clear()
                    lamps.clear()
                    gesture.reset()
                    counter = 0
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera",type=int,default=0)
    parser.add_argument("--width",type=int,choices=[640,1280,1920],default=640)
    parser.add_argument("--hold",type=float,default=0.8)
    parser.add_argument("--toggle-hold",type=float,default=1.,help="Verified seconds holding a closed fist overhead.")
    parser.add_argument("--toggle-grace",type=float,default=.35,help="Maximum tolerated uncertainty; paused time does not count.")
    parser.add_argument("--global-hold",type=float,default=0.5,help="Seconds to hold raised bent-arm pose.")
    parser.add_argument("--angle",type=float,default=150)
    parser.add_argument("--tolerance",type=float,default=12)
    parser.add_argument("--confidence",type=float,default=0.6)
    parser.add_argument("--no-mirror",action="store_true")
    parser.add_argument("--rotation-mode",choices=["anatomical","dial","axial"],default="anatomical")
    parser.add_argument("--min-hand-pixels",type=int,default=16,help="Minimum visible palm extent in camera pixels.")
    parser.add_argument("--sensitivity",type=float,default=1.0,help="Brightness points per degree.")
    parser.add_argument("--reverse-rotation",action="store_true")
    parser.add_argument("--download-model",action="store_true",help="Download the official model once, then exit.")
    args = parser.parse_args()
    if not 8 <= args.min_hand_pixels <= 100 or not 0 < args.sensitivity <= 10 or not 1 <= args.toggle_hold <= 10 or not 0 < args.toggle_grace <= 1 or not 0 < args.global_hold <= 10 or args.hold <= 0 or not 0 < args.angle <= 180 or not 0 < args.tolerance < 90 or not 0 <= args.confidence <= 1:
        parser.error("Invalid detection settings.")
    if args.download_model:
        download_model()
        return
    if not MODEL.is_file() or not HAND_MODEL.is_file():
        parser.error("Model missing. First run: python main.py --download-model")
    run(args)


if __name__ == "__main__":
    main()
