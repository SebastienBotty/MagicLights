import math
import unittest
from types import SimpleNamespace

import numpy as np

from geometry import (elbow_angle, target_for, Gesture, Lamp, hand_state,
                      dial_angle, axial_angle, angle_delta, match_hands,
                      camera_vertical, pointing_height_ok,
                      anatomical_rotation, torso_frame, rotation_step, hand_large_enough,
                      elbow_angle_3d, raised_arm, ALL_LAMPS, global_hand_state, overhead_arm, head_top_height, arm_rest,
                      arm_posture, TOGGLE_ALL, toggle_hand_state, two_finger_thumb, palm_yaw, ThumbPose)
from main import keep_global_arm, recover_partial_pose, retry_toggle_hand, wrist_crop_hand


def arm(angle=170, target="L1", rotation=0., hand="POINTING"):
    return {"right":dict(angle=angle,target=target,rotation=rotation,
                         hand=hand,eligible=angle>=150)}


def hand_points(states):
    points = [(0.,0.,0.) for _ in range(21)]
    for i, straight in enumerate(states):
        m = 5+4*i
        points[m:m+4] = [(i,0,0),(i,1,0),(i,2,0),(i,3,0)] if straight else [
            (i,0,0),(i,1,0),(i,1,1),(i,0,1)]
    return points


class GeometryTest(unittest.TestCase):
    def test_angle(self):
        self.assertAlmostEqual(elbow_angle((0,0),(10,0),(20,0)),180)
        self.assertAlmostEqual(elbow_angle((0,0),(10,0),(10,10)),90)

    def test_target(self):
        self.assertEqual(target_for((0,0),(30,0),{"L1":(100,0),"L2":(60,40)}),"L1")
        self.assertIsNone(target_for((0,0),(30,0),{"behind":(-40,0)}))
        self.assertIsNone(target_for((0,0),(30,0),{"a":(100,2),"b":(100,3)}))

    def test_hand_states(self):
        for fingers, expected in [([1]*4,"OPEN_HAND"),([0]*4,"CLOSED_FIST"),
                                  ([1,0,0,0],"POINTING"),([1,1,0,0],"UNKNOWN")]:
            self.assertEqual(hand_state(hand_points(fingers)),expected)
        self.assertEqual(hand_state([(0,0,0)]*21),"UNKNOWN")

    def test_screen_rotation(self):
        p = [(0,0)]*21
        p[9] = (0,-30)
        self.assertEqual(dial_angle(p),0.)
        p[9] = (30,0)
        self.assertEqual(dial_angle(p),90.)
        p = [(x+125,y+44) for x,y in p]
        self.assertEqual(dial_angle(p),90.)
        self.assertEqual(angle_delta(-179,179),2)
        self.assertIsNone(dial_angle([(0,0)]*21))

    def test_axial_rotation(self):
        p = [(0.,0.,0.)]*21
        p[9]=(0,1,0)
        p[5]=(1,0,0)
        p[17]=(-1,0,0)
        a = axial_angle(p)
        p[5]=(0,0,-1)
        p[17]=(0,0,1)
        self.assertAlmostEqual(angle_delta(axial_angle(p),a),90)
        p[9]=(0,0,1)
        self.assertIsNone(axial_angle(p))

    def test_association_ambiguous(self):
        self.assertEqual(match_hands({"left":((10,10),100),"right":((100,10),100)},
                                     [(99,10),(11,10)]),{"left":1,"right":0})
        self.assertEqual(match_hands({"left":((10,10),100),"right":((12,10),100)},
                                     [(11,10)]),{})
        self.assertEqual(match_hands({"left":((0,0),100)},[(200,200)]),{})

    def test_partial_pose_recovery_maps_only_the_arm_near_a_visible_hand(self):
        frame = np.zeros((100,160,3),dtype=np.uint8)
        hand = [(120,25)]*21
        hand[9] = (120,35)

        def detect(crop):
            if crop.shape == frame.shape:
                return SimpleNamespace(pose_landmarks=[])
            self.assertEqual(crop.shape,(100,110,3))
            marks = [SimpleNamespace(x=.5,y=.5,z=0.,visibility=0.) for _ in range(33)]
            for index,x,y in ((12,108,65),(14,115,41),(16,120,25),
                              (11,65,65),(13,68,41),(15,70,25)):
                marks[index] = SimpleNamespace(x=(x-43)/110,y=y/100,z=0.,visibility=.5)
            return SimpleNamespace(pose_landmarks=[marks])

        pose,matched = recover_partial_pose(frame,[hand],.38,detect)
        self.assertEqual(matched,{"right"})
        self.assertAlmostEqual(pose.pose_landmarks[0][16].x,.75)

    def test_partial_pose_keeps_the_same_wrist_if_model_switches_sides(self):
        marks = [SimpleNamespace(x=.1,y=.1) for _ in range(33)]
        wrist = SimpleNamespace(x=.75,y=.25)
        marks[15] = wrist
        pose = SimpleNamespace(pose_landmarks=[marks],pose_world_landmarks=[])
        self.assertFalse(keep_global_arm(pose,{"left"},"right",(20,25),160,100))
        self.assertIs(marks[15],wrist)
        self.assertTrue(keep_global_arm(pose,{"left"},"right",(118,25),160,100))
        self.assertIs(marks[16],wrist)


# Synthetic 3D geometry with the hand and pose in distinct coordinate origins.
def rotate(v, axis, degrees_):
    angle = math.radians(degrees_)
    x,y,z = v
    c,s = math.cos(angle),math.sin(angle)
    if axis == "x":
        return x,c*y-s*z,s*y+c*z
    if axis == "y":
        return c*x+s*z,y,-s*x+c*z
    return c*x-s*y,s*x+c*y,z


def palm():
    p = [(0.,0.,0.)]*21
    p[5]=(.04,.08,0)
    p[9]=(.01,.09,0)
    p[13]=(-.01,.09,0)
    p[17]=(-.04,.08,0)
    return p


def anatomical(hand=None, forearm=(0,.25,0), transform=lambda p:p):
    points = palm() if hand is None else hand
    body = torso_frame(transform((-.2,0,0)),transform((.2,0,0)),transform((0,1,0)))
    # Hand translation must not affect rotation.
    points = [tuple(x+d for x,d in zip(transform(p),(12.,-4.,2.))) for p in points]
    return anatomical_rotation(points,transform((0,0,0)),transform(forearm),body)


class TiltedCameraTest(unittest.TestCase):
    def test_partial_body_gestures_use_calibrated_vertical(self):
        for tilt in (0,30,60):
            for yaw in (0,45,90,180):
                with self.subTest(tilt=tilt,yaw=yaw):
                    def view(point):
                        return rotate(rotate(point,"y",yaw),"x",tilt)

                    up = camera_vertical(tilt)
                    shoulder = view((0,0,0))
                    bent = (shoulder,view((.25,0,0)),view((.25,-.25,0)))
                    self.assertEqual(arm_posture(None,90,bent,up),(True,True,False))
                    low = (shoulder,view((0,.25,0)),view((0,.50,0)))
                    self.assertEqual(arm_posture(None,180,low,up),(False,False,True))
                    self.assertTrue(pointing_height_ok(shoulder,view((0,0,-.55)),(),up,.5))
                    self.assertFalse(pointing_height_ok(shoulder,low[2],(),up,.5))
                    head = head_top_height(shoulder,up,.5)
                    self.assertTrue(overhead_arm(view((0,-.45,0)),130,up,head,.5))
                    self.assertFalse(overhead_arm(view((0,0,.60)),180,up,head,.5))

    def test_partial_body_wrist_twist_from_above(self):
        def sample(twist):
            hand = [rotate(rotate(point,"y",twist),"x",60) for point in palm()]
            forearm = rotate((0,.25,0),"x",60)
            return anatomical_rotation(hand,(0,0,0),forearm,None)

        self.assertAlmostEqual(rotation_step(sample(30),sample(0)),30)


class AnatomicalTest(unittest.TestCase):
    def test_body_rotation_invariance(self):
        initial=anatomical()
        for yaw in (0,45,90,135,180,270):
            for pitch in (-40,0,35):
                frame=anatomical(transform=lambda p:rotate(rotate(p,"y",yaw),"x",pitch))
                self.assertAlmostEqual(rotation_step(frame,initial),0,places=7)

    def test_twist_from_every_view(self):
        for yaw in (0,45,90,135,180,270):
            transform=lambda p:rotate(p,"y",yaw)
            initial=anatomical(transform=transform)
            for twist in (-55,-25,25,55):
                current=anatomical(hand=[rotate(p,"y",twist) for p in palm()],transform=transform)
                self.assertAlmostEqual(rotation_step(current,initial),twist,places=7)

    def test_arm_swing_without_twist(self):
        initial=anatomical()
        for swing in (-40,-20,20,40):
            frame=anatomical(hand=[rotate(p,"z",swing) for p in palm()],
                             forearm=rotate((0,.25,0),"z",swing))
            self.assertAlmostEqual(rotation_step(frame,initial),0,places=7)

    def test_wrist_bend_without_twist(self):
        initial=anatomical()
        for bend_axis in ("x","z"):
            for bend in (-45,45):
                frame=anatomical(hand=[rotate(p,bend_axis,bend) for p in palm()])
                self.assertAlmostEqual(rotation_step(frame,initial),0,places=7)

    def test_twist_with_arm_swing_and_body_turn(self):
        initial=anatomical()
        hand=[rotate(rotate(p,"y",30),"z",40) for p in palm()]
        frame=anatomical(hand,rotate((0,.25,0),"z",40),lambda p:rotate(p,"y",85))
        self.assertAlmostEqual(rotation_step(frame,initial),30,places=7)

    def test_invalid_orientation(self):
        self.assertIsNone(anatomical(hand=[(0,0,0)]*21))
        self.assertIsNone(anatomical(forearm=(0,0,0)))
        self.assertIsNone(anatomical(hand=[rotate(p,"z",120) for p in palm()]))
        self.assertIsNone(torso_frame((0,0,0),(0,0,0),(0,1,0)))
        self.assertIsNone(rotation_step(anatomical(hand=[rotate(p,"z",90) for p in palm()],
                                                 forearm=rotate((0,.25,0),"z",90)),anatomical()))

    def test_palm_pixel_extent(self):
        self.assertFalse(hand_large_enough([(0,0)]*21))
        points=[(x*300,y*300) for x,y,z in palm()]
        self.assertTrue(hand_large_enough(points))

    def test_elbow_3d_foreshortened(self):
        self.assertAlmostEqual(elbow_angle_3d((0,0,0),(0,0,.2),(0,0,.4)),180)



class TwoFingerGestureTest(unittest.TestCase):
    def test_projected_two_finger_pose_can_aim_when_depth_angles_disagree(self):
        # Approximate the visible hand pose without keeping the webcam image as a fixture.
        pixels = [(559,542),(540,507),(519,476),(500,451),(498,427),
                  (484,491),(442,490),(420,491),(401,493),
                  (477,514),(437,509),(409,508),(387,508),
                  (474,535),(450,530),(462,527),(469,534),
                  (480,553),(468,548),(469,546),(481,545)]
        world = [(x,y,45 if i in (6,10) else 0) for i,(x,y) in enumerate(pixels)]
        self.assertEqual(two_finger_thumb(world),(False,None))
        pointing,thumb = two_finger_thumb(world,pixels=pixels)
        self.assertTrue(pointing)
        self.assertIsNotNone(thumb)
        base = tuple((a+b)/2 for a,b in zip(pixels[5],pixels[9]))
        tip = tuple((a+b)/2 for a,b in zip(pixels[8],pixels[12]))
        target = target_for(base,tip,{"L1":(230,517),"L2":(655,478)})
        self.assertEqual(target,"L1")
        self.update(0,thumb=thumb,target=target)
        self.update(.4,thumb=thumb,target=target)
        self.assertEqual(self.g.locked,"L1")
        open_hand = pixels.copy()
        open_hand[14:17] = [(446,532),(421,532),(399,532)]
        self.assertEqual(two_finger_thumb(world,pixels=open_hand),(False,None))

    def test_thumb_position_survives_mirror_yaw_and_camera_tilt(self):
        points = hand_points([1,1,0,0])
        points[2:5] = [(-.3,-.4,0),(-.9,-.35,0),(-1.5,-.3,0)]
        for expected,tip in (("UP",points[4]),("DOWN",(.55,-.2,0))):
            points[4] = tip
            for mirror in (-1,1):
                for yaw in range(0,360,45):
                    for pitch in (0,40,70):
                        moved = [rotate(rotate((mirror*x,y,z),"y",yaw),"x",pitch) for x,y,z in points]
                        pointing,thumb = two_finger_thumb(moved)
                        self.assertTrue(pointing)
                        self.assertEqual(thumb.raised,expected == "UP")
                        self.assertLess(abs(thumb.spread-(.4 if expected == "UP" else -.85/3)),1e-8)
        points[4] = (float("nan"),0,0)
        self.assertEqual(two_finger_thumb(points),(True,None))
        for fingers in ([1,0,0,0],[1,1,1,1],[0,0,0,1]):
            self.assertEqual(two_finger_thumb(hand_points(fingers)),(False,None))

    def test_lateral_angle_uses_horizontal_plane(self):
        points = hand_points([1,1,0,0])
        points[0] = (1,0,-1)
        for tilt in (0,50,80):
            up = rotate((0,-1,0),"x",tilt)
            moved = [rotate(rotate(point,"y",35),"x",tilt) for point in points]
            self.assertAlmostEqual(abs(palm_yaw(moved,up)),35)
        points[0] = (1,1,0)
        self.assertIsNone(palm_yaw(points,(0,-1,0)))

    def setUp(self):
        self.g = Gesture()
        self.lamps = {"L1":Lamp(),"L2":Lamp()}

    def update(self, now, thumb="UP", yaw=0, target="L1", source="frame"):
        poses = {"UP":ThumbPose(.4,.51,180),"DOWN":ThumbPose(-.28,.2,110),"UNSEEN":None}
        observation = {"fingers:Left":dict(target=target,thumb=poses.get(thumb,thumb),thumb_source=source,yaw=yaw)} if thumb else {}
        self.g.update(now,{},self.lamps,observation)

    def lock(self):
        self.update(0)
        self.update(.399)
        self.assertIsNone(self.g.locked)
        self.update(.4)
        self.assertEqual(self.g.locked,"L1")

    def test_thumb_debounces_rearms_and_keeps_target(self):
        self.lock()
        self.update(.45,"DOWN",target="L2")
        self.update(.52,"DOWN")
        self.assertFalse(self.lamps["L1"].on)
        self.update(.66,"DOWN")
        self.update(.9,"DOWN")
        self.assertTrue(self.lamps["L1"].on)
        self.assertFalse(self.lamps["L2"].on)
        self.update(1.)
        self.update(1.21)
        self.update(1.3,"DOWN")
        self.update(1.51,"DOWN")
        self.assertFalse(self.lamps["L1"].on)

    def test_thumb_rearms_without_lifting_after_half_a_second(self):
        self.lock()
        self.update(.5,"DOWN")
        self.update(.625,"DOWN")
        self.assertTrue(self.lamps["L1"].on)
        self.update(.9,"DOWN")
        self.update(1.124,"DOWN")
        self.assertTrue(self.lamps["L1"].on)
        self.update(1.125,"DOWN")
        self.update(1.2,"DOWN")
        self.assertTrue(self.lamps["L1"].on)
        self.update(1.25,"DOWN")
        self.assertFalse(self.lamps["L1"].on)
        self.update(1.4,"DOWN")
        self.assertFalse(self.lamps["L1"].on)

    def test_partial_thumb_press_toggles(self):
        self.lock()
        points = hand_points([1,1,0,0])
        points[2:5] = [(-.3,-.4,0),(-.85,-.35,0),(-.69,.2,0)]
        pointing,thumb = two_finger_thumb(points)
        self.assertTrue(pointing)
        self.assertGreater(thumb.spread,.10)
        self.update(.45,thumb)
        self.update(.58,thumb)
        self.assertTrue(self.lamps["L1"].on)

    def test_outward_but_bent_thumb_can_arm(self):
        self.update(0,"UNSEEN")
        self.update(.4,"UNSEEN")
        raised = ThumbPose(.19,.52,116)
        self.update(.45,raised)
        self.update(.56,raised)
        self.assertEqual(self.g.thumb_status,"ready")

    def test_changing_landmark_source_cannot_fake_a_press(self):
        self.lock()
        self.update(.45,"DOWN",source="crop")
        self.update(.58,"DOWN",source="crop")
        self.assertFalse(self.lamps["L1"].on)
        self.update(.65,source="crop")
        self.update(.76,source="crop")
        self.update(.85,"DOWN",source="crop")
        self.update(.96,"DOWN",source="crop")
        self.assertTrue(self.lamps["L1"].on)

    def test_hand_crop_includes_fingertips_far_from_the_wrist(self):
        frame = np.zeros((200,300,3),dtype=np.uint8)
        points = [(80,100)]*21
        points[8] = (220,100)
        world = [SimpleNamespace(x=x,y=y,z=z) for x,y,z in hand_points([1,1,0,0])]

        def detect(crop):
            self.assertGreaterEqual(crop.shape[1],224)
            landmarks = [SimpleNamespace(x=(x-38)/224,y=y/200) for x,y in points]
            return SimpleNamespace(hand_landmarks=[landmarks],hand_world_landmarks=[world])

        pixels,_ = wrist_crop_hand(frame,points[0],30,detect,hand_pixels=points)
        np.testing.assert_allclose(pixels,points)

    def test_selects_without_thumb_and_then_arms_on_lift(self):
        self.update(0,"UNSEEN")
        self.update(.4,"UNSEEN")
        self.assertEqual(self.g.locked,"L1")
        self.assertEqual(self.g.thumb_status,"not seen")
        self.update(.5,"DOWN")
        self.update(.62,"DOWN")
        self.assertFalse(self.lamps["L1"].on)
        self.update(.7)
        self.update(.81)
        self.assertEqual(self.g.thumb_status,"ready")
        self.update(.9,"DOWN")
        self.update(1.02,"DOWN")
        self.assertTrue(self.lamps["L1"].on)

    def test_swing_dims_locked_lamp_and_tracking_loss_disarms_thumb(self):
        self.lamps["L1"].on = True
        self.lock()
        start = self.lamps["L1"].brightness
        self.update(.45,yaw=3)
        self.assertEqual(self.lamps["L1"].brightness,start)
        self.update(.5,yaw=30,target="L2")
        self.update(.55,yaw=30,target=None)
        self.assertGreater(self.lamps["L1"].brightness,start)
        self.assertEqual(self.lamps["L2"].brightness,start)
        self.assertTrue(self.lamps["L1"].on)
        self.update(.6,"UNSEEN")
        self.update(.65,"DOWN")
        self.update(.9,"DOWN")
        self.assertTrue(self.lamps["L1"].on)
        self.update(1.5,None)
        self.assertIsNone(self.g.locked)

    def test_swing_has_no_effect_until_thumb_switches_lamp_on(self):
        self.lock()
        self.update(.45,yaw=40)
        self.update(.5,yaw=40)
        self.assertEqual(self.lamps["L1"],Lamp())
        self.update(.55,"DOWN",yaw=40)
        self.update(.66,"DOWN",yaw=40)
        self.assertEqual(self.lamps["L1"],Lamp(on=True))
        self.update(.71,yaw=65)
        self.update(.76,yaw=65)
        self.assertGreater(self.lamps["L1"].brightness,50)

    def test_two_pointing_hands_do_not_lock(self):
        hands = {f"fingers:{side}":dict(target="L1",thumb="UP",yaw=0) for side in ("Left","Right")}
        self.g.update(0,{},self.lamps,hands)
        self.g.update(.5,{},self.lamps,hands)
        self.assertIsNone(self.g.locked)


class GestureTest(unittest.TestCase):
    def setUp(self):
        self.g=Gesture()
        self.lamps={"L1":Lamp(),"L2":Lamp()}

    def update(self,t,**kwargs):
        self.g.update(t,arm(**kwargs),self.lamps)

    def select(self):
        self.update(0)
        self.update(.9)
        self.assertEqual(self.g.locked,"L1")

    def open(self):
        self.select()
        self.update(1,hand="OPEN_HAND")
        self.update(1.25,hand="OPEN_HAND")
        self.assertTrue(self.g.adjusting)

    def test_toggle_on_release(self):
        self.select()
        self.update(1,angle=90)
        self.update(1.3,angle=90)
        self.assertTrue(self.lamps["L1"].on)
        self.update(2,angle=90)
        self.assertTrue(self.lamps["L1"].on)

    def test_individual_selection_hold_with_index_or_open_hand(self):
        for hand in ("POINTING","OPEN_HAND"):
            with self.subTest(hand=hand):
                self.g.reset()
                self.update(0,hand=hand)
                self.update(.399,hand=hand)
                self.assertIsNone(self.g.locked)
                self.update(.4,hand=hand)
                self.assertEqual(self.g.locked,"L1")
                self.assertEqual(self.g.adjusting,hand == "OPEN_HAND")

    def test_pointing_does_not_dim(self):
        self.select()
        self.update(1,rotation=60)
        self.assertEqual(self.lamps["L1"].brightness,50)

    def test_dimming_and_lock(self):
        self.lamps["L1"].on = True
        self.open()
        for i in range(10):
            self.update(1.3+i*.05,target="L2",rotation=40,hand="OPEN_HAND",angle=90)
        self.assertTrue(self.lamps["L1"].on)
        self.assertGreater(self.lamps["L1"].brightness,75)
        self.assertFalse(self.lamps["L2"].on)
        value=self.lamps["L1"].brightness
        self.update(2,rotation=-40,hand="CLOSED_FIST")
        self.assertEqual(self.lamps["L1"].brightness,value)
        self.update(2.25,hand="CLOSED_FIST")
        self.assertIsNone(self.g.locked)
        self.assertEqual(self.lamps["L1"].brightness,value)
        self.assertTrue(self.lamps["L1"].on)

    def test_decrease(self):
        self.lamps["L1"].on = True
        self.open()
        for i in range(12):
            self.update(1.3+i*.05,rotation=-40,hand="OPEN_HAND")
        self.assertLess(self.lamps["L1"].brightness,25)

    def test_solo_adjustment_does_not_change_or_switch_on_an_off_lamp(self):
        self.open()
        for i in range(10):
            self.update(1.3+i*.05,rotation=40,hand="OPEN_HAND")
        self.assertEqual(self.lamps["L1"].brightness,50)
        self.assertFalse(self.lamps["L1"].on)

    def test_jitter_and_open_close_without_turn(self):
        self.open()
        self.update(1.3,rotation=3,hand="OPEN_HAND")
        self.update(1.4,rotation=-3,hand="OPEN_HAND")
        self.update(1.5,hand="CLOSED_FIST")
        self.update(1.8,hand="CLOSED_FIST")
        self.assertEqual(self.lamps["L1"].brightness,50)
        self.assertFalse(self.lamps["L1"].on)

    def test_tracking_loss_cancels(self):
        self.open()
        self.g.update(2,{},self.lamps)
        self.assertIsNone(self.g.locked)
        self.assertTrue(self.g.blocked)
        self.assertFalse(self.lamps["L1"].on)

    def test_partial_tracking_loss_no_jump(self):
        self.open()
        self.g.update(1.3,{},self.lamps)
        self.update(1.4,hand="OPEN_HAND",rotation=80)
        self.assertEqual(self.lamps["L1"].brightness,50)

    def test_fist_interruption_requires_new_timer(self):
        self.open()
        self.update(1.3,hand="CLOSED_FIST")
        self.update(1.4,hand="UNKNOWN")
        self.update(1.6,hand="CLOSED_FIST")
        self.assertTrue(self.g.adjusting)
        self.update(1.85,hand="CLOSED_FIST")
        self.assertIsNone(self.g.locked)

    def test_reverse(self):
        self.g=Gesture(reverse=True)
        self.lamps["L1"].on = True
        self.open()
        for i in range(12):
            self.update(1.3+i*.05,rotation=40,hand="OPEN_HAND")
        self.assertLess(self.lamps["L1"].brightness,25)


    def test_anatomical_dimming_with_body_turn(self):
        self.lamps["L1"].on = True
        self.update(0,hand="OPEN_HAND",rotation=anatomical())
        self.update(.9,hand="OPEN_HAND",rotation=anatomical())
        self.assertTrue(self.g.adjusting)
        for i in range(10):
            frame=anatomical(transform=lambda p:rotate(p,"y",i*12))
            self.update(1+i*.05,hand="OPEN_HAND",rotation=frame)
        self.assertEqual(self.lamps["L1"].brightness,50)
        for i in range(10):
            frame=anatomical([rotate(p,"y",40) for p in palm()],transform=lambda p:rotate(p,"y",120))
            self.update(1.5+i*.05,hand="OPEN_HAND",rotation=frame)
        self.assertGreater(self.lamps["L1"].brightness,75)
        value=self.lamps["L1"].brightness
        self.update(2,hand="CLOSED_FIST",rotation=None)
        self.update(2.25,hand="CLOSED_FIST",rotation=None)
        self.assertEqual(self.lamps["L1"].brightness,value)
        self.assertIsNone(self.g.locked)

    def test_invalid_rotation_pauses_then_cancels(self):
        self.open()
        self.update(1.30,hand="OPEN_HAND",rotation=None)
        self.assertTrue(self.g.paused)
        self.update(1.80,hand="OPEN_HAND",rotation=None)
        self.assertTrue(self.g.blocked)
        self.assertIsNone(self.g.locked)

    def test_filter_does_not_drift_after_occlusion(self):
        self.open()
        self.update(1.3,hand="OPEN_HAND",rotation=50)
        value=self.lamps["L1"].brightness
        self.update(1.35,hand="UNKNOWN",rotation=None)
        for i in range(6):
            self.update(1.4+i*.05,hand="OPEN_HAND",rotation=80)
        self.assertEqual(self.lamps["L1"].brightness,value)

    def test_unknown_does_not_toggle(self):
        self.select()
        self.update(1,hand="UNKNOWN",angle=90)
        self.update(1.3,hand="UNKNOWN",angle=90)
        self.assertFalse(self.lamps["L1"].on)

    def test_loss_rearm_same_arm(self):
        self.open()
        self.g.update(2,{},self.lamps)
        self.g.update(2.1,{"left":arm(angle=90)["right"]},self.lamps)
        self.assertTrue(self.g.blocked)
        self.update(2.2,hand="CLOSED_FIST")
        self.assertFalse(self.g.blocked)


def global_arm(rotation=0.,hand="NOT_FIST",eligible=True,sustain=True,side="right",rest=None):
    return {side:dict(angle=90,target=None,rotation=rotation,hand=hand,eligible=False,
                      global_eligible=eligible,global_sustain=sustain,
                      arm_rest=(sustain is False if rest is None else rest))}


class GlobalGestureTest(unittest.TestCase):
    def setUp(self):
        self.g=Gesture()
        self.lamps={"L1":Lamp(on=True,brightness=25),"L2":Lamp(on=False,brightness=60)}

    def update(self,t,**kwargs):
        self.g.update(t,global_arm(**kwargs),self.lamps)

    def start(self):
        self.update(0)
        self.update(.3)
        self.assertIsNone(self.g.locked)
        self.update(.51)
        self.assertEqual(self.g.locked,ALL_LAMPS)
        self.assertTrue(self.g.adjusting)

    def test_raised_arm_geometry(self):
        self.assertTrue(raised_arm((0,0), (1,0), (1,-1), 90,(0,-1)))
        self.assertFalse(raised_arm((0,0),(0,1),(1,1),90,(0,-1)))
        self.assertFalse(raised_arm((0,0),(1,0),(1,-1),150,(0,-1)))
        self.assertTrue(raised_arm((0,0,0),(1,0,0),(1,1,0),90,(0,1,0)))
        self.assertFalse(raised_arm((0,0,0),(1,0,0),(1,1,0),50,(0,1,0)))

    def test_partial_body_posture_uses_depth_from_every_side(self):
        points = ((0,0,0), (0,.21,.13125), (0,.06,.37125))
        projection = [point[:2] for point in points]
        self.assertFalse(arm_posture(projection, 90)[0])
        for yaw in range(0, 360, 45):
            with self.subTest(yaw=yaw):
                world = [rotate(point, "y", yaw) for point in points]
                projection = [point[:2] for point in world]
                angle = elbow_angle_3d(*world)
                self.assertEqual(arm_posture(projection, angle, world), (True, True, False))

    def test_global_increases_only_the_lit_lamp_in_a_mixed_group(self):
        self.start()
        self.assertFalse(self.lamps["L2"].on)
        for i in range(12):
            self.update(.6+i*.05,rotation=25)
        self.assertGreater(self.lamps["L1"].brightness,40)
        self.assertEqual(self.lamps["L2"].brightness,60)
        self.assertFalse(self.lamps["L2"].on)

    def test_global_decrease_and_clamp(self):
        self.lamps["L2"].on = True
        self.start()
        for i in range(12):
            self.update(.6+i*.05,rotation=-40)
        self.assertEqual(self.lamps["L1"].brightness,1)
        self.assertLess(self.lamps["L2"].brightness,35)

    def test_global_adjustment_leaves_an_all_off_group_unchanged(self):
        self.lamps["L1"].on = False
        self.start()
        for i in range(10):
            self.update(.6+i*.05,rotation=35)
        self.assertEqual(list(self.lamps.values()),[Lamp(brightness=25),Lamp(brightness=60)])

    def test_no_activation_with_wrong_pose(self):
        self.update(0,eligible=False)
        self.update(1,eligible=False)
        self.assertIsNone(self.g.locked)
        self.update(1.1,hand="OPEN_HAND",eligible=False,sustain=False)
        self.update(2,hand="OPEN_HAND",eligible=False,sustain=False)
        self.assertIsNone(self.g.locked)

    def test_fist_commits_and_discards_filter_motion(self):
        self.start()
        self.update(.6,rotation=35)
        levels=[l.brightness for l in self.lamps.values()]
        self.update(.65,hand="CLOSED_FIST",rotation=-40)
        self.assertTrue(self.g.global_committed)
        self.assertTrue(self.g.blocked)
        for i in range(19):
            self.update(.7+i*.05,hand="NOT_FIST",rotation=80)
        self.assertEqual([l.brightness for l in self.lamps.values()],levels)
        self.assertIsNone(self.g.locked)
        self.assertTrue(self.g.global_committed)

    def test_only_visible_non_fist_can_activate(self):
        for state in ("NOT_FIST","OPEN_HAND","POINTING"):
            self.g.reset()
            self.update(0,hand=state)
            self.update(.6,hand=state)
            self.assertEqual(self.g.locked,ALL_LAMPS)
        for state in (None,"UNKNOWN","CLOSED_FIST"):
            self.g.reset()
            self.update(0,hand=state)
            self.update(.6,hand=state)
            self.assertIsNone(self.g.locked)

    def test_binary_fist_classifier(self):
        for fingers,expected in [([1]*4,"NOT_FIST"),([0]*4,"CLOSED_FIST"),
                                 ([1,0,0,0],"NOT_FIST"),([1,1,0,0],"NOT_FIST")]:
            self.assertEqual(global_hand_state(hand_points(fingers)),expected)
        self.assertEqual(global_hand_state([(0.,0.,0.)]*21),"UNKNOWN")

    def test_closing_ambiguity_freezes_then_fist_commits(self):
        self.start()
        self.update(.6,rotation=40)
        values=[l.brightness for l in self.lamps.values()]
        self.update(.65,hand="UNKNOWN",rotation=50)
        self.assertTrue(self.g.paused)
        self.update(.7,hand="CLOSED_FIST",rotation=60)
        self.assertTrue(self.g.global_committed)
        self.assertEqual([l.brightness for l in self.lamps.values()],values)

    def test_fist_rearms_after_one_second_without_lowering_the_arm(self):
        self.start()
        self.update(.75,hand="CLOSED_FIST")
        self.g.update(1.74,{},self.lamps)
        self.assertTrue(self.g.blocked)
        self.g.update(1.75,{},self.lamps)
        self.assertFalse(self.g.blocked)
        self.update(1.8,hand="CLOSED_FIST")
        self.update(2.4,hand="CLOSED_FIST")
        self.assertIsNone(self.g.candidate)
        self.update(2.5,hand="OPEN_HAND")
        self.update(2.99,hand="OPEN_HAND")
        self.assertIsNone(self.g.locked)
        self.update(3.0,hand="OPEN_HAND")
        self.assertEqual(self.g.locked,ALL_LAMPS)

    def test_rotation_missing_pauses_even_with_arm_raised(self):
        self.start()
        self.update(.6,rotation=20)
        levels=[l.brightness for l in self.lamps.values()]
        self.update(.65,rotation=None)
        self.assertTrue(self.g.paused)
        self.update(.8,rotation=80)
        self.assertEqual([l.brightness for l in self.lamps.values()],levels)
        self.assertEqual(self.g.locked,ALL_LAMPS)

    def test_unknown_arm_pose_pauses_then_resets(self):
        self.start()
        self.update(.7,sustain=None)
        self.assertTrue(self.g.paused)
        self.update(1.2,sustain=None,eligible=False)
        self.assertIsNone(self.g.locked)
        self.assertIsNone(self.g.candidate)
        self.assertFalse(self.g.blocked)

    def test_fingers_do_not_affect_anatomical_rotation(self):
        original=palm()
        changed=original.copy()
        for i in (1,2,3,4,6,7,8,10,11,12,14,15,16,18,19,20):
            changed[i]=(.01*i,.02*i,-.03*i)
        self.assertEqual(anatomical(original),anatomical(changed))

    def test_lowering_arm_stops(self):
        self.start()
        self.update(.6,rotation=30)
        levels=[l.brightness for l in self.lamps.values()]
        self.update(.65,sustain=False,rotation=-40)
        self.update(.9,sustain=False,rotation=-40)
        self.assertEqual([l.brightness for l in self.lamps.values()],levels)
        self.assertIsNone(self.g.locked)

    def test_loss_allows_a_fresh_hold_without_lowering_the_arm(self):
        self.start()
        self.update(.6,rotation=35)
        levels = [lamp.brightness for lamp in self.lamps.values()]
        self.g.update(1.11,{},self.lamps)
        self.assertFalse(self.g.blocked)
        self.update(1.25,rotation=-25)
        self.update(1.74,rotation=-25)
        self.assertIsNone(self.g.locked)
        self.update(1.75,rotation=-25)
        self.assertEqual(self.g.locked,ALL_LAMPS)
        self.assertEqual([lamp.brightness for lamp in self.lamps.values()],levels)

    def test_global_priority_and_ambiguity(self):
        self.g.update(0,{**global_arm(),**{"left":arm()["right"]}},self.lamps)
        self.g.update(.6,{**global_arm(),**{"left":arm()["right"]}},self.lamps)
        self.assertEqual(self.g.locked,ALL_LAMPS)
        self.g.reset()
        both={**global_arm(),**global_arm(side="left")}
        self.g.update(1,both,self.lamps)
        self.g.update(2,both,self.lamps)
        self.assertIsNone(self.g.locked)

    def test_global_dim_ignores_an_untracked_other_hand(self):
        for t in (0.,.51):
            hidden = global_arm(side="left",hand=None,rotation=None)["left"]
            hidden["toggle_pose"] = True
            self.g.update(t,{**global_arm(),"left":hidden},self.lamps)
        self.assertEqual(self.g.locked,ALL_LAMPS)

    def test_global_anatomical_roll(self):
        self.lamps["L2"].on = True
        self.update(0,rotation=anatomical())
        self.update(.6,rotation=anatomical())
        for i in range(8):
            sample=anatomical(transform=lambda p:rotate(p,"y",i*20))
            self.update(.7+i*.05,rotation=sample)
        self.assertEqual(self.lamps["L1"].brightness,25)
        self.assertEqual(self.lamps["L2"].brightness,60)
        for i in range(10):
            sample=anatomical([rotate(p,"y",25) for p in palm()],transform=lambda p:rotate(p,"y",140))
            self.update(1.1+i*.05,rotation=sample)
        self.assertGreater(self.lamps["L1"].brightness,40)
        self.assertEqual(self.lamps["L2"].brightness-self.lamps["L1"].brightness,35)

    def test_dim_with_hips_out_of_frame(self):
        shoulder, elbow, wrist = (-.2,0,0), (0,0,0), (0,-.25,0)
        eligible = raised_arm(shoulder, elbow, wrist, 90, (0,-1,0))
        hand = [rotate(point,"x",180) for point in palm()]
        for t in (0,.51):
            rotation = anatomical_rotation(hand, elbow, wrist, None)
            self.update(t, eligible=eligible, rotation=rotation)
        self.assertEqual(self.g.locked,ALL_LAMPS)

        turned = [rotate(point,"y",-30) for point in hand]
        for i in range(10):
            rotation = anatomical_rotation(turned, elbow, wrist, None)
            self.update(.6+i*.05, eligible=eligible, rotation=rotation)
        self.assertGreater(self.lamps["L1"].brightness,40)

    def test_empty_lamps(self):
        self.lamps.clear()
        self.update(0)
        self.update(1)
        self.assertIsNone(self.g.locked)

    def test_individual_selection_remains_individual(self):
        self.g.update(0,arm(),self.lamps)
        self.g.update(.9,arm(),self.lamps)
        self.assertEqual(self.g.locked,"L1")
        self.g.update(1,global_arm(),self.lamps)
        self.assertEqual(self.g.locked,"L1")
        self.assertEqual(self.lamps["L2"].brightness,60)



def toggle_arm(overhead=True,rest=False,side="right",hand="CLOSED_FIST",sustain=None):
    return {side:dict(angle=170,target=None,rotation=None,hand=hand,eligible=False,
                      global_eligible=False,global_sustain=False,
                      toggle_pose=overhead,toggle_sustain=overhead if sustain is None else sustain,arm_rest=rest,toggle_hand=hand)}


def toggle_with_other_arm(**kwargs):
    active=toggle_arm(**kwargs)
    side=kwargs.get("side","right")
    other="left" if side=="right" else "right"
    return {**active,**toggle_arm(overhead=False,rest=True,side=other)}


class ToggleAllTest(unittest.TestCase):
    def setUp(self):
        self.g=Gesture()
        self.lamps={"L1":Lamp(on=True,brightness=25),"L2":Lamp(on=False,brightness=60)}

    def update(self,t,**kwargs):
        self.g.update(t,toggle_with_other_arm(**kwargs),self.lamps)

    def toggle(self,start=0,**kwargs):
        for elapsed in (0,.1,.2,.3,.4,.49):
            self.update(start+elapsed,**kwargs)
        self.assertFalse(self.g.toggle_committed)
        self.update(start+.5,**kwargs)
        self.assertTrue(self.g.toggle_committed)

    def test_pose_geometry(self):
        # Same head height, arm orientation and lateral wrist location irrelevant.
        self.assertTrue(overhead_arm((.1,-2),174,(0,-1),1.2,1.))
        self.assertTrue(overhead_arm((2,-1.82),130,(0,-1),1.2,1.))
        self.assertFalse(overhead_arm((2,-1.82),129,(0,-1),1.2,1.))
        self.assertFalse(overhead_arm((1,-1.8),90,(0,-1),1.2,1.))
        self.assertFalse(overhead_arm((2,0),180,(0,-1),1.2,1.))
        self.assertFalse(overhead_arm((0,2),180,(0,-1),1.2,1.))
        self.assertTrue(overhead_arm((1,2,1),130,(0,1,0),1.2,1.))
        self.assertFalse(overhead_arm((0,.2,2),180,(0,1,0),1.2,1.))
        self.assertIsNone(overhead_arm((0,2),180,(0,-1),None,1.))
        self.assertTrue(overhead_arm((2,-1.15),120,(0,-1),1.2,1.,relaxed=True))
        self.assertFalse(overhead_arm((2,-1.15),119,(0,-1),1.2,1.,relaxed=True))
        self.assertFalse(overhead_arm((2,-1.15),130,(0,-1),1.2,1.))
        self.assertTrue(arm_rest((0,0),(0,1),(0,2),(0,-1)))
        self.assertFalse(arm_rest((0,0),(0,-1),(1,-1),(0,-1)))
        self.assertIsNone(arm_rest(None,(0,-1),(1,-1),(0,-1)))

    def test_head_reference_fallback_and_face(self):
        self.assertAlmostEqual(head_top_height((0,0),(0,-1),100),60)
        self.assertAlmostEqual(head_top_height((0,0),(0,-1),100,[(5,-40),(10,-45)]),57)
        self.assertIsNone(head_top_height((0,0),(0,0),100))
        self.assertIsNone(head_top_height(None,(0,-1),100))

    def test_pose_independent_of_camera_angle(self):
        for yaw in (0,45,90,180):
            for pitch in (-30,0,40):
                transform=lambda p:rotate(rotate(p,"y",yaw),"x",pitch)
                up=transform((0,1,0))
                head=head_top_height(transform((0,0,0)),up,1.,[transform((.1,.5,0))])
                self.assertTrue(overhead_arm(transform((1,1.2,.7)),130,up,head,1.))
                self.assertFalse(overhead_arm(transform((1,.2,.7)),130,up,head,1.))

    def test_mixed_group_off_and_previous_brightness_preserved(self):
        self.toggle()
        self.assertFalse(any(l.on for l in self.lamps.values()))
        self.assertEqual([l.brightness for l in self.lamps.values()],[25,60])

    def test_all_off_turns_all_on(self):
        for lamp in self.lamps.values():
            lamp.on=False
        self.toggle(side="left")
        self.assertTrue(all(l.on for l in self.lamps.values()))

    def test_cooldown_does_not_repeat_or_dim_on_descent(self):
        self.toggle()
        for i in range(10):
            self.update(1+i*.15,hand="UNKNOWN" if i%2 else "CLOSED_FIST")
        self.g.update(3.1,global_arm(),self.lamps)
        self.g.update(4,global_arm(rotation=50),self.lamps)
        self.assertFalse(any(l.on for l in self.lamps.values()))
        self.assertEqual([l.brightness for l in self.lamps.values()],[25,60])
        self.assertTrue(self.g.toggle_committed)
        self.update(4.1,overhead=False,rest=True)
        self.update(4.35,overhead=False,rest=True)
        self.assertTrue(self.g.blocked)
        self.g.update(5.5,{},self.lamps)
        self.assertFalse(self.g.blocked)
        self.assertFalse(any(lamp.on for lamp in self.lamps.values()))

    def test_five_second_cooldown_requires_a_new_hold(self):
        self.toggle()
        for i in range(50):
            self.update(.5+i*.1)
        self.update(5.49)
        self.assertTrue(self.g.blocked)
        self.update(5.5)
        self.assertFalse(self.g.blocked)
        self.assertFalse(any(lamp.on for lamp in self.lamps.values()))
        self.toggle(start=5.6)
        self.assertTrue(all(lamp.on for lamp in self.lamps.values()))

    def test_opening_hand_does_not_shorten_cooldown(self):
        self.toggle()
        self.update(.6,hand="NOT_FIST")
        self.update(.9,hand="NOT_FIST")
        self.assertTrue(self.g.blocked)

    def test_both_arms_ambiguous_and_empty_group(self):
        for i,state in enumerate(("OPEN_HAND","CLOSED_FIST","UNKNOWN","CLOSED_FIST")):
            both={**toggle_arm(hand=state),**toggle_arm(side="left",hand=state)}
            self.g.update(i*.2,both,self.lamps)
            self.g.update(i*.2+.1,both,self.lamps)
        self.assertIsNone(self.g.candidate)
        self.assertTrue(self.lamps["L1"].on)
        self.lamps.clear()
        self.update(2)
        self.update(3)
        self.assertIsNone(self.g.candidate)

    def test_brief_uncertainty_pauses_without_counting(self):
        for t in (0,.1,.2,.3,.4):
            self.update(t)
        self.update(.5,hand="UNKNOWN")
        self.assertTrue(self.g.toggle_paused)
        self.assertAlmostEqual(self.g.toggle_elapsed,.4)
        self.update(.6)
        self.update(.69)
        self.assertFalse(self.g.toggle_committed)
        self.update(.7)
        self.assertTrue(self.g.toggle_committed)

    def test_gap_between_frames_resets(self):
        self.update(0)
        self.update(.2)
        self.update(1)
        self.assertAlmostEqual(self.g.toggle_elapsed,0)
        self.assertFalse(self.g.toggle_committed)
        for t in (1.2,1.4):
            self.update(t)
        self.assertFalse(self.g.toggle_committed)
        self.update(1.5)
        self.assertTrue(self.g.toggle_committed)

    def test_open_hand_resets_hold(self):
        for t in (0,.2,.4):
            self.update(t)
        self.update(.49,hand="OPEN_HAND")
        self.assertIsNone(self.g.candidate)
        self.assertFalse(self.g.toggle_committed)
        self.toggle(start=1.)

    def test_missing_hand_cannot_start(self):
        for i in range(15):
            self.update(i*.1,hand=None)
        self.assertIsNone(self.g.candidate)
        self.assertFalse(self.g.toggle_committed)

    def test_other_arm_may_be_out_of_frame_during_hold(self):
        for i in range(5):
            arms = toggle_with_other_arm() if i%2 else toggle_arm()
            self.g.update(i*.1,arms,self.lamps)
        self.assertEqual(self.g.candidate,("right",TOGGLE_ALL))
        self.assertFalse(self.g.toggle_committed)
        self.g.update(.5,toggle_arm(),self.lamps)
        self.assertTrue(self.g.toggle_committed)
        self.assertFalse(any(lamp.on for lamp in self.lamps.values()))

    def test_incomplete_other_pose_does_not_veto_confirmed_fist(self):
        for i in range(6):
            self.g.update(i*.1,{**toggle_arm(),**toggle_arm(side="left",rest=False,hand=None)},self.lamps)
        self.assertTrue(self.g.toggle_committed)

    def test_reject_other_bent_arm(self):
        for i in range(15):
            arms={**toggle_arm(),**global_arm(side="left")}
            self.g.update(i*.1,arms,self.lamps)
        self.assertFalse(self.g.toggle_committed)
        self.assertIsNone(self.g.locked)

    def test_relaxed_angle_allowed_after_strict_start(self):
        self.update(0)
        for i in range(1,6):
            self.update(i*.1,overhead=False,sustain=True)
        self.assertTrue(self.g.toggle_committed)

    def test_relaxed_angle_never_starts_hold(self):
        for i in range(15):
            self.update(i*.1,overhead=False,sustain=True)
        self.assertIsNone(self.g.candidate)
        self.assertFalse(self.g.toggle_committed)

    def test_other_raised_during_hold_cancels(self):
        self.update(0)
        self.update(.2)
        both={**toggle_arm(),**toggle_arm(side="left")}
        self.g.update(.3,both,self.lamps)
        self.assertIsNone(self.g.candidate)
        self.assertFalse(self.g.toggle_committed)

    def test_classifier_accepts_tracked_uncertain_not_invalid(self):
        self.assertEqual(toggle_hand_state(hand_points([1]*4)),"NOT_FIST")
        self.assertEqual(toggle_hand_state(hand_points([0]*4)),"CLOSED_FIST")
        p=hand_points([1]*4)
        for m in (5,9,13,17):
            x=p[m][0]
            p[m+2]=(x,1.65,.76)
            p[m+3]=(x,2.30,1.52)
        self.assertEqual(toggle_hand_state(p),"UNKNOWN")
        mixed=hand_points([0]*4)
        mixed[17:21]=p[17:21]
        self.assertEqual(toggle_hand_state(mixed),"CLOSED_FIST")
        self.assertEqual(toggle_hand_state(hand_points([0,0,0,1])),"NOT_FIST")
        self.assertIsNone(toggle_hand_state([(0.,0.,0.)]*21))

    def test_compact_fist_remains_detectable_when_one_finger_is_unreliable(self):
        points = hand_points([0]*4)
        for m in (5,9,13):
            x,y,z = points[m]
            for step,direction in enumerate((0,45,103),1):
                radians = math.radians(direction)
                y += math.cos(radians)
                z += math.sin(radians)
                points[m+step] = (x,y,z)
        points[19] = points[18]
        for yaw in (0,90,180,270):
            angled = [rotate(rotate(point,"y",yaw),"x",40) for point in points]
            self.assertEqual(toggle_hand_state(angled),"CLOSED_FIST")

    def test_shaka_at_different_camera_angles(self):
        thumb = [(.2,.1,0),(-.25,.25,0),(-.7,.4,0),(-1.15,.55,0)]
        shaka = hand_points([0,0,0,1])
        shaka[1:5] = thumb
        for handedness in (-1,1):
            for yaw in (0,90,180,270):
                for pitch in (0,40,65):
                    angled = [rotate(rotate((handedness*x,y,z),"y",yaw),"x",pitch)
                              for x,y,z in shaka]
                    self.assertEqual(toggle_hand_state(angled),"SHAKA")

        for fingers in ([1,0,0,1], [1,1,1,1]):
            points = hand_points(fingers)
            points[1:5] = thumb
            self.assertEqual(toggle_hand_state(points),"NOT_FIST")
        shaka[4] = (.1,.8,0)
        self.assertEqual(toggle_hand_state(shaka),"NOT_FIST")

    def test_shaka_toggles_all_after_hold(self):
        self.toggle(hand="SHAKA")
        self.assertFalse(any(lamp.on for lamp in self.lamps.values()))
        self.update(5.49,hand="SHAKA")
        self.assertTrue(self.g.blocked)
        self.update(5.5,hand="SHAKA")
        self.assertFalse(any(lamp.on for lamp in self.lamps.values()))
        self.toggle(start=5.6,hand="SHAKA")
        self.assertTrue(all(lamp.on for lamp in self.lamps.values()))

    def test_wrist_crop_retries_in_original_pixel_coordinates(self):
        frame = np.zeros((120,160,3),dtype=np.uint8)
        world = [SimpleNamespace(x=x,y=y,z=z) for x,y,z in hand_points([0]*4)]

        def find_hand(span, wrist_offset=0):
            def detect(crop):
                self.assertEqual(crop.shape,(224,224,3))
                points = [SimpleNamespace(x=.5+wrist_offset,y=.5) for _ in range(21)]
                points[5].x -= span/2
                points[17].x += span/2
                return SimpleNamespace(hand_landmarks=[points],hand_world_landmarks=[world])
            return detect

        self.assertEqual(retry_toggle_hand(frame,(80,60),30,find_hand(.30),16),"CLOSED_FIST")
        self.assertIsNone(retry_toggle_hand(frame,(80,60),30,find_hand(.10),16))
        self.assertIsNone(retry_toggle_hand(frame,(80,60),30,find_hand(.30,.35),16))

    def test_dim_commit_prevents_overhead_toggle_during_cooldown(self):
        self.g.update(0,global_arm(),self.lamps)
        self.g.update(.6,global_arm(),self.lamps)
        self.g.update(.7,global_arm(hand="CLOSED_FIST"),self.lamps)
        self.assertTrue(self.g.global_committed)
        for i in range(9):
            self.update(.8+i*.1)
        self.assertTrue(self.g.global_committed)
        self.assertTrue(self.lamps["L1"].on)
        self.update(1.7)
        self.assertFalse(self.g.blocked)
        self.assertTrue(self.lamps["L1"].on)
        self.toggle(start=2.)
        self.assertFalse(self.lamps["L1"].on)


if __name__ == "__main__":
    unittest.main()
