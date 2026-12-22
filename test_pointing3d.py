from math import radians, tan
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from geometry import Gesture, Lamp, arm_points_away_from_rest, target_for
from pointing3d import Room, spatial_target


class RoomTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.room = Room(Path(temporary.name)/"room.json",(1280,720),
                         ((850,0,640),(0,850,360),(0,0,1)),(.03,-.01,0,0,0))

    def test_click_and_range_place_persistent_targets(self):
        pixel = (740,280)
        near = self.room.place_target(pixel,3.)
        far = self.room.place_target(pixel,6.)
        self.room.save({"L1":near,"L2":far})
        loaded = Room.load(self.room.path)
        np.testing.assert_allclose(loaded.project(list(loaded.targets.values())),(pixel,pixel),atol=1e-5)
        np.testing.assert_allclose(np.linalg.norm(list(loaded.targets.values()),axis=1),(3.,6.))
        with self.assertRaises(ValueError):
            self.room.place_target(pixel,float("nan"))

    def test_depth_suggestions_need_a_distinct_independent_measurement(self):
        depth_mm = np.full((36,64),1000,dtype=np.int32)
        depth_mm[:,32:] = 2000
        room = Room(self.room.path,self.room.size,self.room.matrix,self.room.distortion,depth_mm=depth_mm)
        near,far = (300,360),(900,360)
        measured = 2*room.estimated_distance(near)
        reference,_ = room.check_distance(near,measured)
        room.save({"L1":room.place_target(near,measured)},reference)
        self.assertAlmostEqual(room.estimated_distance(near),measured)
        self.assertFalse(room.depth_check["verified"])

        repeated,_ = room.check_distance(near,measured+.5)
        inconsistent,_ = room.check_distance(far,room.estimated_distance(far)+1.)
        self.assertFalse(repeated["verified"])
        self.assertFalse(inconsistent["verified"])

        measured_far = room.estimated_distance(far)+.1
        verified,_ = room.check_distance(far,measured_far)
        room.save({**room.targets,"L2":room.place_target(far,measured_far)},verified)
        restored = Room.load(room.path)
        self.assertTrue(restored.depth_check["verified"])
        self.assertAlmostEqual(restored.estimated_distance(near),measured)
        self.assertAlmostEqual(np.linalg.norm(restored.targets["L2"]),measured_far)

    def test_recover_pose_and_distinguish_aligned_lamps_without_hips(self):
        anchors = np.array([(-.18,0,0),(.18,0,0),(-.08,-.24,.03),(.08,-.24,.03),
                            (0,-.21,-.08),(-.32,.16,.07),(-.41,.32,.01)])
        lamps = {"L1":self.room.place_target((670,250),3.),
                 "L2":self.room.place_target((670,250),6.)}
        for position, rotation in (((-1.1,.2,2.),(.1,.4,0.)),
                                   ((1.3,.4,7.),(.25,-.6,.1)),
                                   ((1.8,.65,4.5),(1.2,.35,.3))):
            matrix, _ = cv2.Rodrigues(np.array(rotation))
            camera_anchors = anchors @ matrix.T + position
            pixels = self.room.project(camera_anchors)
            transform = self.room.pose_transform(anchors,pixels)
            self.assertIsNotNone(transform)
            np.testing.assert_allclose(transform[1],position,atol=.02)
            for name,target in lamps.items():
                shoulder = camera_anchors[1]
                aim = target-shoulder
                aim /= np.linalg.norm(aim)
                camera_arm = np.array([shoulder,shoulder+.27*aim,shoulder+.54*aim])
                world_arm = (camera_arm-position) @ matrix
                aligned = self.room.arm_in_camera(world_arm,self.room.project(camera_arm),transform)
                self.assertIsNotNone(aligned)
                self.assertEqual(spatial_target(*aligned[1:],lamps),name)

    def test_pose_fit_rejects_insufficient_or_collinear_image_points(self):
        self.assertIsNone(self.room.pose_transform(np.zeros((5,3)),np.zeros((5,2))))
        self.assertIsNone(self.room.pose_transform(np.zeros((6,3)),[(n,n) for n in range(6)]))

    def test_ambiguous_and_behind_lamps_are_ignored(self):
        self.assertIsNone(spatial_target((0,0,0),(0,0,1),{"L1":(0,0,3),"L2":(.1,0,4)}))
        self.assertIsNone(spatial_target((0,0,0),(0,0,1),{"L1":(0,0,.5)}))

    def test_pointing_zone_defaults_to_eighteen_degrees_in_2d_and_3d(self):
        for angle, expected in ((17.9,"L1"),(18.1,None)):
            offset = tan(radians(angle))
            self.assertEqual(target_for((0,0),(30,0),{"L1":(130,100*offset)}),expected)
            self.assertEqual(spatial_target((0,0,0),(0,0,1),{"L1":(offset,0,2)}),expected)

    def test_downward_pointing_is_distinct_from_arm_at_rest(self):
        self.assertTrue(arm_points_away_from_rest((0,0,0),(.4,.25,.1),(0,-1,0)))
        self.assertFalse(arm_points_away_from_rest((0,0,0),(.04,.5,.1),(0,-1,0)))

    def test_two_finger_ray_can_recover_wrist_depth_without_an_arm(self):
        hand = np.zeros((21,3))
        hand[[5,9,13,17]] = [(-.03,.01,.03),(-.01,0,.05),(.01,.01,.04),(.03,.02,.03)]
        hand[[8,12]] = hand[[5,9]] + (0,0,.11)
        for wrist in (np.array((.3,.2,2)),np.array((-.8,.5,6))):
            pixels = self.room.project(hand+wrist)
            ray = self.room.two_finger_ray(pixels,hand)
            self.assertIsNotNone(ray)
            np.testing.assert_allclose(ray,self.room.two_finger_ray(pixels,hand,wrist),atol=.001)
            target = ray[1]+(0,0,1)
            self.assertEqual(spatial_target(*ray,{"L1":target,"L2":target+(.6,0,0)}),"L1")
        collapsed = np.tile(pixels[0],(21,1))
        self.assertIsNone(self.room.two_finger_ray(collapsed,hand))

    def test_index_direction_uses_camera_depth_and_pixel_direction(self):
        hand = np.zeros((21,3))
        hand[5,2] = .02
        hand[8,2] = .05
        points = np.zeros((21,2))
        points[5] = (650,360)
        points[8] = (675,360)
        ray = self.room.index_ray(points,hand,(0,0,3))
        np.testing.assert_allclose(self.room.project(ray),points[[5,8]],atol=1e-5)
        np.testing.assert_allclose(ray[:,2],(3.02,3.05))
        points[8] = points[5]
        self.assertIsNone(self.room.index_ray(points,hand,(0,0,3)))


class SpatialGestureTest(unittest.TestCase):
    def setUp(self):
        self.gesture = Gesture()
        self.lamps = {"L1":Lamp()}

    def update(self, now, angle=170, hand=None, axis=(1,0,0), eligible=True, target="L1", **extra):
        arm = dict(angle=angle,hand=hand,upper_arm=axis,eligible=eligible,target=target,spatial=True,**extra)
        self.gesture.update(now,{"right":arm},self.lamps)

    def test_select_and_bend_without_visible_fingers(self):
        self.update(0, toggle_pose=True)
        self.update(.81, toggle_pose=True)
        self.assertEqual(self.gesture.locked,"L1")
        self.assertFalse(self.lamps["L1"].on)
        self.update(1.,angle=100,eligible=False,target=None)
        self.update(1.21,angle=100,eligible=False,target=None)
        self.assertTrue(self.lamps["L1"].on)
        self.assertIsNone(self.gesture.locked)

    def test_lowering_the_whole_arm_does_not_count_as_bending_to_toggle(self):
        self.update(0.)
        self.update(.81)
        self.update(1.,angle=100,axis=(0,1,0),eligible=False,target=None)
        self.update(1.21,angle=100,axis=(0,1,0),eligible=False,target=None)
        self.assertFalse(self.lamps["L1"].on)

    def test_pointing_with_bent_arm_needs_deliberate_bend_after_lock(self):
        self.update(0.,angle=100,hand="POINTING")
        self.update(.81,angle=100,hand="POINTING")
        self.update(1.01,angle=100,hand="POINTING")
        self.update(1.22,angle=100,hand="POINTING")
        self.assertEqual(self.gesture.locked,"L1")
        self.assertFalse(self.lamps["L1"].on)
        self.update(1.4,angle=80,hand="POINTING")
        self.update(1.61,angle=80,hand="POINTING")
        self.assertTrue(self.lamps["L1"].on)
