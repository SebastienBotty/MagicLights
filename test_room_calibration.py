import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from main import lamp_labels
from pointing3d import Room, coordinates, spatial_target
from room_calibration import camera_matrix, fit_room, reprojection_limit


class MeasuredRoomTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name)/"room.json"
        self.size = (1280,720)
        angle = math.radians(40)
        self.rotation = np.array(((1,0,0),(0,-math.sin(angle),-math.cos(angle)),
                                  (0,math.cos(angle),-math.sin(angle))))
        self.center = np.array((1.5,0,2.7))
        self.translation = -self.rotation @ self.center
        self.intrinsics = Room(self.path,self.size,camera_matrix(self.size,75),np.zeros(5))
        self.world = np.asarray(((.4,2.,0),(2.6,2.,0),(.4,5.2,0),(2.6,5.2,0),
                                 (.55,3.,.85),(2.4,4.2,1.3),(.8,4.8,1.1),(2.1,2.8,.65)))
        self.pixels = self.image(self.world)

    def image(self, points):
        return self.intrinsics.project(np.asarray(points) @ self.rotation.T + self.translation)

    def test_refines_approximate_fov_and_reprojects_measured_points(self):
        room,projected,errors = fit_room(self.path,self.size,self.world,self.pixels,horizontal_fov=65)
        rotation,translation = room.world_pose
        np.testing.assert_allclose(-rotation.T @ translation,self.center,atol=.005)
        np.testing.assert_allclose(projected,self.pixels,atol=.05)
        self.assertLess(errors.max(),.05)
        self.assertAlmostEqual(room.matrix[0,0],self.intrinsics.matrix[0,0],places=2)

    def test_lamp_heights_and_offscreen_lamps_use_saved_room_coordinates(self):
        room,_,_ = fit_room(self.path,self.size,self.world,self.pixels,intrinsics=self.intrinsics)
        expected = (1.1,3.8,1.3)
        pixel = self.image([expected])[0]
        near = room.target_at_height(pixel,1.3)
        far = room.target_at_height(pixel,1.7)
        self.assertEqual(room.target_at_height(pixel,0.)[2],0.)
        offscreen = coordinates("1,5 1 4")
        room.save({"L1":near,"L2":far,"L3":offscreen})
        loaded = Room.load(self.path)
        points = loaded.camera_targets()
        np.testing.assert_allclose(loaded.targets["L1"],expected,atol=.001)
        np.testing.assert_allclose(loaded.project([points["L1"],points["L2"]]),[pixel,pixel],atol=.05)
        self.assertGreater(np.linalg.norm(points["L1"]-points["L2"]),.3)
        labels,outside = lamp_labels(loaded)
        self.assertEqual(outside,{"L3"})
        self.assertEqual(set(labels),{"L1","L2","L3"})
        start = self.rotation @ np.array((.5,3.4,.75)) + self.translation
        tip = start+.12*(points["L3"]-start)
        self.assertEqual(spatial_target(start,tip,points),"L3")
        with self.assertRaisesRegex(ValueError,"in front of the camera"):
            loaded.target_at_height(pixel,3.)

    def test_uncalibrated_points_report_degeneracy_and_large_pixel_errors(self):
        floor = self.world.copy()
        floor[:,2] = 0
        with self.assertRaisesRegex(ValueError,"different heights"):
            fit_room(self.path,self.size,floor,self.image(floor),horizontal_fov=75)
        shifted = self.pixels.copy()
        shifted[-1] += (40,-25)
        _,_,errors = fit_room(self.path,self.size,self.world,shifted,intrinsics=self.intrinsics)
        self.assertGreater(errors.max(),reprojection_limit(self.size))
