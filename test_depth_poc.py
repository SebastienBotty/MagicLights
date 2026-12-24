import tempfile
import unittest
from contextlib import closing
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import cv2

from depth_poc.acquisition import images, load_image
from depth_poc.benchmark import depth_difference, peak_rss_bytes
from depth_poc.model import MEAN, STD, estimate, preprocess, reproject_depth
from depth_poc.outputs import inspect_window, sample_depth, write_results


class DepthPocTest(unittest.TestCase):
    def test_preprocess_preserves_ratio_and_normalizes_rgb(self):
        image = np.full((480,640,3),(0,128,255),dtype=np.uint8)
        tensor = preprocess(image,252)
        self.assertEqual(tensor.shape,(1,3,196,252))
        self.assertEqual(tensor.dtype,np.float32)
        self.assertTrue(tensor.flags.c_contiguous)
        expected = (np.array([1.,128/255,0])-MEAN)/STD
        np.testing.assert_allclose(tensor[0,:,20,30],expected,atol=1e-6)
        with self.assertRaises(ValueError):
            preprocess(image,251)

    def test_estimate_reprojects_without_rescaling_depth_values(self):
        session = Mock()
        session.get_inputs.return_value = [SimpleNamespace(name="image")]
        session.run.return_value = [np.full((1,70,98),4.25,dtype=np.float32)]
        depth,size,timing = estimate(np.zeros((110,150,3),dtype=np.uint8),session,98)
        self.assertEqual(size,[98,70])
        self.assertEqual(depth.shape,(110,150))
        np.testing.assert_allclose(depth,4.25)
        self.assertEqual(set(timing),{"preprocess","inference","reproject"})
        self.assertEqual(session.run.call_args.args[1]["image"].shape,(1,3,70,98))
        with self.assertRaises(ValueError):
            reproject_depth(np.zeros((1,3,10,10)),40,30)
        with self.assertRaises(ValueError):
            reproject_depth(np.zeros((1,10,10)),40,30)

    def test_pixel_inspection_clips_window_and_filters_invalid_depths(self):
        depth = np.array([[np.nan,2,6],[1,3,5]],dtype=np.float32)
        sample = sample_depth(depth,0,0,1)
        self.assertIsNone(sample["depth_m"])
        self.assertEqual(sample["median_depth_m"],2.)
        self.assertEqual(sample["valid_pixels"],3)
        self.assertEqual(sample_depth(depth,2,1,0)["depth_m"],5.)
        with self.assertRaises(ValueError):
            sample_depth(depth,-1,0,1)

    def test_save_round_trip_preserves_depth_and_dimensions(self):
        image = np.full((3,4,3),100,dtype=np.uint8)
        depth = np.arange(1,13,dtype=np.float32).reshape(3,4)
        depth[1,2] = np.nan
        before = depth.copy()
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)/"résultat"
            stats = write_results(output,image,depth)
            self.assertAlmostEqual(stats["valid_fraction"],11/12)
            np.testing.assert_array_equal(depth,before)
            np.testing.assert_array_equal(np.load(output/"depth.npy",allow_pickle=False),before)
            self.assertEqual(load_image(output/"capture.jpg").shape,image.shape)
            for name in ("depth.png","overlay.png"):
                visual = load_image(output/name)
                self.assertGreater(visual.shape[1],image.shape[1])
                expected = cv2.applyColorMap(np.array([[255],[0]],dtype=np.uint8),cv2.COLORMAP_TURBO)
                np.testing.assert_array_equal(visual[38,18],expected[0,0])
                np.testing.assert_array_equal(visual[-21,18],expected[1,0])
            np.testing.assert_array_equal(load_image(output/"overlay.png")[1,2],image[1,2])
            with self.assertRaises(FileExistsError):
                write_results(output,image,depth)

    def test_stability_uses_common_valid_pixels(self):
        reference = np.array([[1.,2.,np.nan,4.]])
        current = np.array([[2.,2.,1.,np.nan]])
        result = depth_difference(reference,current)
        self.assertEqual(result["overlap_fraction"],.5)
        self.assertEqual(result["median_abs_difference_m"],.5)
        self.assertAlmostEqual(result["p95_abs_difference_m"],.95)
        with self.assertRaises(ValueError):
            depth_difference(reference,current.T)
        self.assertGreater(peak_rss_bytes(),0)

    def test_graphical_inspection_reports_click(self):
        depth = np.full((48,64),2.5,dtype=np.float32)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"inspection"
            written = write_results(path,np.zeros((48,64,3),dtype=np.uint8),depth)

            def click(title, callback):
                callback(cv2.EVENT_LBUTTONDOWN,10,15,0,None)
                callback(cv2.EVENT_LBUTTONDOWN,80,40,0,None)

            with (patch.object(cv2,"namedWindow"),patch.object(cv2,"imshow"),
                  patch.object(cv2,"setMouseCallback",side_effect=click),patch.object(cv2,"destroyWindow"),
                  patch.object(cv2,"getWindowProperty",return_value=0),patch("sys.stdout",new_callable=StringIO) as stdout):
                inspect_window(path,depth,2,written["visualization_percentiles_m"])
            self.assertIn('"x": 10, "y": 15, "depth_m": 2.5, "median_depth_m": 2.5',stdout.getvalue())
            self.assertEqual(len(stdout.getvalue().splitlines()),1)

    def test_webcam_released_after_single_capture(self):
        frame = np.ones((5,7,3),dtype=np.uint8)
        camera = Mock()
        camera.read.return_value = (True,frame)
        args = SimpleNamespace(image=None,picamera2=None,webcam=1,width=640)
        with patch("main.open_camera",return_value=camera), closing(images(args)) as frames:
            self.assertIs(next(frames),frame)
        camera.release.assert_called_once()

    def test_picamera2_format_and_cleanup(self):
        camera = Mock()
        factory = Mock(return_value=camera)
        args = SimpleNamespace(image=None,picamera2=0,width=640)
        with patch.dict("sys.modules",{"picamera2":SimpleNamespace(Picamera2=factory)}), \
                patch("depth_poc.acquisition.sleep"), closing(images(args)) as frames:
            self.assertIs(next(frames),camera.capture_array.return_value)
        factory.assert_called_once_with(0)
        self.assertEqual(camera.create_preview_configuration.call_args.kwargs["main"],
                         {"size":(640,480),"format":"RGB888"})
        camera.close.assert_called_once()
