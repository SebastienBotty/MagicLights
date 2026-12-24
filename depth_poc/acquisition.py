"""Acquire unannotated BGR images for the depth experiment."""

from time import sleep
from types import SimpleNamespace

import cv2
import numpy as np


def load_image(path):
    image = cv2.imdecode(np.frombuffer(path.read_bytes(),dtype=np.uint8),cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Image illisible : {path}")
    return image


def images(args, count=1):
    if args.image:
        for path in args.image:
            yield load_image(path)
        return

    if args.picamera2 is not None:
        try:
            from picamera2 import Picamera2
        except ImportError as error:
            raise RuntimeError("Installez python3-picamera2 via apt et utilisez un venv --system-site-packages.") from error
        camera = Picamera2(args.picamera2)
        try:
            height = {640:480,1280:720,1920:1080}[args.width]
            # Picamera2's RGB888 is B, G, R in the NumPy array.
            config = camera.create_preview_configuration(main={"size":(args.width,height),"format":"RGB888"},
                                                         buffer_count=2,queue=False)
            camera.configure(config)
            camera.start()
            sleep(1.)
            for _ in range(count):
                yield camera.capture_array("main")
        finally:
            camera.close()
        return

    from main import open_camera

    camera = open_camera(cv2,SimpleNamespace(camera=args.webcam,width=args.width))
    try:
        for index in range(count+4):
            ok, frame = camera.read()
            if not ok or frame is None:
                raise RuntimeError("La webcam n’a fourni aucune image.")
            if index >= 4:
                yield frame
    finally:
        camera.release()
