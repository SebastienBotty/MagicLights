"""Calibrated webcam coordinates for virtual targets and body landmarks."""

import json
from math import atan2, degrees, isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np

from geometry import DEFAULT_POINTING_TOLERANCE


def coordinates(text):
    values = tuple(float(part.replace(",",".")) for part in text.split())
    if len(values) != 3 or not all(isfinite(value) for value in values):
        raise ValueError("Enter X Y Z in meters, separated by spaces")
    return np.asarray(values)


class Room:
    def __init__(self, path, size, matrix, distortion, targets=None, depth_mm=None, depth_check=None, world_pose=None):
        self.path = Path(path)
        self.size = tuple(size)
        self.matrix = np.asarray(matrix, dtype=np.float64)
        self.distortion = np.asarray(distortion, dtype=np.float64).reshape(-1)
        self.targets = {name: np.asarray(point, dtype=np.float64)
                        for name, point in (targets or {}).items()}
        self.depth_mm = np.asarray(depth_mm) if depth_mm is not None else None
        self.depth_check = depth_check or {}
        self.world_pose = None
        if world_pose is not None:
            rotation = np.asarray(world_pose["rotation"],dtype=np.float64)
            translation = np.asarray(world_pose["translation"],dtype=np.float64)
            if (rotation.shape != (3,3) or translation.shape != (3,)
                    or not np.isfinite(rotation).all() or not np.isfinite(translation).all()
                    or not np.allclose(rotation @ rotation.T,np.eye(3),atol=1e-6)
                    or np.linalg.det(rotation) <= 0):
                raise ValueError("Invalid camera pose in room coordinates")
            self.world_pose = rotation,translation
        if (len(self.size) != 2 or any(type(n) is not int or n <= 0 for n in self.size)
                or self.matrix.shape != (3, 3) or not np.isfinite(self.matrix).all()
                or min(self.matrix[0,0], self.matrix[1,1]) <= 0
                or not np.allclose(self.matrix[2], (0,0,1))
                or self.distortion.size not in (4,5,8,12,14)
                or not np.isfinite(self.distortion).all()
                or any(not name.startswith("L") or not name[1:].isascii() or not name[1:].isdigit()
                       or point.shape != (3,) or not np.isfinite(point).all()
                       or (point[2] < 0 if self.world_pose is not None else point[2] <= 0)
                       for name, point in self.targets.items())):
            raise ValueError("Invalid camera calibration or lamp coordinates")
        if self.depth_mm is not None and (self.depth_mm.ndim != 2 or not self.depth_mm.size
                or not np.issubdtype(self.depth_mm.dtype,np.integer) or (self.depth_mm < 0).any()):
            raise ValueError("Invalid room depth map")
        if self.depth_check and (self.depth_mm is None
                or not all(isfinite(self.depth_check[key]) and self.depth_check[key] > 0
                           for key in ("scale","reference_m"))
                or type(self.depth_check["verified"]) is not bool):
            raise ValueError("Invalid room depth references")

    @classmethod
    def load(cls, path):
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            return cls(path,data["size"],data["matrix"],data["distortion"],data["targets"],
                       data.get("depth_mm"),data.get("depth_check"),data.get("world_pose"))
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
            raise ValueError(f"Cannot load room {path}: {error}") from error

    def save(self, targets, depth_check=None):
        if depth_check is None:
            depth_check = self.depth_check
        data = dict(size=self.size, matrix=self.matrix.tolist(), distortion=self.distortion.tolist(),
                    targets={name: point.tolist() for name, point in targets.items()})
        if self.depth_mm is not None:
            data.update(depth_mm=self.depth_mm.tolist(),depth_check=depth_check)
        if self.world_pose is not None:
            rotation,translation = self.world_pose
            data["world_pose"] = dict(rotation=rotation.tolist(),translation=translation.tolist())
        temporary = None
        try:
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.path.parent, delete=False) as file:
                temporary = Path(file.name)
                json.dump(data, file, indent=2, allow_nan=False)
            temporary.replace(self.path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        self.targets = targets
        self.depth_check = depth_check

    def camera_targets(self):
        if self.world_pose is None:
            return self.targets
        rotation,translation = self.world_pose
        return {name: rotation @ point + translation for name,point in self.targets.items()}

    def target_at_height(self, pixel, height):
        """Intersect a clicked camera ray with the room plane Z = height."""
        if not isfinite(height) or height < 0:
            raise ValueError("Enter a height at or above the floor")
        rotation,translation = self.world_pose
        origin = -rotation.T @ translation
        ray = rotation.T @ self.rays([pixel])[0]
        if abs(ray[2]) < 1e-6:
            raise ValueError("This ray is parallel to the requested height")
        distance = (height-origin[2])/ray[2]
        if distance <= 0:
            raise ValueError("The clicked ray does not reach that height in front of the camera")
        point = origin+distance*ray
        point[2] = height
        return point

    def estimated_distance(self, pixel):
        if self.depth_mm is None:
            return None
        width, height = self.size
        rows, columns = self.depth_mm.shape
        x,y = pixel
        i,j = int(y*rows/height),int(x*columns/width)
        patch = self.depth_mm[max(0,i-1):i+2,max(0,j-1):j+2]
        valid = patch[patch > 0]
        if self.depth_mm[i,j] == 0 or len(valid) < 3:
            return None
        # The model predicts axial depth, while a distance measured from the lens is radial.
        distance = float(np.median(valid))/1000*np.linalg.norm(self.rays([pixel])[0])
        return float(distance*self.depth_check.get("scale",1.))

    def check_distance(self, pixel, measured):
        """Use one measured range for scale and another as an independent check."""
        current = self.depth_check
        predicted = self.estimated_distance(pixel)
        if self.depth_mm is None:
            return current,""
        if predicted is None:
            return current,"Depth unavailable here. Measured distance saved."
        if not current:
            return dict(scale=measured/predicted,reference_m=measured,verified=False),"First reference saved. Measure a lamp at a different distance."
        if current["verified"]:
            return current,""
        if abs(measured-current["reference_m"]) < .5:
            return current,"Measure a second lamp at least 0.5 m nearer or farther."
        error = abs(predicted-measured)
        if error > max(.20,.10*measured):
            return current,f"Depth differs by {error:.2f} m. Measured distances still required."
        if abs(predicted-current["reference_m"]) < .5:
            return current,"The model sees both lamps at similar distances. Try another lamp."
        return {**current,"verified":True},f"Depth checked (error {error:.2f} m). Suggestions enabled."

    def rays(self, pixels):
        pixels = np.asarray(pixels, dtype=np.float64).reshape(-1,1,2)
        xy = cv2.undistortPoints(pixels,self.matrix,self.distortion).reshape(-1,2)
        return np.column_stack((xy,np.ones(len(xy))))

    def project(self, points):
        zeros = np.zeros(3)
        pixels, _ = cv2.projectPoints(np.asarray(points,dtype=np.float64),zeros,zeros,
                                      self.matrix,self.distortion)
        return pixels.reshape(-1,2)

    def place_target(self, pixel, distance):
        if not isfinite(distance) or distance <= 0:
            raise ValueError("Enter a positive distance in meters")
        ray = self.rays([pixel])[0]
        point = ray/np.linalg.norm(ray)*distance
        if not np.isfinite(point).all() or point[2] <= 0:
            raise ValueError("Invalid lamp position")
        return point

    def pose_transform(self, world, pixels):
        """Fit the estimated skeleton to the camera image using visible joints."""
        world = np.asarray(world,dtype=np.float64)
        pixels = np.asarray(pixels,dtype=np.float64)
        if len(world) < 6:
            return None
        spread = np.linalg.svd(pixels-pixels.mean(axis=0),compute_uv=False)
        if spread[1] < 3:
            return None
        threshold = max(3.,.06*np.ptp(pixels,axis=0).max())
        try:
            ok, rotation, translation, inliers = cv2.solvePnPRansac(
                world,pixels,self.matrix,self.distortion,reprojectionError=threshold,
                flags=cv2.SOLVEPNP_SQPNP)
            if not ok or inliers is None or len(inliers) < max(6,.65*len(world)):
                return None
            kept = inliers.ravel()
            rotation, translation = cv2.solvePnPRefineLM(world[kept],pixels[kept],self.matrix,
                                                        self.distortion,rotation,translation)
        except cv2.error:
            return None
        matrix, _ = cv2.Rodrigues(rotation)
        origin = translation.ravel()
        fitted = world[kept] @ matrix.T + origin
        if not np.isfinite(fitted).all() or np.any(fitted[:,2] <= 0):
            return None
        error = np.linalg.norm(self.project(fitted)-pixels[kept],axis=1)
        if np.median(error) > threshold:
            return None
        return matrix,origin,threshold

    def arm_in_camera(self, world, pixels, transform):
        matrix, origin, threshold = transform
        fitted = np.asarray(world) @ matrix.T + origin
        depths = fitted[:,2]
        if not np.isfinite(fitted).all() or np.any(depths <= 0):
            return None
        if np.max(np.linalg.norm(self.project(fitted)-pixels,axis=1)) > 2*threshold:
            return None
        return self.rays(pixels)*depths[:,None]

    def index_ray(self, pixels, hand_world, wrist):
        base, tip = np.asarray(pixels)[[5,8]]
        if np.linalg.norm(tip-base) < 5:
            return None
        depths = wrist[2]+np.asarray(hand_world)[[5,8],2]-hand_world[0][2]
        if not np.isfinite(depths).all() or np.any(depths <= 0):
            return None
        return self.rays((base,tip))*depths[:,None]

    def two_finger_ray(self, pixels, hand_world, wrist=None):
        """Place the hand's 3D pointing ray in the camera coordinate system."""
        hand = np.asarray(hand_world)
        if wrist is None:
            palm = [0,5,9,13,17]
            rays = self.rays(np.asarray(pixels)[palm])
            offsets = hand[palm[1:]]-hand[0]
            spread = rays[1:,:2]-rays[0,:2]
            scale = np.sum(spread**2)
            if scale < 1e-8:
                return None
            measured = offsets[:,:2]-rays[1:,:2]*offsets[:,2:]
            depth = np.sum(spread*measured)/scale
            error = np.linalg.norm(depth*spread-measured,axis=1)
            if not np.isfinite(depth) or np.any(depth+offsets[:,2] <= 0) or depth <= 0:
                return None
            if np.median(error) > .3*np.linalg.norm(hand[5]-hand[17]):
                return None  # The hand model and the pixel observations disagree about scale.
            wrist = rays[0]*depth
        base, tip = (hand[[5,9]].mean(axis=0),hand[[8,12]].mean(axis=0))
        ray = np.asarray(wrist)+np.stack((base,tip))-hand[0]
        if not np.isfinite(ray).all() or np.any(ray[:,2] <= 0):
            return None
        return ray


def spatial_target(start, tip, targets, tolerance=DEFAULT_POINTING_TOLERANCE, margin=4.):
    """Return the unambiguous lamp lying ahead of a pointing ray in 3D."""
    direction = np.asarray(tip,dtype=np.float64)-start
    length = np.linalg.norm(direction)
    if not isfinite(length) or length < .015:
        return None
    direction /= length
    ranked = []
    for name, point in targets.items():
        offset = np.asarray(point)-tip
        forward = np.dot(offset,direction)
        if forward <= 0:
            continue
        angle = degrees(atan2(np.linalg.norm(np.cross(direction,offset)),forward))
        if angle <= tolerance:
            ranked.append((angle,name))
    ranked.sort()
    if ranked and (len(ranked) == 1 or ranked[1][0]-ranked[0][0] >= margin):
        return ranked[0][1]
    return None


def calibrate_room(path, camera):
    """Capture different views of a planar board with 9 by 6 inner corners."""
    title = "Calibrate webcam"
    board = (9,6)
    grid = np.zeros((board[0]*board[1],3),dtype=np.float32)
    grid[:,:2] = np.mgrid[:board[0],:board[1]].T.reshape(-1,2)
    samples = []
    feedback = "Place the printed 10 x 7 checkerboard in front of the webcam"
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                raise ValueError("No frame from the calibration camera")
            size = (frame.shape[1],frame.shape[0])
            shown = frame.copy()
            for y, line in ((24,f"{len(samples)}/12 | Space: capture | Enter: save | Q: cancel"),
                            (48,feedback)):
                cv2.putText(shown,line,(8,y),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,210,255),2,cv2.LINE_AA)
            cv2.imshow(title,shown)
            key = cv2.waitKey(1)&0xff
            if key in (ord("q"),27) or cv2.getWindowProperty(title,cv2.WND_PROP_VISIBLE) < 1:
                return False
            if key == ord(" "):
                gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
                found, corners = cv2.findChessboardCornersSB(gray,board)
                if not found:
                    feedback = "Checkerboard not found. Show all 9 x 6 inner corners."
                elif any(np.mean(np.linalg.norm(view-corners,axis=2)) < .02*min(size) for view in samples):
                    feedback = "Move or rotate the checkerboard before capturing again."
                else:
                    samples.append(corners)
                    feedback = "Captured. Move and tilt the checkerboard."
            elif key in (10,13):
                if len(samples) < 12:
                    feedback = "Capture at least 12 different views."
                    continue
                try:
                    error, matrix, distortion, _, _ = cv2.calibrateCamera(
                        [grid]*len(samples),samples,size,None,None)
                except cv2.error:
                    feedback = "Calibration failed. Q to retry with more varied views."
                    continue
                if not isfinite(error) or error > 1.5:
                    feedback = "Calibration error too high. Q to retry with clearer views."
                    continue
                Room(path,size,matrix,distortion).save({})
                return True
    finally:
        cv2.destroyAllWindows()
