"""Calibrate a fixed webcam from landmarks measured in the room."""

from math import radians, tan

import cv2
import numpy as np
from scipy.optimize import least_squares

from pointing3d import Room, coordinates


def camera_matrix(size, horizontal_fov):
    width,height = size
    focal = width/(2*tan(radians(horizontal_fov)/2))
    return np.array(((focal,0,(width-1)/2),(0,focal,(height-1)/2),(0,0,1.)))


def reprojection_limit(size):
    return max(4.,.005*max(size))


def fit_room(path, size, world, pixels, horizontal_fov=None, intrinsics=None):
    world = np.asarray(world,dtype=np.float64)
    pixels = np.asarray(pixels,dtype=np.float64)
    if (len(world) < 6 or len(np.unique(world,axis=0)) < 6 or len(np.unique(pixels,axis=0)) < 6
            or np.linalg.matrix_rank(world-world.mean(axis=0)) < 3):
        raise ValueError("Mark at least 6 distinct points on the floor and at different heights")
    if intrinsics is None:
        matrix,distortion = camera_matrix(size,horizontal_fov),np.zeros(5)
    else:
        if intrinsics.size != size:
            raise ValueError("Use the same resolution as the saved camera calibration")
        matrix,distortion = intrinsics.matrix,intrinsics.distortion

    try:
        found,rotation,translation = cv2.solvePnP(world,pixels,matrix,distortion,flags=cv2.SOLVEPNP_SQPNP)
        if not found:
            raise ValueError("Camera pose could not be estimated. Check the reference points")
        if intrinsics is None:
            initial_focal = matrix[0,0]

            def residual(params):
                candidate = matrix.copy()
                candidate[0,0] = candidate[1,1] = params[6]
                projected,_ = cv2.projectPoints(world,params[:3],params[3:6],candidate,distortion)
                return (projected.reshape(-1,2)-pixels).ravel()

            fit = least_squares(residual,np.r_[rotation.ravel(),translation.ravel(),initial_focal],
                                bounds=([-np.inf]*6+[.75*initial_focal],[np.inf]*6+[1.25*initial_focal]))
            if not fit.success:
                raise ValueError("Camera pose could not be refined. Check the horizontal FOV")
            rotation,translation = fit.x[:3],fit.x[3:6]
            matrix[0,0] = matrix[1,1] = fit.x[6]
        else:
            rotation,translation = cv2.solvePnPRefineLM(world,pixels,matrix,distortion,rotation,translation)
        rotation,_ = cv2.Rodrigues(rotation)
    except cv2.error as error:
        raise ValueError("Camera pose could not be estimated. Check the reference points") from error

    translation = translation.ravel()
    camera_center = -rotation.T @ translation
    camera_points = world @ rotation.T + translation
    if camera_center[2] <= 0 or np.any(camera_points[:,2] <= 0):
        raise ValueError("Check the axes: Z must point up, with X to Y counterclockwise from above")
    room = Room(path,size,matrix,distortion,world_pose=dict(rotation=rotation,translation=translation))
    projected = room.project(camera_points)
    errors = np.linalg.norm(projected-pixels,axis=1)
    return room,projected,errors


def capture_room_points(path, camera, horizontal_fov=None, intrinsics=None):
    title = "Calibrate room from measured points"
    snapshot, pending, entry, entry_error = None, None, "", ""
    pixels, world = [], []
    fitted = None
    message = "Keep the camera fixed | Space: freeze frame | Q: cancel"

    def mouse(event, x, y, _flags, _data):
        nonlocal pending, entry, entry_error, fitted, message
        if snapshot is None or not (0 <= x < snapshot.shape[1] and 0 <= y < snapshot.shape[0]):
            return
        if event == cv2.EVENT_LBUTTONDOWN:
            pending,entry,entry_error,fitted = (x,y),"","",None
        if event == cv2.EVENT_RBUTTONDOWN and pixels:
            distances = np.linalg.norm(np.asarray(pixels)-(x,y),axis=1)
            index = distances.argmin()
            if distances[index] < 20:
                pixels.pop(index)
                world.pop(index)
                fitted,message = None,"Click a measured point | Enter: fit camera pose"

    try:
        cv2.namedWindow(title,cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(title,mouse)
        while True:
            if snapshot is None:
                ok,frame = camera.read()
                if not ok:
                    raise ValueError("No frame from the webcam")
            else:
                frame = snapshot
            preview = frame.copy()
            for index,point in enumerate(pixels):
                cv2.circle(preview,point,5,(0,210,255),2,cv2.LINE_AA)
                cv2.putText(preview,str(index+1),(point[0]+7,point[1]-6),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,210,255),2)
            if fitted is not None:
                room,projected,errors = fitted
                for observed,predicted,error in zip(pixels,projected,errors):
                    drawn = tuple(map(int,np.clip(predicted,(-frame.shape[1],-frame.shape[0]),
                                                  (2*frame.shape[1],2*frame.shape[0]))))
                    color = (60,220,60) if error <= reprojection_limit(room.size) else (60,60,255)
                    cv2.line(preview,observed,drawn,color,1,cv2.LINE_AA)
                    cv2.drawMarker(preview,drawn,color,cv2.MARKER_CROSS,12,2)
            status = message
            if pending is not None:
                cv2.circle(preview,pending,6,(0,210,255),2,cv2.LINE_AA)
                status = entry_error or f"X Y Z in meters: {entry}_ | Enter: add | Esc: cancel point"
            cv2.rectangle(preview,(0,0),(frame.shape[1],32),(22,22,22),-1)
            cv2.putText(preview,status,(8,22),cv2.FONT_HERSHEY_SIMPLEX,.51,(240,240,240),1,cv2.LINE_AA)
            cv2.imshow(title,preview)
            key = cv2.waitKey(1)&0xff
            if key == ord("q") or cv2.getWindowProperty(title,cv2.WND_PROP_VISIBLE) < 1:
                return False
            if pending is not None:
                if key == 27:
                    pending,entry,entry_error = None,"",""
                elif key in (10,13):
                    try:
                        position = coordinates(entry)
                        if position[2] < 0:
                            raise ValueError("Z is the height above the floor")
                    except ValueError as error:
                        entry_error = str(error)
                        continue
                    pixels.append(pending)
                    world.append(position)
                    pending,entry,entry_error = None,"",""
                    message = f"{len(pixels)} points | Click another | Right click: remove | Enter: fit"
                elif key in (8,127):
                    entry,entry_error = entry[:-1],""
                elif key in b"0123456789.,- " and len(entry) < 40:
                    entry += chr(key)
                    entry_error = ""
            elif key == 27:
                return False
            elif snapshot is None and key == ord(" "):
                snapshot = frame.copy()
                message = "Click points at known positions on the floor and at different heights"
            elif snapshot is not None and key in (10,13):
                confirm = fitted is not None
                if fitted is None:
                    size = (frame.shape[1],frame.shape[0])
                    try:
                        fitted = fit_room(path,size,world,pixels,horizontal_fov,intrinsics)
                    except ValueError as error:
                        message = str(error)
                        continue
                room,_,errors = fitted
                limit = reprojection_limit(room.size)
                if errors.max() > limit:
                    message = f"Max error {errors.max():.1f} px (limit {limit:.1f}). Replace the mismatched points."
                elif confirm:
                    room.save({})
                    return True
                else:
                    message = f"Max error {errors.max():.1f} px | Enter: save | Right click: remove point"
    finally:
        cv2.destroyAllWindows()
