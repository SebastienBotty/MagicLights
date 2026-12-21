"""One-frame, local MoGe-2 estimation for the fixed webcam."""

from hashlib import file_digest
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import cv2
import numpy as np
from scipy.optimize import least_squares

from pointing3d import Room


MODEL = Path(__file__).resolve().with_name(".moge-v2s-local.onnx")
MODEL_URL = ("https://huggingface.co/ShaderError/perspectra-moge-2-vits-normal-onnx/resolve/"
             "38874aa32f6ede2a6c361f6e8ae83abd3484e631/model.onnx")
MODEL_SHA256 = "24eacb5dc7a2c54c7bc98f7de085ffbed79ad006ea5b664c2c2cdc02ff3a52f0"


def verify_weights(path):
    with path.open("rb") as file:
        if file_digest(file,"sha256").hexdigest() != MODEL_SHA256:
            raise ValueError(f"Unexpected depth model checksum: {path}")


def depth_session():
    try:
        import onnxruntime as ort
    except ImportError as error:
        raise ValueError("Install the depth dependencies with python -m pip install -r requirements-depth.txt.") from error

    if MODEL.is_file():
        verify_weights(MODEL)
    else:
        partial = None
        try:
            print("Downloading MoGe-2 depth model (141 MB) for local inference.",flush=True)
            with urlopen(MODEL_URL,timeout=60) as response:
                with NamedTemporaryFile(dir=MODEL.parent,prefix=".moge-v2s-",suffix=".part",delete=False) as file:
                    partial = Path(file.name)
                    copyfileobj(response,file)
            verify_weights(partial)
            partial.replace(MODEL)
        finally:
            if partial is not None:
                partial.unlink(missing_ok=True)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    return ort.InferenceSession(str(MODEL),sess_options=options,providers=["CPUExecutionProvider"])


def recover_camera(points, mask, metric_scale, size):
    """Recover focal length and the depth offset from MoGe's affine point map."""
    height,width = mask.shape
    step = max(1,min(height,width)//40)
    y,x = np.mgrid[:height:step,:width:step]
    image = np.stack(((x+.5-width/2)/width,(y+.5-height/2)/width),axis=-1)
    sampled = points[::step,::step]
    valid = (mask[::step,::step] > .5) & np.isfinite(sampled).all(axis=-1)
    observed, predicted = image[valid], sampled[valid].astype(np.float64)
    if len(predicted) < 40 or min(np.ptp(observed,axis=0)) < .2 or not np.isfinite(metric_scale) or metric_scale <= 0:
        raise ValueError("Too little reliable depth. Capture a clearer view of the room.")
    xy,z = predicted[:,:2],predicted[:,2:]
    # f * xy / (z + shift) = observed in units of image width.
    design = np.column_stack((observed.ravel(),-xy.ravel()))
    shift,focal = np.linalg.lstsq(design,(-observed*z).ravel(),rcond=None)[0]
    min_shift = float(-z.min()+1e-4)

    def residual(estimate):
        offset, lens = estimate
        return (lens*xy/(z+offset)-observed).ravel()

    fit = least_squares(residual,(max(shift,min_shift),max(focal,.05)),
                        bounds=((min_shift,.05),(np.inf,np.inf)),loss="soft_l1",f_scale=.01)
    shift,focal = fit.x
    if not fit.success or np.median(np.abs(fit.fun)) > .03:
        raise ValueError("The estimated camera geometry is inconsistent. Capture a clearer image.")
    native_width,native_height = size
    focal *= native_width
    # shortcut: assume a centered pinhole lens; use the checkerboard for measured distortion.
    matrix = ((focal,0,(native_width-1)/2),(0,focal,(native_height-1)/2),(0,0,1))
    depth = (points[...,2]+shift)*metric_scale
    good = (mask > .5) & np.isfinite(depth) & (depth > 0) & (depth < 1000.)
    depth_mm = np.rint(np.where(good,depth,0)*1000).astype(np.int32)
    return matrix,depth_mm


def estimate_frame(frame, session, path):
    height,width = frame.shape[:2]
    if width > 640:
        frame = cv2.resize(frame,(640,round(height*640/width)),interpolation=cv2.INTER_AREA)
    image = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB).astype(np.float32)/255.
    points,mask,scale = session.run(["points","mask","scale"],
                                    {"image":image.transpose(2,0,1)[None],"num_tokens":np.array(1200,dtype=np.int64)})
    matrix,depth_mm = recover_camera(points[0],mask[0],float(scale[0]),(width,height))
    return Room(path,(width,height),matrix,np.zeros(5),depth_mm=depth_mm)


def capture_room_depth(path, camera):
    title = "Estimate room depth"
    message = "Keep people out of frame | Space: estimate depth | Q: cancel"
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                raise ValueError("No frame from the webcam")
            preview = frame.copy()
            cv2.putText(preview,message,(8,24),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,210,255),2,cv2.LINE_AA)
            cv2.imshow(title,preview)
            key = cv2.waitKey(1)&0xff
            if key in (ord("q"),27) or cv2.getWindowProperty(title,cv2.WND_PROP_VISIBLE) < 1:
                return False
            if key == ord(" "):
                print("Estimating room depth locally from the captured image.",flush=True)
                room = estimate_frame(frame,depth_session(),path)
                room.save({})
                return True
    finally:
        cv2.destroyAllWindows()
