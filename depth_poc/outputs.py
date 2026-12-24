"""Save depth artifacts and inspect coordinates without changing raw values."""

import json

import cv2
import numpy as np

from .acquisition import load_image


def write_image(path, image):
    ok, encoded = cv2.imencode(path.suffix,image)
    if not ok:
        raise ValueError(f"Impossible d’encoder {path.name}.")
    path.write_bytes(encoded.tobytes())


def write_results(directory, image, depth):
    if depth.shape != image.shape[:2]:
        raise ValueError("La carte de profondeur doit avoir la résolution de l’image.")
    valid = np.isfinite(depth) & (depth > 0)
    if not valid.any():
        raise ValueError("Aucune profondeur valide à visualiser.")
    low,high = map(float,np.percentile(depth[valid],[2,98]))
    intensity = np.zeros(depth.shape,dtype=np.uint8)
    if high > low:
        intensity[valid] = np.rint(255*np.clip((depth[valid]-low)/(high-low),0,1)).astype(np.uint8)
    color = cv2.applyColorMap(intensity,cv2.COLORMAP_TURBO)
    color[~valid] = 0
    overlay = cv2.addWeighted(image,.55,color,.45,0.)
    overlay[~valid] = image[~valid]

    directory.mkdir(parents=True,exist_ok=False)
    write_image(directory/"capture.jpg",image)
    np.save(directory/"depth.npy",depth,allow_pickle=False)
    write_image(directory/"depth.png",color)
    write_image(directory/"overlay.png",overlay)
    return {"visualization_percentiles_m":[low,high], "valid_fraction":float(valid.mean())}


def sample_depth(depth, x, y, radius):
    if depth.ndim != 2 or not (0 <= x < depth.shape[1] and 0 <= y < depth.shape[0]) or radius < 0:
        raise ValueError("Pixel hors de la carte ou rayon négatif.")
    height,width = depth.shape
    area = depth[max(y-radius,0):min(y+radius+1,height),max(x-radius,0):min(x+radius+1,width)]
    valid = area[np.isfinite(area) & (area > 0)]
    value = float(depth[y,x])
    return {"x":x,"y":y,"depth_m":value if np.isfinite(value) and value > 0 else None,
            "median_depth_m":float(np.median(valid)) if valid.size else None,"valid_pixels":int(valid.size),
            "radius_px":radius}


def inspect_window(directory, depth, radius):
    image = load_image(directory/"capture.jpg")
    if image.shape[:2] != depth.shape:
        raise ValueError("La capture et la carte ne correspondent pas.")
    title = "Light Points - depth inspection"

    def clicked(event, x, y, flags, userdata):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        sample = sample_depth(depth,x,y,radius)
        print(json.dumps(sample,allow_nan=False),flush=True)
        frame = image.copy()
        cv2.drawMarker(frame,(x,y),(0,255,255))
        value,median = (f"{sample[key]:.2f} m" if sample[key] is not None else "--"
                        for key in ("depth_m","median_depth_m"))
        text = f"({x}, {y})  Z: {value}  median: {median}"
        cv2.rectangle(frame,(0,0),(frame.shape[1],32),(0,0,0),-1)
        cv2.putText(frame,text,(5,22),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1,cv2.LINE_AA)
        cv2.imshow(title,frame)

    cv2.namedWindow(title,cv2.WINDOW_AUTOSIZE)
    try:
        cv2.setMouseCallback(title,clicked)
        cv2.imshow(title,image)
        while cv2.getWindowProperty(title,cv2.WND_PROP_VISIBLE) >= 1:
            if cv2.waitKey(40)&255 in (27,ord("q")):
                break
    finally:
        cv2.destroyWindow(title)
