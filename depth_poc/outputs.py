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


def with_depth_scale(image, low, high):
    height,width = image.shape[:2]
    height_with_scale = max(height,160)
    canvas = np.full((height_with_scale,width+128,3),24,dtype=np.uint8)
    canvas[:height,:width] = image
    top,bottom = 38,height_with_scale-21
    intensity = np.zeros((bottom-top+1,1),dtype=np.uint8)
    if high > low:
        intensity[:,0] = np.rint(np.linspace(255,0,len(intensity))).astype(np.uint8)
    canvas[top:bottom+1,width+12:width+30] = cv2.applyColorMap(intensity,cv2.COLORMAP_TURBO)
    font = cv2.FONT_HERSHEY_SIMPLEX
    ink = (240,240,240)
    cv2.putText(canvas,"Z (m)",(width+12,22),font,.53,ink,1,cv2.LINE_AA)
    if high > low:
        ticks = zip(np.linspace(top,bottom,5),np.linspace(high,low,5),(">=","","","","<="))
    else:
        ticks = [((top+bottom)/2,low,"~")]
    for row,value,prefix in ticks:
        y = round(row)
        cv2.line(canvas,(width+30,y),(width+36,y),ink,1)
        cv2.putText(canvas,f"{prefix}{value:.2f}",(width+41,y+4),font,.43,ink,1,cv2.LINE_AA)
    return canvas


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
    write_image(directory/"depth.png",with_depth_scale(color,low,high))
    write_image(directory/"overlay.png",with_depth_scale(overlay,low,high))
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


def inspect_window(directory, depth, radius, scale=None):
    image = load_image(directory/"capture.jpg")
    if image.shape[:2] != depth.shape:
        raise ValueError("La capture et la carte ne correspondent pas.")
    height,width = depth.shape
    overlay_path = directory/"overlay.png"
    if scale is not None and overlay_path.is_file():
        overlay = load_image(overlay_path)
        if overlay.shape[0] >= height and overlay.shape[1] >= width:
            image = with_depth_scale(overlay[:height,:width],*scale)
    title = "Light Points - depth inspection"

    def clicked(event, x, y, flags, userdata):
        if event != cv2.EVENT_LBUTTONDOWN or not (0 <= x < width and 0 <= y < height):
            return
        sample = sample_depth(depth,x,y,radius)
        print(json.dumps(sample,allow_nan=False),flush=True)
        frame = image.copy()
        cv2.drawMarker(frame,(x,y),(0,255,255))
        value,median = (f"{sample[key]:.2f} m" if sample[key] is not None else "--"
                        for key in ("depth_m","median_depth_m"))
        text = f"({x}, {y})  Z: {value}  median: {median}"
        cv2.rectangle(frame,(0,0),(width-1,min(32,height-1)),(0,0,0),-1)
        cv2.putText(frame[:,:width],text,(5,22),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1,cv2.LINE_AA)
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
