"""Local inference with the pinned Depth Anything V2 Hypersim Small export."""

from hashlib import file_digest
from time import perf_counter

import cv2
import numpy as np


MODEL_NAME = "Depth Anything V2 Metric Hypersim Small (ViT-S/14)"
MODEL_REVISION = "999a86e4ce69f32b993015bc44093bb5abe0d591"
MODEL_URL = ("https://huggingface.co/CodeChefJeff/depth2depth-vits-hypersim/resolve/"
             f"{MODEL_REVISION}/da2_metric_hypersim_vits.onnx")
MODEL_SHA256 = "beaeaeacdb66fc067fc82dd30463b255549367dc251d6cdff3db31bc3edf0750"
DEPTH_CONVENTION = {"kind":"metric", "geometry":"axial_z", "unit":"m", "model_max_m":20}
MEAN = np.array([.485,.456,.406],dtype=np.float32)
STD = np.array([.229,.224,.225],dtype=np.float32)


def preprocess(image, size):
    if size < 56 or size % 14:
        raise ValueError("La taille d’inférence doit être un multiple de 14, au minimum 56.")
    height,width = image.shape[:2]
    scale = size/max(height,width)
    new_width,new_height = (14*round(side*scale/14) for side in (width,height))
    if min(new_width,new_height) < 28:
        raise ValueError("Image trop étroite pour cette taille d’inférence.")
    image = cv2.cvtColor(image,cv2.COLOR_BGR2RGB).astype(np.float32)/255.
    image = cv2.resize(image,(new_width,new_height),interpolation=cv2.INTER_CUBIC)
    image = (image-MEAN)/STD
    return np.ascontiguousarray(image.transpose(2,0,1)[None])


def reproject_depth(prediction, width, height):
    while prediction.ndim > 2 and prediction.shape[0] == 1:
        prediction = prediction[0]
    if prediction.ndim != 2 or not prediction.size:
        raise ValueError(f"Dimensions de sortie ONNX inattendues : {prediction.shape}")
    prediction = np.where(np.isfinite(prediction) & (prediction > 0),prediction,np.nan).astype(np.float32)
    result = cv2.resize(prediction,(width,height),interpolation=cv2.INTER_LINEAR)
    if not np.isfinite(result).any():
        raise ValueError("Le modèle n’a produit aucune profondeur exploitable.")
    return result


def load_model(path, threads):
    import onnxruntime as ort

    with path.open("rb") as file:
        if file_digest(file,"sha256").hexdigest() != MODEL_SHA256:
            raise ValueError("Les poids ne correspondent pas à l’export métrique attendu. Voir depth_poc/README.md.")
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.enable_cpu_mem_arena = False
    options.enable_mem_pattern = False
    session = ort.InferenceSession(str(path),sess_options=options,providers=["CPUExecutionProvider"])
    inputs,outputs = session.get_inputs(),session.get_outputs()
    if len(inputs) != 1 or len(outputs) != 1 or inputs[0].type != "tensor(float)":
        raise ValueError("Signature ONNX inattendue pour le modèle métrique.")
    return session


def estimate(image, session, size):
    start = perf_counter()
    tensor = preprocess(image,size)
    prepared = perf_counter()
    prediction, = session.run(None,{session.get_inputs()[0].name:tensor})
    inferred = perf_counter()
    depth = reproject_depth(prediction,image.shape[1],image.shape[0])
    timings = {"preprocess":prepared-start,"inference":inferred-prepared,"reproject":perf_counter()-inferred}
    return depth, list(tensor.shape[-2:][::-1]), timings
