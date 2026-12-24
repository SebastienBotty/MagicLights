"""Run, inspect and benchmark the standalone depth POC."""

import argparse
import json
import platform
from contextlib import closing
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from .acquisition import images
from .benchmark import compare_sizes, depth_difference, peak_rss_bytes
from .model import DEPTH_CONVENTION, MODEL_NAME, MODEL_SHA256, MODEL_URL, estimate, load_model
from .outputs import inspect_window, sample_depth, write_results


DEFAULT_MODEL = Path("depth-models/da2_metric_hypersim_vits.onnx")


def acquire_one(args):
    with closing(images(args)) as frames:
        return next(frames)


def run(args):
    start = perf_counter()
    if args.output.exists():
        raise ValueError(f"Dossier de sortie déjà présent : {args.output}")
    image = acquire_one(args)
    captured = perf_counter()
    session = load_model(args.model,args.threads)
    loaded = perf_counter()
    try:
        depth, input_size, timings = estimate(image,session,args.size)
    finally:
        del session
    prepared = perf_counter()
    visual = write_results(args.output,image,depth)
    saved = perf_counter()
    timings.update(acquire=captured-start,load=loaded-captured,save=saved-prepared,total=saved-start)
    source = ({"type":"image","file":args.image[0].name} if args.image else
              {"type":"picamera2","index":args.picamera2} if args.picamera2 is not None else
              {"type":"webcam","index":args.webcam})
    metadata = {"model":{"name":MODEL_NAME,"sha256":MODEL_SHA256,"source":MODEL_URL,
                         "size_bytes":args.model.stat().st_size},
                "depth":{**DEPTH_CONVENTION,"dtype":"float32","invalid":"NaN",**visual},
                "source":source,"original_size_wh":list(image.shape[1::-1]),"input_size_wh":input_size,
                "runtime":{"provider":"CPUExecutionProvider","onnxruntime":version("onnxruntime"),
                           "threads":args.threads,"system":platform.system(),"machine":platform.machine(),
                           "python":platform.python_version()},
                "timings_s":timings,"peak_rss_bytes":peak_rss_bytes()}
    (args.output/"metadata.json").write_text(json.dumps(metadata,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return metadata


def stability(args):
    session = None
    comparisons = []
    with closing(images(args,args.count)) as frames:
        for index,image in enumerate(frames):
            if session is None:
                session = load_model(args.model,args.threads)
            depth,input_size,timings = estimate(image,session,args.size)
            if index == 0:
                reference = depth
                reference_image = image.copy()
                reference_size = input_size
            else:
                comparisons.append({"capture":index+1,"inference_s":timings["inference"],
                                    "identical_image":bool(np.array_equal(reference_image,image)),
                                    **depth_difference(reference,depth)})
    del session
    return {"depth":DEPTH_CONVENTION,"reference_capture":1,"input_size_wh":reference_size,
            "comparisons":comparisons}


def inspect(args):
    metadata = json.loads((args.directory/"metadata.json").read_text(encoding="utf-8"))
    if any(metadata.get("depth",{}).get(key) != DEPTH_CONVENTION[key] for key in ("kind","geometry","unit")):
        raise ValueError("La carte ne contient pas une profondeur axiale métrique reconnue.")
    depth = np.load(args.directory/"depth.npy",allow_pickle=False,mmap_mode="r")
    if args.pixel is not None:
        return sample_depth(depth,*args.pixel,args.radius)
    inspect_window(args.directory,depth,args.radius,metadata["depth"].get("visualization_percentiles_m"))
    return None


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command",required=True)
    for name in ("run","benchmark","stability"):
        command = commands.add_parser(name)
        source = command.add_mutually_exclusive_group(required=True)
        source.add_argument("--image",type=Path,action="append",help="Repeat for stability on existing captures.")
        source.add_argument("--webcam",type=int,metavar="INDEX")
        source.add_argument("--picamera2",type=int,nargs="?",const=0,metavar="INDEX")
        command.add_argument("--width",type=int,choices=(640,1280,1920),default=640,help="Capture width.")
        command.add_argument("--model",type=Path,default=DEFAULT_MODEL)
        command.add_argument("--threads",type=int,default=2)
        if name == "benchmark":
            command.add_argument("--sizes",type=int,nargs="+",default=[196,252,350],help="Longest input edges in pixels.")
        else:
            command.add_argument("--size",type=int,default=252,help="Longest input edge, a multiple of 14.")
        if name == "run":
            command.add_argument("--output",type=Path,required=True,help="New artifact directory.")
        elif name == "stability":
            command.add_argument("--count",type=int,default=3,help="Number of frames for a camera source.")
    inspection = commands.add_parser("inspect")
    inspection.add_argument("directory",type=Path)
    inspection.add_argument("--pixel",nargs=2,type=int,metavar=("X","Y"),help="Omit to open the desktop window.")
    inspection.add_argument("--radius",type=int,default=2)
    return cli


def main():
    cli = parser()
    args = cli.parse_args()
    if args.command == "inspect":
        if args.radius < 0:
            cli.error("--radius must be non-negative")
    else:
        sizes = args.sizes if args.command == "benchmark" else [args.size]
        if args.threads < 1 or any(size < 56 or size % 14 for size in sizes):
            cli.error("--threads must be positive and inference sizes must be multiples of 14, >=56")
        if args.command == "stability":
            if (len(args.image) if args.image else args.count) < 2:
                cli.error("stability requires at least two captures")
        elif args.image and len(args.image) != 1:
            cli.error("one --image is supported for run and benchmark")
    try:
        if args.command == "benchmark":
            result = compare_sizes(acquire_one(args),args.model,sizes,args.threads)
        elif args.command == "run":
            result = run(args)
        elif args.command == "stability":
            result = stability(args)
        else:
            result = inspect(args)
    except (OSError,ValueError,RuntimeError,ImportError,cv2.error) as error:
        cli.exit(1,f"{error}\n")
    if result is not None:
        print(json.dumps(result,indent=2,allow_nan=False))


if __name__ == "__main__":
    main()
