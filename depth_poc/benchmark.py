"""Process-level memory measurements and comparisons on a fixed scene."""

import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from .outputs import write_image


def peak_rss_bytes():
    if sys.platform == "win32":
        import ctypes as c
        from ctypes.wintypes import DWORD, HANDLE, BOOL

        class Counters(c.Structure):
            _fields_ = [("cb",DWORD),("faults",DWORD),("peak",c.c_size_t),("other",c.c_size_t*7)]

        current = c.WinDLL("kernel32").GetCurrentProcess
        current.restype = HANDLE
        get_info = c.WinDLL("psapi",use_last_error=True).GetProcessMemoryInfo
        get_info.argtypes = [HANDLE,c.POINTER(Counters),DWORD]
        get_info.restype = BOOL
        counters = Counters()
        counters.cb = c.sizeof(counters)
        if not get_info(current(),c.byref(counters),counters.cb):
            raise c.WinError(c.get_last_error())
        return int(counters.peak)

    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak if sys.platform == "darwin" else peak*1024)


def compare_sizes(image, model, sizes, threads):
    results = []
    with TemporaryDirectory(prefix="light-points-bench-") as temp:
        root = Path(temp)
        image_path = root/"input.png"
        write_image(image_path,image)
        for index,size in enumerate(sizes):
            directory = root/f"{index}-{size}"
            command = [sys.executable,"-m","depth_poc","run","--image",str(image_path),"--output",str(directory),
                       "--model",str(model),"--size",str(size),"--threads",str(threads)]
            start = perf_counter()
            done = subprocess.run(command,capture_output=True,text=True)
            wall_time = perf_counter()-start
            if done.returncode:
                raise RuntimeError(f"Benchmark {size} px : {done.stderr.strip()} (code {done.returncode})")
            metadata = json.loads((directory/"metadata.json").read_text(encoding="utf-8"))
            metadata["timings_s"]["process_wall"] = wall_time
            results.append(metadata)
    return results


def depth_difference(reference, current):
    if reference.shape != current.shape:
        raise ValueError("La stabilité exige des captures de la même résolution.")
    valid = np.isfinite(reference) & np.isfinite(current) & (reference > 0) & (current > 0)
    diff = np.abs(reference[valid]-current[valid])
    return {"overlap_fraction":float(valid.mean()),
            "median_abs_difference_m":float(np.median(diff)) if diff.size else None,
            "p95_abs_difference_m":float(np.percentile(diff,95)) if diff.size else None}
