"""Optional native loops for marker components and grid-period hypotheses."""

import ctypes
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading

import cv2
import numpy as np


_library = None
_library_dir = None
_load_attempted = False
_load_lock = threading.Lock()
_p8 = ctypes.POINTER(ctypes.c_uint8)
_p16 = ctypes.POINTER(ctypes.c_uint16)
_p32 = ctypes.POINTER(ctypes.c_int32)
_p64 = ctypes.POINTER(ctypes.c_int64)
_pdouble = ctypes.POINTER(ctypes.c_double)


def _load_library():
    global _library, _library_dir, _load_attempted
    with _load_lock:
        if _load_attempted:
            return _library
        _load_attempted = True
        compiler = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
        source = Path(__file__).with_suffix(".c")
        if os.name != "posix" or compiler is None or not source.is_file():
            return None
        try:
            directory = tempfile.TemporaryDirectory(prefix="recon-marker-")
        except OSError:
            return None
        output = Path(directory.name) / "marker_native.so"
        shared_flag = "-dynamiclib" if sys.platform == "darwin" else "-shared"
        command = [compiler, "-O3", "-std=c99", "-fPIC", "-ffp-contract=off",
                   shared_flag, str(source), "-o", str(output), "-lm"]
        try:
            subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            library = ctypes.CDLL(str(output))
        except (OSError, subprocess.SubprocessError):
            directory.cleanup()
            return None
        for name, label_pointer in (("component_stats", _p32), ("component_stats16", _p16)):
            function = getattr(library, name)
            function.argtypes = [label_pointer, ctypes.c_int, _p32, _p8, ctypes.c_int,
                                 ctypes.c_int, ctypes.c_int, _p64, ctypes.c_int,
                                 _p64, _p64, _p8, _p64, _p64]
            function.restype = None
        library.cluster_offsets.argtypes = [_pdouble, ctypes.c_size_t, ctypes.c_double,
                                             _pdouble, _p64]
        library.cluster_offsets.restype = ctypes.c_size_t
        _library_dir, _library = directory, library
        return _library


def component_stats(labels, stats, contrast, roi_x, roi_y, candidates):
    """Return per-label masks, image coordinates and integer contrast sums."""
    if contrast.dtype != np.uint8 or labels.dtype not in (np.uint16, np.int32):
        return None
    library = _load_library()
    if library is None:
        return None
    contrast = np.ascontiguousarray(contrast)
    candidates = np.ascontiguousarray(candidates, dtype=np.int64)
    selected = stats[candidates]
    rect_areas = selected[:, cv2.CC_STAT_WIDTH] * selected[:, cv2.CC_STAT_HEIGHT]
    areas = selected[:, cv2.CC_STAT_AREA]
    mask_offsets = np.cumsum(rect_areas, dtype=np.int64) - rect_areas
    point_offsets = np.cumsum(areas, dtype=np.int64) - areas
    masks = np.empty(int(rect_areas.sum()), dtype=np.uint8)
    points = np.empty((int(areas.sum()), 2), dtype=np.int64)
    sums = np.empty((len(candidates), 4), dtype=np.int64)
    function, label_pointer = ((library.component_stats16, _p16)
                               if labels.dtype == np.uint16
                               else (library.component_stats, _p32))
    function(labels.ctypes.data_as(label_pointer), labels.shape[1], stats.ctypes.data_as(_p32),
             contrast.ctypes.data_as(_p8), contrast.shape[1], roi_x, roi_y,
             candidates.ctypes.data_as(_p64), len(candidates), mask_offsets.ctypes.data_as(_p64),
             point_offsets.ctypes.data_as(_p64), masks.ctypes.data_as(_p8),
             points.ctypes.data_as(_p64), sums.ctypes.data_as(_p64))
    return masks, points, sums, mask_offsets, point_offsets


def cluster_offsets(offsets, threshold):
    """Return clusters in input order, or None when native code is unavailable."""
    if offsets.dtype != np.float64:
        return None
    library = _load_library()
    if library is None:
        return None
    offsets = np.ascontiguousarray(offsets)
    centers = np.empty_like(offsets)
    counts = np.zeros(len(offsets), dtype=np.int64)
    count = library.cluster_offsets(offsets.ctypes.data_as(_pdouble), len(offsets), threshold,
                                    centers.ctypes.data_as(_pdouble), counts.ctypes.data_as(_p64))
    return [centers[i].copy() for i in range(count) if counts[i] >= 3]
