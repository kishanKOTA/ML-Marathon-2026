"""Where each crop's box comes from: the GT box when the image has one, else a fallback.

Input:  a folder of images, their GT boxes (or None), and the config's [detect] table
Output: a list of detections per image, one per deer to classify:
            {'bbox': normalized [x, y, w, h], 'conf': float, 'source': 'gt' | 'megadetector' | 'full_frame',
             'no_detection': bool, 'detection_rank': int (0 = highest confidence in the image)}

Fallback for unseen images (no GT row):
    'megadetector': run MegaDetector, keep 'animal' boxes above md_threshold (one crop each); if none,
                    use the full frame with no_detection = True.
    'full_frame':   always the full frame (no detector needed).

Why MegaDetector runs in a subprocess: MDv5 weights are pickled YOLOv5 objects that import a top-level
`models` package (models.common, models.yolo). This repo's own `models/` folder shadows it, so the
detector can't be loaded from inside our code. The subprocess runs MegaDetector's batch CLI with its
working directory outside the repo, writes the standard MegaDetector batch JSON, and we read boxes back.

The CSV GT boxes are MDv5a output: on 20 test images MDv5a's top animal box matched the GT box with
IoU 1.00 and the same confidence, so MegaDetector at inference reproduces the training-time crops.
"""

import json  # MegaDetector batch output
import os  # environment for the subprocess
import subprocess  # run MegaDetector outside the repo's import path
import sys  # current interpreter, so the subprocess uses the same venv
import tempfile  # working directory outside the repo
import time  # detection time
from pathlib import Path  # image and output paths

from models.dual_resnet18.cropping import Box  # normalized box type

FULL_FRAME: Box = (0.0, 0.0, 1.0, 1.0)
MD_ANIMAL_CATEGORY = '1'


def run_megadetector(folder: Path, model_name: str, threshold: float, out_json: Path) -> float:
    """Run MegaDetector's batch CLI on every image in a folder (not recursive).

    Args:
        folder: Folder of images.
        model_name: e.g. 'MDV5A' (weights download on first use).
        threshold: Minimum confidence written to the JSON.
        out_json: Where to write the MegaDetector batch JSON.

    Returns:
        Wall-clock seconds spent in the subprocess (includes loading the detector).
    """
    out_json.parent.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if k != 'PYTHONPATH'}
    cmd = [
        sys.executable,
        '-m',
        'megadetector.detection.run_detector_batch',
        model_name,
        str(folder.resolve()),
        str(out_json.resolve()),
        '--threshold',
        str(threshold),
        '--quiet',
    ]
    start = time.perf_counter()
    subprocess.run(cmd, cwd=tempfile.gettempdir(), env=env, check=True)
    return time.perf_counter() - start


def load_md_detections(md_json: Path, threshold: float) -> dict[str, list[dict]]:
    """Read animal boxes above the threshold from a MegaDetector batch JSON.

    Args:
        md_json: Output of run_megadetector (or any MegaDetector batch JSON).
        threshold: Minimum detection confidence.

    Returns:
        Image filename -> detections (see module docstring), highest confidence first. Images
        MegaDetector failed on map to an empty list.
    """
    with open(md_json) as f:
        images = json.load(f)['images']
    out = {}
    for im in images:
        animals = [
            d for d in im.get('detections') or [] if d['category'] == MD_ANIMAL_CATEGORY and d['conf'] >= threshold
        ]
        animals.sort(key=lambda d: d['conf'], reverse=True)
        out[Path(im['file']).name] = [
            {'bbox': tuple(d['bbox']), 'conf': d['conf'], 'source': 'megadetector', 'no_detection': False}
            for d in animals
        ]
    return out


def resolve_boxes(gt_bbox: Box | None, md_dets: list[dict] | None) -> list[dict]:
    """Pick the boxes to classify for one image.

    Args:
        gt_bbox: The image's GT box, or None if it has no CSV row.
        md_dets: The image's MegaDetector detections, or None when the fallback is 'full_frame'.

    Returns:
        One or more detections (see module docstring).
    """
    if gt_bbox is not None:
        dets = [{'bbox': gt_bbox, 'conf': float('nan'), 'source': 'gt', 'no_detection': False}]
    elif md_dets:
        dets = md_dets
    else:
        dets = [{'bbox': FULL_FRAME, 'conf': float('nan'), 'source': 'full_frame', 'no_detection': True}]
    return [d | {'detection_rank': rank} for rank, d in enumerate(dets)]
