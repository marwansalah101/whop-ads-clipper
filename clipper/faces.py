"""Optional face centre for reaction zooms (OpenCV YuNet).

OpenCV 5 no longer bundles Haar cascades; ``cv2.FaceDetectorYN`` needs the small YuNet ONNX model
(install.sh downloads it to data/models/).  Without it, or without a face, callers fall back to
the frame centre.  Runs on a single frame, inside the caller's heavy-job lock.
"""
from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from typing import Optional

from . import media

log = logging.getLogger(__name__)

MODEL_NAME = "face_detection_yunet_2023mar.onnx"


def model_path(data_dir: Path, explicit: Optional[str] = None) -> Optional[Path]:
    for p in ([Path(explicit)] if explicit else []) + [Path(data_dir) / "models" / MODEL_NAME]:
        if p.is_file() and p.stat().st_size > 10_000:  # not a Git LFS pointer file
            return p
    return None


def face_center(media_path: str, t: float, model: Optional[Path]) -> Optional[tuple[float, float]]:
    """(cx, cy) as fractions of the frame for the largest face at time ``t``, else None."""
    if model is None:
        return None
    try:
        import cv2
    except ImportError:
        return None
    if not hasattr(cv2, "FaceDetectorYN"):
        return None
    with tempfile.TemporaryDirectory() as td:
        frame = Path(td) / "f.jpg"
        try:
            media.run([media.FFMPEG, "-nostdin", "-loglevel", "error", "-y", "-ss", f"{max(0.0, t):.3f}", "-i", media_path,
                       "-frames:v", "1", "-vf", "scale=640:-2", str(frame)], timeout=60)
        except media.MediaError as e:
            log.debug("face frame extract failed: %s", e)
            return None
        img = cv2.imread(str(frame))
    if img is None:
        return None
    h, w = img.shape[:2]
    try:
        det = cv2.FaceDetectorYN.create(str(model), "", (w, h), 0.7, 0.3, 50)
        _, faces = det.detect(img)
    except cv2.error as e:
        log.debug("face detection failed: %s", e)
        return None
    if faces is None or len(faces) == 0:
        return None
    x, y, fw, fh = max(faces, key=lambda f: f[2] * f[3])[:4]
    return float((x + fw / 2) / w), float((y + fh / 2) / h)
