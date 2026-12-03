"""Monocular metric depth for cameras without a depth channel.

Any Hugging Face ``depth-estimation`` model that predicts metric depth works. The default is Depth
Anything V2 (metric, indoor).
"""

from __future__ import annotations

import logging
import threading

import numpy as np

log = logging.getLogger(__name__)


class MonocularDepth:
    def __init__(self, model_id: str, device: str):
        from transformers import pipeline

        self._pipe = pipeline("depth-estimation", model=model_id, device=device)
        self._lock = threading.Lock()
        log.info("Monocular depth model %s on %s", model_id, device)

    def estimate(self, image_bgr: np.ndarray) -> np.ndarray:
        """Metric depth (float32, metres) at the image resolution."""
        import cv2
        from PIL import Image

        with self._lock:
            out = self._pipe(Image.fromarray(np.ascontiguousarray(image_bgr[:, :, ::-1])))
        depth = np.asarray(out["predicted_depth"], dtype=np.float32).squeeze()
        h, w = image_bgr.shape[:2]
        if depth.shape != (h, w):
            depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_LINEAR)
        return depth
