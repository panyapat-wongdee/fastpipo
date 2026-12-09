"""Model and image loading shared by the end-to-end benchmarks."""

from __future__ import annotations

import numpy as np


def load_model(model_path, device="cuda:0", conf=0.1, image_size=None):
    """SAHI Ultralytics model, as step 0 builds it."""
    from sahi import AutoDetectionModel

    return AutoDetectionModel.from_pretrained(
        model_type="ultralytics",
        model_path=str(model_path),
        confidence_threshold=conf,
        device=device,
        image_size=image_size,
    )


def load_image(path):
    """Decode once to an RGB uint8 ndarray, as step 0 does."""
    from PIL import Image

    return np.asarray(Image.open(path).convert("RGB"))


# ------------------------------------------------------------------ equivalence with SAHI
