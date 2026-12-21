"""Parse a single normalized visual grounding box, or abstain."""

import json
import re

import numpy as np


def decode_single_box(answer, frame_shape):
    """Accept one flat or singleton-wrapped box, never an ambiguous multi-box reply."""
    match = re.fullmatch(r"(?:```(?:json)?\s*)?(.*?)\s*(?:```)?", answer.strip(), re.DOTALL)
    try:
        box = np.asarray(json.loads(match[1]), dtype=np.float64)
    except (TypeError, ValueError, IndexError):
        return None
    if box.shape == (1, 4):
        box = box[0]
    if (box.shape != (4,) or not np.isfinite(box).all() or np.any(box < 0) or np.any(box > 1000)
            or np.any(box[2:] - box[:2] < 12)):
        return None
    h, w = frame_shape[:2]
    return (box * np.array([w, h, w, h]) / 1000).tolist()
