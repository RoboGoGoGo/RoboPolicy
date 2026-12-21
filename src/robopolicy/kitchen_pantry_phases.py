"""Map verified package-teacher stages to shared physical manipulation phases."""

import numpy as np

PHASES = ("acquire", "grasp", "lift", "carry", "preplace", "support", "release")
_IDS = {
    "prepare":0,"approach":0,"grasp-height":0,"approach-base":0,"source-withdraw":0,"source-traverse":0,
    "source-stance":0,"raise-before-source-stance":0,"grasp":1,"lift":2,"carry-withdraw":3,
    "bring-to-station":3,"face-target":3,"above-target":4,"above-package-target":4,"set-down":5,
    "load-target-worktop":5,"release":6,"retreat":6,
}


def aligned_pantry_phases(segments, steps):
    """Exclusive indices describe the controller phase of each recorded action."""
    labels = np.empty(steps,dtype=np.int64)
    cursor = 0
    for segment in segments:
        label,first,stop = (segment[k] for k in ("stage","first_action","stop_action"))
        if label not in _IDS or not cursor==first<stop<=steps:
            raise ValueError("An accepted pantry episode needs a complete, known action-phase timeline")
        labels[first:stop] = _IDS[label]
        cursor = stop
    if not steps or cursor!=steps:
        raise ValueError("The pantry timeline must cover all archived actions")
    return labels
