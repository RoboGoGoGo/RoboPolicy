# Learning from synchronized RoboScenario sensors

Use the Python dataset adapter with a RoboScenario sensors/2 capture.
Install RoboPolicy and RoboScenario with its assets extra in the same
Python 3.11 or 3.12 environment. For images use the asset-camera extra and
the graphics device and software that generated the recording. The initial
load replays physics, renders the selected sensors and verifies the manifest,
sensor arrays and evaluation labels. It requires the original raw trials and
any layout archive. Later reads check each observation against its verified
digest. PyTorch workers need only the observation files.

For a workspace trial, download **Dataset ZIP** and unpack it into a
fresh directory. If `root` is the unpacked directory, construct
`SensorRun(root / "source", root)`. The **VLA ZIP** contains action pairs
and omits the raw trials that this loader replays. The older GoalBC
[generated datasets](generated-experience.md) use a different index.

The following example uses the [instrumented lab recording](https://github.com/RoboGoGoGo/RoboScenario/blob/main/docs/robot-sensors.md#author-an-instrumented-room).
Run it from the directory containing `lab.zip` and `runs/`.
A single start is enough to check training mechanics. To measure transfer,
supply independent runs under validation and test in the same call.

```python
from pathlib import Path
from torch.utils.data import DataLoader
from robopolicy.sensor_data import SensorRun, sensor_splits

run = SensorRun(Path("runs/lab-raw"), Path("runs/lab-views"), Path("lab.zip"))
splits = sensor_splits(
    {"train": [run]},
    channels=["drive_rgb", "drive_depth_m", "imu_specific_force_m_s2",
              "imu_gyro_rad_s", "lidar_range_m"],
)
batch = next(iter(DataLoader(splits["train"], batch_size=4)))
```

Each row contains the instruction, selected observations, per-element
validity masks, action chunk and action_valid mask. RGB tensors are
channel-first float32 in [0, 1]. Other inputs retain physical units.
Invalid depth pixels and laser misses are zero with a false mask. Mask the
loss with `action_valid` so that short final intervals do not teach zeros.
The action target is the next frame's preceding controls in the same trial.
The last observation never predicts another attempt's first action.

Only successful trials enter imitation. Failed attempts remain in the
source for separate evaluation. Identity masks, ground truth poses,
outcomes and previous_action are excluded from inputs. A start group
covers the same placed geometry under different sensors, instructions or
controllers. The loader rejects overlap across the requested splits.
Use separate calls for incompatible joint orders, action types, rates or
image dimensions. Use `robot="lab_rover"` to select one design in mixed
captures. Keep the split assignments consistent across calls.

### Declare policy input sizes

For the [SCARA capture](https://github.com/RoboGoGoGo/RoboScenario/blob/main/docs/robot-sensors.md#policy-and-presentation-resolutions),
use the same lens file for capture and for the model input check.

```python
import json
from pathlib import Path
from robopolicy.sensor_data import SensorRun, sensor_splits

sizes = json.loads(Path("runs/lenses.json").read_text())
run = SensorRun(Path("runs/relay-source"), Path("runs/relay-training"))
data = sensor_splits(
    {"train": [run]},
    channels=["wrist_rgb", "wrist_depth_m", "room_rgb"],
    camera_sizes=sizes,
)
```

Sizes are width then height, per selected camera. The loader rejects mismatches
before training. Omit the mapping to infer the common shape from verified
observations. Demo RGB files are separate and never enter the dataset.
