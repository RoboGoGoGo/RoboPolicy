# Train and evaluate a Panda transfer policy

The `robopolicy panda` command collects RoboPhysics trajectories through
RoboScenario, verifies them by replay, trains a policy and executes fresh
paired evaluations. It requires the Panda extra from
[RoboScenario](https://github.com/RoboGoGoGo/RoboScenario) and a working
headless EGL display for camera rendering. Use Python 3.12.

```sh
MUJOCO_GL=egl python -m robopolicy panda run runs/transfer --seed 42 --train-layouts 8 --test-layouts 3
```

Run again with identical options and `--resume` to recover an interruption.
Completed datasets and checkpoints are verified before reuse. Evaluation
writes to a new directory on each run. A new seed requires a new directory.

## What gets trained

The task has three supported instructions. Place the package on the blue
target, place it on the orange target, or keep still. The collector runs
a separate weak-grip control for every layout. Only successful non-control
training episodes enter the fit. The policy file records their IDs, the
manifest digest and model parameters.

For placement, the policy locates the package and requested marker by
color in the initial RGB frame. Multi-output ridge regression fits their
image coordinates to the recorded Cartesian setpoints and finger efforts.
The keep-still command uses its own learned mean. The arm controller tracks
each predicted sequence with joint feedback. The visual policy sees only
the initial frame and the exact instruction. Fixed colors and camera pose
are assumptions. There is no replanning after a slip or capability for
arbitrary language. The comparison policy uses a per-instruction mean
sequence and ignores the image.

## Choosing an object and a destination

```sh
MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 python -m robopolicy panda run runs/choice --two-packages --train-layouts 8 --test-layouts 4 --seed 42 --replay-workers 4
```

This mode fits a shared model for the four red/green package and
blue/orange target combinations. For example, the exact instruction
`Place the green package on the orange target.` selects the green
and orange pixel regions. A missing region raises an error. The fifth
instruction is `Keep still.` The camera view is shared across instructions
for each layout. Use multiples of four layouts per split to balance both
side swaps. The model never receives a body index, mass or simulator pose.

The verdict also checks unintended motion, rotation and contact throughout
the trial. The review plots grip and lift for the requested package and
reports peak unintended motion. The weak control uses red on blue.
Use `--workers 4` on `run` or `evaluate` to run independent simulations
with one EGL renderer per worker. The default is one process. Reduce the
count if GPU memory is limited. `--replay-workers` controls the separate
CPU verification stage. All comparisons use the initial-state hash from
the audited collection and preserve the trial schedule in the report.

Add `--compliant-pads` to `run` to collect with compliant finger contacts.
The per-point spring and damper are 40,000 N/m and 20 N s/m. Evaluation
and replay use the parameters saved by RoboScenario. The option must be
the same when resuming. A change of contact model needs a fresh collection
and a new checkpoint. Rigid pads remain the default.

## Artifacts and independent commands

* `episodes/manifest.json` records splits, initial state hashes, outcomes
  and failures. Each NPZ has RGB, observations, actions and applied efforts.
* `policy.json` is a portable NumPy checkpoint. Instantiate
  `robopolicy.panda_transfer.Policy(path)` and call
  `predict(rgb_uint8, instruction)` for a sequence of XYZ setpoints in
  metres and signed closing forces in newtons.
* Open `evaluation/review.html` locally to play matched recordings side by
  side. Switch layouts and goals, scrub synchronized frames or compare
  the RGB policy against the teacher or the weak-grip control. The page
  contains the recorded images and measurements and needs no server.
* `evaluation/report.json` records per-trial results. Each evaluated
  trajectory has its own NPZ. The simulator measures lift, support, release
  and final placement without reading the intended action sequence.
* `summary.json` records counts and the checkpoint digest. Completion
  means the run finished. Inspect the success counts separately.

```sh
python -m robopolicy panda train runs/transfer/episodes runs/another-policy.json
MUJOCO_GL=egl python -m robopolicy panda evaluate runs/transfer/episodes runs/another-policy.json runs/comparison
python -m robopolicy panda review runs/transfer/episodes runs/comparison runs/review.html
```

Use different physical layouts for evaluation. Training on this dataset
does not establish LIBERO task performance or physical robot transfer.
