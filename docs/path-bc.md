# Reproduce a policy on archived Panda paths

Use this CPU baseline to check whether a camera and instruction carry
enough information to plan a transfer or a drawer push. It predicts one
open-loop sequence from the first RGB observation, the requested words
and the initial tool position. It has no visual feedback after movement
starts. It supports the instruction patterns present in the training set.

## Use an existing recording

The current RoboScenario scene format is described in
[Robot sensors](robot-sensors.md). This baseline reads an older path
format. Its reader and simulator are pinned together so replay uses
the same observation and scoring rules as the original experiment.

Start in RoboPolicy with a sibling RoboScenario checkout,
Python 3.12 and Git. The RoboScenario checkout needs the commit below in
its local history. The archive contains Python source under a separate
`roboscenario_legacy` package. It leaves the current `roboscenario` import
and working tree unchanged. Only this baseline needs the archive.

```sh
python -m pip install ".[panda]"
archive_dir=$(mktemp -d)
revision=319bbc30ab2cda8ccfc8595244180924720657c9
git -C ../roboscenario archive --format=zip --prefix=roboscenario_legacy/ \
  --add-file=LICENSE --add-file=NOTICE "$revision:src/roboscenario" '*.py' \
  > "$archive_dir/paths.zip"
export PYTHONPATH="$archive_dir/paths.zip:$PWD/src"
export OPENBLAS_NUM_THREADS=1
data=/path/to/archived/recording
model=runs/models/path-study.json
run=runs/workspace/policies/path-study
python -m robopolicy.path_bc fit "$model" "$data" --views front wrist
python -m robopolicy.path_bc evaluate "$model" "$data" "$run" --workers 2
python -m robopolicy.path_bc verify "$model" "$data" "$run" --workers 2
```

Choose fresh names for checkpoints and runs. Fit another
checkpoint with `--views front`, `--views wrist` or `--blind` to compare
camera choices on identical starts. The blind policy sees the instruction
and initial tool position. Use multiple dataset directories after the
checkpoint to fit on compatible tasks. For mugs and drawers, evaluation
and verification need `--asset` with the original mug directory or cabinet
XML. Earlier two-directory VLA exports also need `--source` pointing to
the original RoboScenario collection.

## What is learned

The archived `TrainingSet` restricts the fit to successful, eligible
commands. The checkpoint includes the source manifest hashes, the exact
training membership and the selected cameras. Predictions use no task ID,
instance labels, depth, object poses, path seeds or outcome information.

The target is a 92-step sequence of XYZ offsets from the initial tool
and signed closing forces. Other durations are sampled at 92 evenly spaced
phases. This changes their timing. Repeated plans for identical inputs
are averaged. Their mean can describe an unsafe or unsuccessful route
when demonstrations take different paths around an obstacle.

For each instruction, the model fits a ridge regression from spatial
moments of quantized RGB or chromaticity bins to the whole sequence.
Training-only leave-one-out residuals select the binning, feature set
and regularization. A constant prediction handles identical targets and
instructions with fewer than three distinct inputs. For a new word
combination, the model solves for a linear combination of trained
instructions using the word at each position. Unsupported requests
raise an error. This limited compositional assumption works only when
changes of words have approximately additive effects on the motion.

## Evaluate on physical outcomes

Each held-out layout and command runs once for 92 control intervals.
The archived simulator records success, physical failure and execution errors.
Compare ordinary movements, reserved combinations and hold requests
separately. Verification loads the same checkpoint, predicts again and
checks every recorded control, state, sensor channel and score. Use
`--split development` on `evaluate` while choosing a method. Reserve
the test layouts for the final comparison. These checks cover the
simulated Panda and its camera configuration only.
