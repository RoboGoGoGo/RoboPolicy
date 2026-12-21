# Train GoalBC on an existing native dataset

Use this workflow for an unpacked `robopolicy-dataset-v1` dataset with
a `dataset.json` index and native episode archives. The
[archived RoboScenario workbench](https://github.com/RoboGoGoGo/RoboScenario/tree/1df2c4c9cc49bb542f69e0b0442953cc75b3a0e3)
produced this format. For current scene recordings, download **Dataset ZIP**
and use the [sensor dataset adapter](robot-sensors.md). A **VLA ZIP** contains
observation and action pairs without a GoalBC index.

Component-generated datasets retain a portable resolution lock in their source
provenance: exact task/program, robot, environment, sensor rig, assets and provider
source identities. RoboPolicy checks the source-file hash and lock integrity when
loading the dataset. Data inspection and training do not import the original
authoring provider; native evaluation still needs its environment plugin.

## Inspect, train, evaluate, execute

From the RoboPolicy checkout, install the simulation extra for native dataset
inspection and the original MuJoCo reference environment. For ManiSkill task
evaluation use the `[maniskill]` extra instead. This is an explicitly qualified
ManiSkill 3.0.1/Torch 2.7.1 execution profile, separate from the latest model-family
runtimes. Workcell tasks additionally require the environment plugin from the original archived checkout.

```sh
python -m pip install -e '.[maniskill]'
python -m robopolicy dataset inspect-local /path/to/generated/data
python -m robopolicy train --recipe goalbc-native \
  --dataset /path/to/generated/data --output runs/native-baseline \
  --steps 300 --batch-size 32 --checkpoint-every 150 --device cpu
python -m robopolicy evaluate-native \
  --checkpoint runs/native-baseline/checkpoints/step-0000300 \
  --dataset /path/to/generated/data --output runs/native-evaluation \
  --layouts 3 --seed-start 200000 --max-steps 400
python -m robopolicy export-workflow \
  --checkpoint runs/native-baseline/checkpoints/step-0000300 \
  --dataset /path/to/generated/data --output runs/native-workflow.json
```

The commands are a small pipeline example, not a recommended learning budget.
Open the exported workflow JSON in RoboGoGoGo's Workbench to run the exact
checkpoint through the existing isolated model-process interface. The generated
workflow preserves the native task, robot, controller, all declared cameras and
the model environment's Python executable. It does not silently substitute the
original planar reaching environment. Keep the checkpoint at its bound path and
use an installed RoboPolicy environment for serving.

An archived GoalBC dataset ZIP can also be imported through RoboGoGoGo's
**Datasets → Import generated experience** page. The owned import directory and
baseline command are displayed there. The ZIP contains the existing index and
episode archives, rather than a new training data format.

## Contracts and failure evidence

`dataset inspect-local` checks every indexed archive, including failed teacher
attempts: SHA-256, recorded steps, actual success, seed, instruction and native
observation/action contract. Train/validation layout seeds must be disjoint.
Training additionally checks the small GoalBC model's supported dimensions,
selected RGB resolution, bounded instruction vocabulary and successful data in
each split. Failed attempts stay in the source dataset; the baseline's supervised
frame loader uses successful episodes. Full datasets currently load into memory;
use the established framework-native training recipes for larger native corpora.

The exact manifest and contract must match the checkpoint at evaluation/export.
Fresh evaluation seeds cannot overlap either training or validation unless
`--allow-seen-seeds` is explicit. Multi-instruction datasets require an explicit
`--instruction`; the original paired ColorReach evaluator remains available with
its fixed/swapped controls. The generic evaluator is not a replacement for those
language controls, a held-out task study or a sim-to-real experiment.

Evaluation writes native episode ZIPs, `summary.json`, `evaluation.json` and an
offline `report.html`. Model/data/contract identities, evaluation code, seeds,
step caps, rewards, actual native outcomes and errors remain recorded. Inference
errors retain partial recordings and later trials continue. Interruptions and
artifact/cleanup failures do not become successful evidence. Output directories
and exported workflow files are immutable.

GoalBC is a small RGB/state behavior-cloning reference with a closed instruction
set. Its input privilege label follows recorded state metadata, with unknown
scope retained as unknown. The learner does not receive extra simulator info.
It is not a foundation VLA or an embodiment-independent policy.

## Initial qualification and learning limit

The new ManiSkill teachers produced 9/9 successes across pick, stack and push
(train seeds 0/1; validation 100000). A PickCube baseline trained on only two
successful training demonstrations for 300 CPU steps reduced validation action
MSE from about 0.321 to 0.024, but achieved **0/2 fresh native successes** at
200000/200001 within 200 steps. The same exported checkpoint ran through
RoboGoGoGo's model-process boundary on seed 200002 without runtime errors and
also failed the task. Neither teacher success nor lower MSE establishes learned
competence. Data coverage, training budget and model/recipe selection remain open.

### Composed task instructions

The archived task composer exported ordered reach/pick/place/push instructions
through the same native dataset format. New GoalBC processors choose a token
budget large enough for the dataset's full training instructions (at least 16);
existing saved processors retain their explicit limits and still reject longer
inputs. This avoids truncating a multi-step task while preserving checkpoint
compatibility. GoalBC remains a small closed-set baseline with mean-pooled text;
loading a longer instruction does not establish sequence understanding or memory.
