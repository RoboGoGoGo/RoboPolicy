# RoboPolicy

**Train robot policies, test them on fresh starts and share a checkpoint
with the evidence behind it.** RoboPolicy supports imitation learning,
online reinforcement learning, model-based control and fine-tuning
vision-language-action models. Choose a training profile for the robot, observations and actions in your dataset.

[Training paths](#choose-a-training-path) · [Scene recordings](docs/robot-sensors.md) · [Native training](#start-with-native-training) · [Online learning](#learn-from-simulator-interaction) · [VLA adaptation](#adapt-a-vision-language-action-model) · [Evaluation](#evaluate-and-open-in-robogogogo)

## Learn from scene recordings

Start with the [sensor dataset adapter](docs/robot-sensors.md) to inspect
a recording from RoboScenario. Use **Dataset ZIP** for the source trials,
camera calibration and observations needed for replay. Choose the sensor
channels available to the policy, keep matched starts together and reserve
independent layouts for evaluation.

For an existing dataset with a `robopolicy-dataset-v1` index, use the
[GoalBC guide](docs/generated-experience.md). Check the action space and
sensor shapes before choosing a model.

## Check a policy update

Keep the parent checkpoint, training data revision and observation contract.
Run the parent and candidate with the same task, controller, reset seeds and
step limit. Record the starting state identity when available.

| Parent | Candidate | What to investigate |
| --- | --- | --- |
| Success | Failure | A lost capability, a changed start or an execution difference |
| Failure | Success | A recovered case to confirm on reserved starts |
| Failure | Failure | Common failure stage, such as approach, contact or release |
| Unknown | Any | Missing measurements or runtime errors before comparing scores |

Two policies can have identical overall success rates and fail on
different cases. Replay lost and recovered cases separately. Keep
earlier tasks in the evaluation to check retention.

One [generated PickCube experiment](docs/generated-experience.md) reduced
validation action error from about 0.321 to 0.024 MSE while scoring 0/2
fresh native successes. Offline prediction error and task completion
answer different questions. Generalization across bodies and automatic
self-improvement remain research goals.

## Choose a training path

| Path | Recipes and inputs | Evaluation and deployment |
|---|---|---|
| **Online TD-MPC2** | Native robosuite interaction, latent dynamics learning and model-predictive control; no demonstrations | Resumable model/replay/optimizer state, portable RoboGoGoGo planner and physical-condition evaluation; [guide](docs/physics-learning.md) |
| **Online SAC / HER** | Native robosuite and Gymnasium-Robotics interaction; no demonstrations | Resumable replay/optimizer state, independent native evaluation and portable RoboGoGoGo actors; [guide](docs/online-learning.md) |
| **robomimic** | BC, BC-RNN and IQL on native Lift demonstrations; robot and privileged object state | Native task rollouts; verified portable releases and RoboGoGoGo packages |
| **LeRobot** | ACT and Diffusion on native SO-100 RGB/state demonstrations | Native inference and held-out prediction objectives; simulator binding remains unpaired |
| **SmolVLA adaptation** | Pretrained adaptation on SO-100 or LIBERO RGB/state/task text | Native inference/offline validation; pinned public-checkpoint LIBERO simulation has its own [protocol](docs/libero.md) |
| **π0.5 LIBERO adaptation** | Pinned public multi-task weights, native RGB/state/task data; frozen VLM and trainable action expert | Portable native LIBERO binding and managed RoboGoGoGo GPU execution; [guide](docs/pi05-libero.md) |
| **Optional ColorReach** | Small GoalBC example with RGB, proprioception and two known instructions | Controlled reaching, process bridge and resume regression checks; [guide](docs/color-reach.md) |

VLA is one model family within this training base. BC, recurrent policies,
diffusion models and offline RL retain their native algorithms and data formats.
Online SAC/HER and TD-MPC2 support explicitly bound manipulation scenes; general cross-robot adaptation remains future work.
Run `robopolicy policies` for the recipe catalog and its declared support levels.
[Training-base guide](docs/training-base.md).

## Start with native training

The Panda Lift recipe learns a recurrent controller from public
robomimic demonstrations. Its inputs include privileged object state
and robot measurements. If you already cloned RoboPolicy, start with
the setup command in that checkout.

Use Python **3.12 or 3.13** for the native profiles. Install each framework in its
own environment. Commands below run from this checkout:

```sh
git clone https://github.com/RoboGoGoGo/RoboPolicy.git
cd RoboPolicy
make setup-robomimic PYTHON=python3.12 TORCH=cpu
.venv-robomimic/bin/robopolicy policies
```

For a compatible Linux NVIDIA GPU, use `TORCH=cu126` and select `--device cuda`
when training. Setup does not install system drivers. LeRobot and robomimic training work independently of the workbench. Online
learning uses RoboGoGoGo native adapters and can run without a browser.

Download the pinned public Lift demonstrations and check training execution:

```sh
.venv-robomimic/bin/robopolicy dataset download-file \
  --repo-id amandlek/robomimic --filename v1.5/lift/ph/low_dim_v15.hdf5 \
  --revision 74fa018461f479cd9fd15b924a16103012096203 \
  --output runs/lift-data --max-gb 1
.venv-robomimic/bin/robopolicy train --recipe bc-rnn-lift \
  --dataset runs/lift-data --output runs/lift-check \
  --steps 2 --batch-size 2 --seed 0 --device cpu
```

Two updates check execution, not task competence. The default BC-RNN recipe uses
30,000 updates. Follow the complete [Panda Lift reference](docs/reference-experiment.md)
for training, fresh evaluation, release preparation and direct RoboGoGoGo import.
Use fresh output directories; existing datasets and experiments are preserved.

For vision-based training, use `make setup-lerobot PYTHON=python3.12 TORCH=cpu`
and its `.venv-lerobot/bin/robopolicy` command with an ACT/Diffusion recipe.
[Public-data training](docs/public-data.md) and
[pretrained adaptation/reproduction](docs/public-reproduction.md) specify the data,
model assets, hardware and evidence limits. The separate [π0.5 profile](docs/pi05-libero.md) uses Torch 2.14.1 / CUDA 13.2.
Do not combine native profiles
in one environment.

## Learn from simulator interaction

Use this route when you can sample the environment directly and have a
native reward and success condition. SAC learns a policy from replayed
transitions. HER can relabel goals for compatible goal-conditioned
environments. TD-MPC2 learns latent dynamics and plans actions.

For the SAC profile, use Linux and Python 3.12. Run from the RoboPolicy
root with a matching RoboGoGoGo checkout alongside it. Supply the path
explicitly if your checkout has a different name.

```sh
make setup-online PYTHON=python3.12 SETUP_ARGS="--sim-source ../robogogogo"
.venv-online/bin/robopolicy online train --preset kinova-groceries \
  --steps 250000 --workers 4 --seed 0 --device cpu \
  --eval-seeds 200000 200001 200002 200003 200004 \
  --output runs/kinova-sac --dry-run
```

The dry run validates a request for a Kinova3 PickPlace task. Remove
`--dry-run` to start learning. After a completed run, resume in a fresh
directory or evaluate on new seeds. The CLI uses a total interaction
target, so the 500,000-step budget below includes the original steps.

```sh
.venv-online/bin/robopolicy online train --resume runs/kinova-sac \
  --steps 500000 --output runs/kinova-sac-resumed
.venv-online/bin/robopolicy online evaluate --artifact runs/kinova-sac-resumed \
  --seeds 300000 300001 300002 --output runs/kinova-sac-fresh
```

Inspect per-seed return, native success, episode length and initial
conditions. Physical observations may include privileged state. Record
that access when comparing against vision-only methods. See the
[SAC and HER](docs/online-learning.md) and [TD-MPC2](docs/physics-learning.md)
profiles for supported environments and training settings.

## Adapt a vision-language-action model

The π0.5 profile fine-tunes the action expert while freezing the
vision-language model. Use a separate Linux environment with a compatible
NVIDIA GPU. The recorded run used an RTX A6000 with 48 GB and CUDA 13.2.
These commands pin both the 40-task LIBERO dataset and the parent model.

```sh
make setup-pi05 PYTHON=python3.12 TORCH=cu132
.venv-pi05/bin/robopolicy dataset download --repo-id lerobot/libero \
  --revision a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4 \
  --output runs/datasets/libero --max-gb 3
.venv-pi05/bin/robopolicy model download --repo-id lerobot/pi05-libero \
  --revision 9ba5431256f4136a01c224ab0307b0d3035cc92c \
  --output runs/pretrained/pi05-libero --max-gb 12
.venv-pi05/bin/robopolicy model pi05-tokenizer --output runs/pretrained/pi05-tokenizer
.venv-pi05/bin/robopolicy train --recipe pi05-libero \
  --dataset runs/datasets/libero --pretrained runs/pretrained/pi05-libero \
  --model-assets runs/pretrained/pi05-tokenizer \
  --output runs/pi05-adaptation --steps 200 --batch-size 2 --seed 0 --device cuda
```

The [recorded qualification](docs/pi05-libero-validation.json) used 1,340
training and 353 held-out episodes. At 200 updates the sampled held-out
objective was approximately 0.0598. A fresh RoboGoGoGo runtime then
executed the prepared release with a 280-step limit.

| Native task | Seed | Result | Steps |
| --- | ---: | --- | ---: |
| LIBERO Spatial 0 | 0 | Success | 74 |
| LIBERO Spatial 1 | 0 | Success | 113 |

These are two integration checks from the model's existing task
distribution. To measure improvement, run the frozen parent on identical
starts, include more seeds and reserve unseen tasks. Check whether the
requested object changes when the instruction changes. The default
LIBERO scorer still tests the original benchmark goal.

The release binding expects two 256 × 256 cameras, Panda end-effector
state and seven native controls at 20 Hz. The [π0.5 guide](docs/pi05-libero.md)
covers the tokenizer, upstream weight terms and export procedure.

## One training entry point, explicit checks

`robopolicy train --recipe <name-or-json>` routes to the selected native backend.
`robopolicy upstream train` remains an alias. `--python /path/to/backend/python`
selects another installed backend environment.

- `--dry-run` verifies the recipe, source inventory, dataset identity and supplied
  initialization assets without creating a run directory. It does not test native
  imports, GPU availability or memory capacity.
- The worker checks its actual RoboPolicy code against the request and verifies
  the recipe, manifest and dataset files before training and before publishing
  the checkpoint metadata. Unlisted files cannot silently enter a dataset view;
  Hub cache files remain separate.
- Splits are by episode. LeRobot numeric normalization uses training episodes
  only. Native robomimic train/validation masks must be nonempty and disjoint.
- A successful process exit must also produce a completed result. Failures keep
  their logs and explicit run state; incomplete outputs are not advertised as
  completed training.

An explicit native recipe is required for this path. Omitting `--recipe` retains
the optional GoalBC example's defaults for compatibility.

## Training state, fine-tuning and inference releases

These artifacts serve different purposes:

| Artifact | What it preserves | Main files / location |
|---|---|---|
| **Verified dataset** | Native files, resolved source revision, license and hashes | `dataset-source.json` beside `data/`; suggested `runs/datasets/<name>/` |
| **Training run** | Recipe, verified inputs, actual worker/runtime provenance, split, configuration and logs | A fresh run directory with `request.json`, `split.json`, `upstream-config.json`, `run.json` and `train.log` |
| **Training checkpoint** | Framework-native state needed by that framework's resume route | Native checkpoint directory; GoalBC uses inventoried safetensors/JSON state |
| **Inference release** | Exact inference weights/processors, compatibility binding and checkpoint-bound evidence | `release.json`, `provenance.json`, `workbench.json`, `results/evaluation.json` |
| **Workbench package** | Verified portable composition for a supported robot/controller pairing | SDK package directory or ZIP installed through RoboGoGoGo **Packages** |

`--init-release` starts fine-tuning with verified parent weights and a **new
optimizer**. It does not resume training state. Native resume uses the upstream
trainer and its saved configuration. GoalBC's `--resume` restores verified model,
optimizer and sampling/RNG state under matching settings. Failed/interrupted
GoalBC runs retain their last complete checkpoint and can resume into a fresh run.
[Fine-tuning](docs/finetuning.md) · [ColorReach resume](docs/color-reach.md).

The [shared data standard](https://github.com/RoboGoGoGo/RoboGoGoGo/blob/main/docs/data-standard.md)
and [RoboPolicy formats/storage guide](docs/data-formats.md) define the boundaries.
The independent SDK supplies the same schemas and immutable identities to both
applications. Run `robopolicy formats` for its machine-readable catalog.

Datasets, weights, environments, caches and experiment logs remain local and stay
out of Git. Source, recipes, documentation and scoped validation records
are tracked. Nothing uploads automatically.

## Evaluate and open in RoboGoGoGo

For a completed Lift artifact:

```sh
.venv-robomimic/bin/robopolicy upstream evaluate \
  --artifact runs/lift-check --output runs/lift-check-evaluation \
  --seeds 200000 200002 --steps 73 --device cpu
```

A smoke-trained checkpoint may fail the task. Reports keep native successes,
failures, errors, unknown outcomes, requested seeds, actual steps and checkpoint
identity. Offline validation loss, simulation task success and language following
are separate evidence. Unknown outcomes remain unknown; the primary success rate
uses all requested trials and its confidence interval uses the same denominator.

Use `release prepare` to attach matching evidence to inference weights. With the
optional `packages` extra, `release package --archive --evaluation` creates a ZIP
that preserves the evaluated seeds and cap. Install it in RoboGoGoGo's
**Packages → Install → Open package workflow**. No simulator or GUI is needed to
export the package. [Publishing and package commands](docs/publishing.md).

Supported bindings preserve robot/controller, ordered observations/actions,
processors, cameras and timing. ACT/SO-100 and other unpaired releases remain
usable through native LeRobot tools until a simulator binding is verified.
[Context/adaptation scope](docs/context-adaptation.md).

### Export a verified Lift workflow

After a complete evaluation, attach its report to the matching checkpoint.
Choose a license you can grant for the weights. This example uses
`apache-2.0` and a local package ID. The SDK creates a portable ZIP of
the model and its workbench configuration.

```sh
.venv-robomimic/bin/robopolicy release prepare \
  --artifact runs/lift-check --evidence runs/lift-check-evaluation/evaluation.json \
  --model-id lift-check --version 0.1.0 --license apache-2.0 \
  --output runs/releases/lift-check/0.1.0
.venv-robomimic/bin/robopolicy release package \
  --release runs/releases/lift-check/0.1.0 \
  --id example/lift-check --evaluation --archive --output runs/lift-check.zip
```

Install the ZIP through RoboGoGoGo's **Packages** page. Open the
workflow and compare the recorded seeds, step cap and camera frames
with the original evaluation. The [integration record](docs/reference-experiment-validation.json)
for an existing trained Lift release reports 45 and 50 steps on two seeds.
The two-update setup check above uses different weights and may fail both.

### Troubleshooting

| Symptom | Check first |
| --- | --- |
| Recipe unavailable | Run `robopolicy policies` in the intended native environment and check the recipe name. |
| Dataset verification failed | Compare the resolved revision, manifest, split and file inventory before resuming. |
| A checkpoint fails to load | Match architecture, preprocessing, camera order, action convention and runtime versions. |
| A completed fit misses the goal | Replay the failed seed and compare the observation channels and applied actions with the teacher. |
| Evaluation evidence is rejected | Confirm the checkpoint digest, environment identity and completion status of all requested cases. |
| A release has no runnable simulator | Check the native binding. Unpaired releases can still support offline prediction. |

## Test an observation-only execution method

`robopolicy.execution` provides an episode-local `ChunkSession` around an
existing chunk predictor. It accepts time-aligned RGB, robot state and task
text through `ObservationWindow`. An optional ordered list of `Milestone`
detectors can change the instruction after enough consecutive evidence over
enough steps. With no milestones the same session is the frozen control.
A milestone can also select a specialized predictor that uses the same
observation and action contract. A milestone without one uses the base
predictor.

Keep the native simulator and scoring outside the session. Start fresh
detectors at reset, preserve the controller's native action semantics, and
log the effective instruction and any transitions. Use
`ObservationWindow.fingerprint()` to verify identical initial policy inputs
in a paired experiment. Matching inputs do not in themselves certify
identical hidden simulator state or policy improvement.

## Compact flow-policy research

`robopolicy.scratch_flow.ScratchFlow` is an independent action model. It
uses two observations from each of three RGB cameras, body-relative robot
state and task text. A shared visual trunk feeds an observation Transformer
and a separate flow-matching decoder for continuous actions and discrete
controller/gripper decisions. The ResNet-18 visual trunk can load explicit
ImageNet initialization without changing any action-model weights.

Ordered instruction tokens and a basic hashed-text control are supported.
A deterministic chunk-regression head provides a comparison that shares the
model shape. A denser wrist-camera grid can preserve finer visual features
without increasing the resolution of external-view tokens. The optional
contact head predicts a future gripper change and hand location, then feeds
that prediction to the action decoder. Its supervision can be derived directly
from demonstration actions and proprioception. These options are experimental.
Visual initialization is optional and the model does not import another robot
policy. Held-layout action error is useful for training diagnostics but does
not establish native task competence.

## Reproduce archived kitchen experiments

The `scripts/kitchen_*.py` experiments read original workbench episodes
and their frozen plans. Use a RoboGoGoGo checkout with the workbench and
SDK on the Python path. The scripts check the recorded body and camera
contract, episode hashes and held-out layouts locally. They do not require
a RoboScenario checkout. For current RoboScenario recordings, use the
[scene sensor guide](docs/robot-sensors.md).

## Quality and development

The [quality audit](docs/quality-audit.md) records fixes, native checks and
remaining limits. Older ML dependency pins have open advisory findings; native
runtime replacements still need independent qualification. Passing functional
checks does not clear every optional training environment for deployment.

```sh
make test
make lint
make build
.venv/bin/python scripts/check_release.py
```

Development commands use `.venv` and need its `dev` extra; a clean native profile
can use its own interpreter instead. Native mutation checks are opt-in:
`ROBOPOLICY_NATIVE_TRAINING=1 .venv/bin/python -m pytest -q tests/test_training_integrity.py -k native_training`.
These checks use copies of verified local Lift data, retain failed native weights
and leave the source dataset unchanged. All validation runs locally.

See [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) and
[Apache-2.0](LICENSE). External code, datasets and model weights retain their own
terms. Declare a weights license you can grant when preparing a release.
