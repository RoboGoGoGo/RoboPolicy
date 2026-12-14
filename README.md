# RoboPolicy

**Train and adapt robot policies, then release exact checkpoints with data lineage
and measured evidence.** RoboPolicy owns learning, dataset provenance, training
state and inference releases. [RoboGoGoGo](https://github.com/RoboGoGoGo/RoboGoGoGo)
owns environment execution, recordings and fresh simulation evaluations.

RoboPolicy is the model and learning layer behind robot applications. Its scope
covers ML/AI methods for perception, prediction, planning and control, including
supervised learning, imitation, reinforcement learning, world models and
vision-language-action models. Choose and qualify the method for the application;
the supported training/execution paths below record the current implemented scope.

The research mission is robot RSI and general intelligence across tasks,
environments and robot bodies. Native training, retained experience and independent
evaluation provide the current foundation. Generalization and learned improvement
procedures remain research objectives.

## First complete path: a car approaches an object

Users open RoboGoGoGo's toy application, enter an instruction and watch the car
move in simulation using a qualified starter policy. Training is available in
the advanced controls for developing a replacement. Choose the stopping distance
and start training there.
RoboPolicy learns from simulated interaction using camera-derived target
bearing and distance. Test the saved policy on a fresh start in RoboGoGoGo,
then export the same actor for a calibrated physical-car interface. The initial
simulation uses planar kinematics; physical operation is not yet verified.

With matching checkouts and the car learning runtime:

```sh
python -m robopolicy.car train --output runs/car-first --steps 6000
```

This preserves baseline/final evaluations, replay and optimizer checkpoints,
and exports `car-policy.json` after checking NumPy inference against the learner.
It uses the existing SAC backend. More training can regress; inspect outcomes
and keep earlier checkpoints.
[Complete workflow](https://github.com/RoboGoGoGo/RoboGoGoGo/blob/main/docs/car-approach.md).

## Check a policy update

Keep the parent checkpoint, training data revision and observation contract.
Run the parent and candidate with the same task, controller, reset seeds and
step limit. Inspect newly failed trials, successful recoveries and missing
outcomes separately. Evaluate the chosen version on reserved seeds and an
earlier task to check retention. See [evaluation and export](#evaluate-and-open-in-robogogogo).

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

For dataset-free interaction learning, use **RoboGoGoGo → Train**,
or `make setup-online` and `robopolicy online train`. [Online learning](docs/online-learning.md).

## Start with native training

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

Generated native RoboScenario data now has a shared SDK contract, complete local
inspection, a generic GoalBC baseline recipe, native held-out evaluation and
RoboGoGoGo workflow export. See [generated experience](docs/generated-experience.md)
for the full path and its limits, including the initial unsuccessful learned
PickCube pilot.
