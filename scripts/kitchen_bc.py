"""Train and serve a small observation-only kitchen action-chunk baseline."""

import argparse
import base64
import inspect
import io
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from robogogogo.workbench.contracts import EnvironmentSpec
from robogogogo.workbench.episodes import Episode
from robogogogo.workbench.lerobot_export import dataset_contract
from safetensors.torch import load_file, save_file
from torch import nn

from robopolicy.artifacts import sha256, write_json
from robopolicy.kitchen_attention import AttentiveKitchenBC
from robopolicy.kitchen_curriculum import mug_acquisition_mask
from robopolicy.kitchen_pantry_phases import PHASES, aligned_pantry_phases
from robopolicy.kitchen_views import remove_random_views, same_camera_subset
from robopolicy.proprio_history import PROPRIO_LAGS, ProprioHistory, trajectory_features

CAM_CHUNK = 8


def objective(text):
    text = text.lower()
    if "microwave" in text and ("on" in text.split() or "start" in text.split()):
        return 0
    if "close" in text and "drawer" in text:
        return 1 if "left" in text else 2 if "right" in text else 3
    if "move" in text and "mug" in text and "prep station" in text:
        return 4
    if text.startswith("move the ") and text.endswith(" onto the prep station.") and (
        "can" in text.split() or "carton" in text.split()
    ):
        return 5
    raise ValueError(f"The bounded kitchen baseline has no objective for {text!r}")


class KitchenBC(nn.Module):
    def __init__(self, state, controls, views, chunk=CAM_CHUNK, *, intents=4):
        super().__init__()
        self.chunk, self.controls = chunk, controls
        layers = []
        for source, target in ((3, 24), (24, 40), (40, 64), (64, 80)):
            layers += [nn.Conv2d(source, target, 3, stride=2, padding=1),
                       nn.GroupNorm(8, target), nn.SiLU()]
        self.vision = nn.Sequential(*layers, nn.AdaptiveAvgPool2d((3, 3)), nn.Flatten(),
                                    nn.Linear(80 * 9, 96), nn.LayerNorm(96), nn.SiLU())
        self.proprio = nn.Sequential(nn.Linear(state, 96), nn.LayerNorm(96), nn.SiLU())
        self.goal = nn.Embedding(intents, 24)
        self.head = nn.Sequential(nn.Linear(96 * (views + 1) + 24, 192), nn.LayerNorm(192),
                                  nn.SiLU(), nn.Linear(192, 192), nn.SiLU(),
                                  nn.Linear(192, controls * chunk))

    def features(self, images, state, goal):
        batch, views = images.shape[:2]
        vision = self.vision(images.flatten(0, 1)).reshape(batch, views * 96)
        return torch.cat([vision, self.proprio(state), self.goal(goal)], dim=-1)

    def forward(self, images, state, goal):
        action = self.head(self.features(images,state,goal))
        return action.reshape(len(state), self.chunk, self.controls)


class KitchenRoutedBC(KitchenBC):
    """Extend a frozen perceptual backbone without modifying its existing actions."""

    def __init__(self, state, controls, views, chunk=CAM_CHUNK, *, intents=4, routes=()):
        super().__init__(state,controls,views,chunk,intents=intents)
        if len(set(routes))!=len(routes) or any(type(i) is not int or not 0<=i<intents for i in routes):
            raise ValueError("Provide distinct policy routes from the existing task embedding")
        self.routes = nn.ModuleDict({str(i):nn.Sequential(
            nn.Linear(96*(views+1)+24,144),nn.LayerNorm(144),nn.SiLU(),nn.Linear(144,128),nn.SiLU(),
            nn.Linear(128,controls*chunk),
        ) for i in routes})

    def forward(self, images, state, goal):
        features = self.features(images,state,goal)
        outputs = self.head(features)
        for intent,route in self.routes.items():
            mask = goal==int(intent)
            if mask.any():
                outputs[mask] = route(features[mask])
        return outputs.reshape(len(state),self.chunk,self.controls)


BACKBONES = {"cnn": KitchenBC, "attention": AttentiveKitchenBC}


def samples(entries, cameras, control_dim, history_lags=(), *, acquisition=False):
    all_frames = []
    for path, spec in entries:
        if sha256(path) != spec["archive_sha256"]:
            raise ValueError(f"Source changed at {path}")
        episode = Episode(path)
        reason = objective(episode.spec.config.instruction)
        state = episode.data["state"][:-1].astype("float32")
        if history_lags:
            state = trajectory_features(state, history_lags)
        action = episode.data["action"].astype("float32").reshape(-1, control_dim)
        early = np.zeros(episode.steps, dtype=bool)
        if acquisition and reason == 4:
            if episode.spec.config.robots != ("PandaOmron",):
                raise ValueError("The mug acquisition experiment is defined for the Panda mobile actions")
            early = mug_acquisition_mask(action)
        index = np.arange(episode.steps)[:, None] + np.arange(CAM_CHUNK)[None, :]
        valid = index < episode.steps
        chunks = action[np.minimum(index, episode.steps - 1)]
        rgb = np.empty((episode.steps, len(cameras), *episode.spec.config.camera_size, 3), dtype=np.uint8)
        for tick in range(episode.steps):
            frame = episode.images(tick)
            rgb[tick] = np.stack([frame[camera] for camera in cameras])
        all_frames.append((rgb.transpose(0, 1, 4, 2, 3), state, chunks, valid,
                           np.full((episode.steps,), reason, dtype=np.int64), early))
        print(f"Read {path.name} ({episode.steps} steps)", flush=True)
    return tuple(np.concatenate(entries, axis=0) for entries in zip(*all_frames, strict=True))


def corpus(directories, validation_layouts, *, combine_locked_suites=False, canonical_data_order=False):
    from kitchen_records import collect_training

    kept, selection = collect_training(directories, combine_locked_suites=combine_locked_suites)
    archive_info = {}
    for directory in directories:
        for row in json.loads((directory / "summary.json").read_text())["episodes"]:
            if row["archive"]:
                archive_info[(directory / row["archive"]).resolve()] = row
    contract = dataset_contract(Episode(kept[0]).spec)
    missing = validation_layouts - {row["layout"] for row in selection["kept"]}
    if missing:
        raise ValueError(f"Offline validation floor plans lack eligible demonstrations: {sorted(missing)}")
    train, validate = [], []
    for path, selected in zip(kept, selection["kept"], strict=True):
        entry = (path, archive_info[path])
        (validate if selected["layout"] in validation_layouts else train).append(entry)
    if canonical_data_order:
        for fold in (train, validate):
            fold.sort(key=lambda entry:(entry[1]["group"],entry[1]["seed"]))
    if not train or not validate:
        raise ValueError("Fit and validate on distinct demonstrated floor plans")
    return train, validate, contract, selection


def pantry_supervision(entries):
    from kitchen_records import verify_stages

    labels = []
    for path,row in entries:
        episode = Episode(path)
        if objective(episode.spec.config.instruction)!=5 or not row.get("stages"):
            raise ValueError("Stage supervision requires success-only recorded pantry episodes")
        declared = row["stages"]
        sidecar = (path.parent/declared["file"]).resolve()
        if not sidecar.is_relative_to(path.parent) or sha256(sidecar)!=declared["sha256"]:
            raise ValueError("Pantry action-phase receipt changed")
        labels.append(aligned_pantry_phases(verify_stages(json.loads(sidecar.read_text()),
                      task=episode.spec.config.task,archive_sha256=row["archive_sha256"],steps=episode.steps),episode.steps))
    return np.concatenate(labels)


def train(args):
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    train_cases, validation_cases, contract, selection = corpus(
        args.runs, set(args.validation_layout), combine_locked_suites=args.combine_locked_suites,
        canonical_data_order=getattr(args,"canonical_data_order",False),
    )
    args.output.mkdir(parents=True, exist_ok=False)
    device = torch.device(args.device)
    cameras = tuple(contract["camera_shapes"])
    public_states, controls = len(contract["state_names"]), len(contract["action_names"])
    history = PROPRIO_LAGS if getattr(args, "state_history", False) else ()
    acquisition_weight = getattr(args, "mug_acquisition_weight", 1.0)
    phase_weight = getattr(args,"pantry_phase_weight",0.)
    dropout = getattr(args, "camera_dropout", 0.)
    rate = getattr(args,"learning_rate",5e-4)
    if not 1.0 <= acquisition_weight <= 8.0:
        raise ValueError("Use an acquisition weight between 1 and 8")
    if not 0. <= dropout < 1. or (dropout and len(cameras) < 2):
        raise ValueError("Camera dropout requires at least two views and a probability below one")
    if not 1e-6 <= rate <= .01:
        raise ValueError("Use a bounded positive learning rate")
    if not 0.<=phase_weight<=.5 or (phase_weight and args.backbone!="cnn"):
        raise ValueError("Pantry phase supervision is qualified only for the compact CNN with a bounded weight")
    states = public_states * (1 + len(history))
    arrays = samples(train_cases, cameras, controls, history, acquisition=acquisition_weight > 1.0)
    valid = samples(validation_cases, cameras, controls, history)
    qmean = arrays[1].mean(axis=0)
    qstd = np.maximum(arrays[1].std(axis=0), 0.02)
    amean = arrays[2][:, 0].mean(axis=0)
    astd = np.maximum(arrays[2][:, 0].std(axis=0), 0.07)
    prior, prior_weights, lineage = None, None, None
    if getattr(args,"warm_start",None) is not None:
        from kitchen_records import checkpoint_identity

        prior_config = args.warm_start/"checkpoint.json"
        prior = json.loads(prior_config.read_text())
        identity = checkpoint_identity(args.warm_start)
        prior_weights = args.warm_start/"model.safetensors"
        if (prior["contract"] != contract or prior["states"] != states or prior["actions"] != controls
                or prior["chunk"] != CAM_CHUNK or prior.get("backbone","cnn") != args.backbone
                or tuple(prior.get("state_history_lags",())) != tuple(history)):
            raise ValueError("Warm start requires the same public sensors, actions, and model structure")
        qmean, qstd, amean, astd = (np.asarray(prior[k],dtype=np.float32) for k in ("qmean","qstd","amean","astd"))
        if (any(not np.isfinite(values).all() for values in (qmean,qstd,amean,astd))
                or qmean.shape != (states,) or qstd.shape != (states,)
                or amean.shape != (controls,) or astd.shape != (controls,) or min(qstd.min(),astd.min()) <= 0):
            raise ValueError("Warm-start normalization is inconsistent with the model")
        lineage = {"checkpoint_sha256": sha256(prior_config),"weights_sha256": identity["weights_sha256"],
                   "source_layouts": sorted(identity["seen_layouts"]),"source_styles": sorted(identity["seen_styles"]),
                   "source_seeds": sorted(identity["source_seeds"]),
                   "validation_layouts_seen_by_initializer": sorted(identity["seen_layouts"] & set(args.validation_layout))}
    def prepare(values):
        image, q, a, mask, goal, _early = values
        return tuple(torch.from_numpy(x).to(device) for x in (
            image, np.clip((q - qmean) / qstd, -7, 7), (a - amean) / astd, mask, goal
        ))

    batch_data, val_data = prepare(arrays), prepare(valid)
    train_intents, validation_intents = set(arrays[4].tolist()), set(valid[4].tolist())
    if not validation_intents <= train_intents:
        raise ValueError("Offline validation contains an instruction intent absent from fitting")
    intents = max(4, max(train_intents) + 1)
    if prior is not None:
        intents = prior.get("intent_embedding_size",4)
        if max(train_intents) >= intents:
            raise ValueError("Warm start needs an existing embedding for every fitted task intent")
    model = BACKBONES[args.backbone](states, controls, len(cameras), intents=intents).to(device)
    if prior_weights is not None:
        model.load_state_dict(load_file(str(prior_weights)))
    phase_head,phase_train,phase_val,class_weights = None,None,None,None
    if phase_weight:
        phase_train,phase_val = (torch.as_tensor(pantry_supervision(cases),device=device)
                                 for cases in (train_cases,validation_cases))
        if len(phase_train)!=len(batch_data[0]) or len(phase_val)!=len(val_data[0]):
            raise ValueError("Teacher labels are misaligned with observed action frames")
        frequencies = torch.bincount(phase_train,minlength=len(PHASES)).float()
        if not torch.all(frequencies>0):
            raise ValueError("The fit split must demonstrate every pantry manipulation phase")
        class_weights = (frequencies.mean()/frequencies).sqrt().clamp(.3,3)
        with torch.random.fork_rng(devices=[]):
            phase_head = nn.Linear(96*(len(cameras)+1)+24,len(PHASES)).to(device)
    parameters = list(model.parameters())+(list(phase_head.parameters()) if phase_head is not None else [])
    optimizer = torch.optim.AdamW(parameters, lr=rate, weight_decay=0.002)
    channel = torch.tensor([1.0 / (1.0 + 0.15 * i) for i in range(CAM_CHUNK)], device=device)
    split = {"train": [row["archive_sha256"] for _, row in train_cases],
             "offline_layout_holdout": [row["archive_sha256"] for _, row in validation_cases]}
    trace = args.output / "metrics.jsonl"
    dropout_rng = torch.Generator(device=device).manual_seed(args.seed+911) if dropout else None

    def loss(batch, *, augment, phases=None):
        im, state, action, mask, goal = batch
        im = im.float() / 255.0
        if augment:
            n, views = im.shape[:2]
            gain = (torch.rand(n, views, 1, 1, 1, device=device) - 0.5) * 0.24 + 1.0
            level = (torch.rand(n, views, 1, 1, 1, device=device) - 0.5) * 0.12
            im = (im * gain + level).clamp(0.0, 1.0)
            if dropout:
                im = remove_random_views(im,dropout,generator=dropout_rng)
        if phases is None:
            prediction = model(im, state, goal)
        else:
            features = model.features(im,state,goal)
            prediction = model.head(features).reshape(len(im),CAM_CHUNK,controls)
            phase_logits = phase_head(features)
        error = nn.functional.smooth_l1_loss(prediction, action, reduction="none").mean(-1)
        weight = mask * channel[None]
        imitate = (error * weight).sum() / weight.sum().clamp_min(1)
        if phases is None:
            return imitate
        if augment:
            return imitate+phase_weight*nn.functional.cross_entropy(phase_logits,phases,weight=class_weights)
        return imitate,int((phase_logits.argmax(-1)==phases).sum())

    best, best_step = float("inf"), 0
    count = len(batch_data[0])
    partitions = [torch.nonzero(batch_data[-1] == intent, as_tuple=True)[0] for intent in sorted(train_intents)]
    if acquisition_weight > 1.0 and not arrays[5].any():
        raise ValueError("No recorded mug approach ending in a carry action is eligible for acquisition weighting")
    sampling = torch.as_tensor(np.where(arrays[5], acquisition_weight, 1.0), device=device)
    manifest = {
        "schema": "robopolicy-kitchen-bc-v1", "contract": contract, "cameras": list(cameras),
        "params": sum(param.numel() for param in model.parameters()), "states": states,
        "actions": controls, "chunk": CAM_CHUNK, "seed": args.seed,
        "fit_frames": count, "validation_frames": len(val_data[0]),
        "split": split, "validation_layouts": args.validation_layout, "provenance": selection,
        "qmean": qmean.tolist(), "qstd": qstd.tolist(), "amean": amean.tolist(), "astd": astd.tolist(),
        "intent_embedding_size": intents, "balanced_intents": args.balance_intents,
        "canonical_data_order": getattr(args,"canonical_data_order",False),
        "backbone": args.backbone,
        "state_history_lags": list(history),
        "mug_acquisition_weight": acquisition_weight,
        "camera_dropout": dropout,
        **({"pantry_phase_weight":phase_weight,"pantry_phases":list(PHASES),
            "train_only_auxiliary_parameters":sum(param.numel() for param in phase_head.parameters())}
           if phase_head is not None else {}),
        "learning_rate": rate,
        **({"initialized_from":lineage} if lineage is not None else {}),
        "mug_acquisition_frames": int(arrays[5].sum()),
        "backbone_source_sha256": sha256(Path(inspect.getfile(BACKBONES[args.backbone]))),
        "fit_frames_by_intent": dict(zip(sorted(train_intents), map(len, partitions), strict=True)),
        "source_sha256": sha256(Path(__file__)),
    }
    weights = args.output / "model.safetensors"
    checkpoint = args.output / "checkpoint.json"
    with trace.open("x", buffering=1) as stream:
        for step in range(1, args.steps + 1):
            if args.balance_intents:
                portions = [args.batch // len(partitions) + int(i < args.batch % len(partitions))
                            for i in range(len(partitions))]
                indices = torch.cat([
                    items[torch.multinomial(sampling[items], size, replacement=True)] if acquisition_weight > 1.0
                    else items[torch.randint(len(items), (size,), device=device)]
                    for items, size in zip(partitions, portions, strict=True)
                ])
            elif acquisition_weight > 1.0:
                indices = torch.multinomial(sampling, args.batch, replacement=True)
            else:
                indices = torch.randint(count, (args.batch,), device=device)
            optimizer.zero_grad(set_to_none=True)
            objective_loss = loss(tuple(values[indices] for values in batch_data), augment=True,
                                  phases=phase_train[indices] if phase_train is not None else None)
            objective_loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            if step == 1 or step % 100 == 0 or step == args.steps:
                model.eval()
                with torch.inference_mode():
                    totals, n = 0.0, len(val_data[0])
                    correct_phases = 0
                    for start in range(0, n, args.batch):
                        width = min(args.batch, n - start)
                        batch = tuple(v[start:start + width] for v in val_data)
                        result = loss(batch, augment=False,phases=phase_val[start:start+width] if phase_val is not None else None)
                        if phase_val is not None:
                            result,correct = result
                            correct_phases += correct
                        totals += float(result) * width
                model.train()
                val_loss = totals / n
                row = {"step": step, "train_loss": float(objective_loss.detach()), "validation_loss": val_loss}
                if phase_val is not None:
                    row["validation_phase_accuracy"] = correct_phases/n
                print(json.dumps(row), file=stream)
                print(row, flush=True)
                if (step == args.steps if getattr(args,"final_step_checkpoint",False) else val_loss < best):
                    best, best_step = val_loss, step
                    tensors = {key: val.detach().cpu().contiguous() for key, val in model.state_dict().items()}
                    temporary = weights.with_suffix(".tmp.safetensors")
                    save_file(tensors, str(temporary))
                    checksum = sha256(temporary)
                    temporary.replace(weights)
                    write_json(checkpoint, {**manifest, "best_step": best_step,
                                            "best_validation_loss": best, "weights_sha256": checksum})
    write_json(args.output / "training-complete.json", {"completed_steps": args.steps,
                                                         "best_step": best_step, "weights_sha256": sha256(weights)})


def serve(args, *, schema="robopolicy-kitchen-bc-v1", factory=KitchenBC):
    torch.set_num_threads(1)
    config = json.loads((args.checkpoint / "checkpoint.json").read_text())
    weights = args.checkpoint / "model.safetensors"
    if config.get("schema") != schema or sha256(weights) != config["weights_sha256"]:
        raise ValueError("Checkpoint and weights disagree")
    dimensions = config["states"], config["actions"], len(config["cameras"]), config["chunk"]
    intents = config.get("intent_embedding_size", 4)
    fitted_intents = {int(i) for i in config.get("fit_frames_by_intent", {})}
    model = (
        BACKBONES[config.get("backbone", "cnn")](*dimensions, intents=intents)
        if factory is KitchenBC else factory(*dimensions)
    )
    if config.get("additional_action_intents"):
        if factory is not KitchenBC or config.get("backbone","cnn")!="cnn":
            raise ValueError("Additional native action heads need the routed compact backbone")
        model = KitchenRoutedBC(*dimensions,intents=intents,routes=config["additional_action_intents"])
    model.load_state_dict(load_file(str(weights)))
    model.eval()
    qmean, qstd, amean, astd = (torch.tensor(config[k]) for k in ("qmean", "qstd", "amean", "astd"))
    lo = torch.tensor(config["contract"]["action_low"])
    hi = torch.tensor(config["contract"]["action_high"])
    ready = False
    present_cameras = set()
    queue = []
    history = ProprioHistory(len(config["contract"]["state_names"]), config.get("state_history_lags", ()))
    if dimensions[0] != history.dimensions * (1 + len(history.lags)):
        raise ValueError("Checkpoint input width does not match its proprioceptive history")
    recovery = None
    if getattr(args, "drawer_detector", None):
        from kitchen_drawer_recovery import DrawerRecovery

        recovery = DrawerRecovery(args.drawer_detector, config["contract"])
    mug_acquire = None
    if getattr(args, "mug_detector", None):
        from kitchen_mug_acquire import MugGuidedGrasp, MugVisualAcquire

        if recovery is not None or not getattr(args, "proprio_calibration", None):
            raise ValueError("Mug visual acquisition needs its own calibrated tool frame")
        factory = MugGuidedGrasp if getattr(args, "mug_guided_grasp", False) else MugVisualAcquire
        mug_acquire = factory(args.mug_detector, args.proprio_calibration, config["contract"])
    pantry_acquire = None
    if getattr(args,"pantry_detector",None):
        from kitchen_pantry_acquire import PantryVisualAcquire

        if recovery is not None or mug_acquire is not None or not getattr(args,"proprio_calibration",None):
            raise ValueError("Pantry visual acquisition needs its own public tool-frame calibration")
        pantry_acquire = PantryVisualAcquire(args.pantry_detector,args.proprio_calibration,config["contract"],
                                             keypoints_only=getattr(args,"pantry_keypoints_only",False))
    for line in sys.stdin:
        request = {}
        try:
            request = json.loads(line)
            if request["type"] == "reset":
                ready, queue = False, []
                history.reset()
                spec = EnvironmentSpec.from_dict(request["environment"])
                contract = dataset_contract(spec)
                missing_allowed = (getattr(args,"zero_missing_views",False) and recovery is None
                                   and mug_acquire is None and pantry_acquire is None)
                if contract != config["contract"] and not (missing_allowed and same_camera_subset(contract,config["contract"])):
                    raise ValueError("Inference does not match the trained camera and action contract")
                present_cameras = set(contract["camera_shapes"])
                if recovery is not None:
                    from kitchen_drawer_recovery import TASK

                    if spec.config.task != TASK or spec.config.kwargs.get("randomize_cameras"):
                        raise ValueError("Drawer visual recovery is qualified only for the fixed-camera station task")
                    recovery.reset()
                if mug_acquire is not None:
                    from kitchen_mug_acquire import TASK

                    if spec.config.task != TASK or spec.config.kwargs.get("randomize_cameras"):
                        raise ValueError("Mug visual acquisition requires the fixed-camera mug task")
                    mug_acquire.reset()
                if pantry_acquire is not None:
                    if (spec.config.task!=pantry_acquire.target_task or spec.config.kwargs.get("randomize_cameras")
                            or "can" not in spec.config.instruction.lower().split()):
                        raise ValueError("Pantry visual acquisition requires a fixed-camera can task")
                    pantry_acquire.reset()
                ready = True
                result = {"ready": True, "metadata": {"weights_sha256": config["weights_sha256"],
                          "uses_instruction": True, "uses_privileged_state": False,
                          "replan_interval": args.replan,
                          **({"missing_camera_fill": "zero", "trained_camera_dropout": config.get("camera_dropout",0.)}
                             if missing_allowed else {}),
                          **({"state_history_lags": list(history.lags)} if history.lags else {}),
                          **({"mug_acquisition": "guided-public-stereo-v1" if getattr(args, "mug_guided_grasp", False)
                             else "coarse-public-stereo-v1", "detector_sha256": mug_acquire.sha}
                             if mug_acquire is not None else {}),
                          **({"pantry_acquisition":"public-stereo-can-grasp-v1","detector_sha256":pantry_acquire.sha,
                              "uses_mask_gate":not pantry_acquire.keypoints_only}
                             if pantry_acquire is not None else {}),
                          **({"recovery": "visual-drawer-v1", "detector_sha256": recovery.sha}
                             if recovery is not None else {})}}
            elif request["type"] == "observation" and ready:
                features = history.append(request["state"])
                if not queue:
                    images = []
                    for name in config["cameras"]:
                        if name not in present_cameras:
                            images.append(np.zeros(config["contract"]["camera_shapes"][name],dtype=np.uint8))
                            continue
                        frame = request["images"][name]
                        if frame["encoding"] != "png":
                            raise ValueError("Expected the Workbench PNG observation protocol")
                        with Image.open(io.BytesIO(base64.b64decode(frame["data"], validate=True))) as img:
                            images.append(np.array(img.convert("RGB")))
                    action = recovery.action(dict(zip(config["cameras"], images, strict=True))) if recovery else None
                    if mug_acquire is not None:
                        action = mug_acquire.action(dict(zip(config["cameras"], images, strict=True)),
                                                    np.asarray(request["state"]))
                    if pantry_acquire is not None:
                        action = pantry_acquire.action(dict(zip(config["cameras"],images,strict=True)),
                                                       np.asarray(request["state"]))
                    if action is not None:
                        queue = [action]
                    else:
                        pixels = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).float() / 255.0
                        state = ((torch.from_numpy(features) - qmean) / qstd).clamp(-7, 7)
                        task = torch.tensor([objective(request["instruction"])])
                        if task.item() >= intents or (fitted_intents and task.item() not in fitted_intents):
                            raise ValueError("This checkpoint was never trained for the requested intent")
                        with torch.inference_mode():
                            window = (model(pixels[None], state[None], task)[0] * astd + amean).clamp(lo, hi)
                        queue = window[:args.replan].tolist()
                result = {"action": queue.pop(0)}
            else:
                raise ValueError("Reset and verify the environment before requesting observations")
        except Exception as error:
            result = {"error": f"{type(error).__name__}: {error}"}
        print(json.dumps({"id": request.get("id"), **result}, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="command", required=True)
    fit = cmd.add_parser("train")
    fit.add_argument("runs", type=Path, nargs="+")
    fit.add_argument("--output", type=Path, required=True)
    fit.add_argument("--validation-layout", type=int, action="append", required=True)
    fit.add_argument("--combine-locked-suites", action="store_true")
    fit.add_argument("--canonical-data-order", action="store_true",
                     help="Sort recordings by case identity before deterministic paired fitting")
    fit.add_argument("--camera-dropout", type=float, default=0.,
                     help="Whole-camera training dropout with at least one calibrated view retained")
    fit.add_argument("--warm-start", type=Path, help="Initialize from a compatible private kitchen checkpoint")
    fit.add_argument("--learning-rate", type=float, default=5e-4)
    fit.add_argument("--final-step-checkpoint", action="store_true",
                     help="Choose the fixed final training step without validation-based selection")
    fit.add_argument("--balance-intents", action="store_true")
    fit.add_argument("--state-history", action="store_true",
                     help="Use public proprioceptive changes over the past four and twelve action ticks")
    fit.add_argument("--mug-acquisition-weight", type=float, default=1.0,
                     help="Oversample demonstrated mug approach and grasp before the first sustained carry")
    fit.add_argument("--pantry-phase-weight",type=float,default=0.,
                     help="Supervise latent package-transfer phases only while training")
    fit.add_argument("--backbone", choices=tuple(BACKBONES), default="cnn")
    fit.add_argument("--steps", type=int, default=1400)
    fit.add_argument("--batch", type=int, default=96)
    fit.add_argument("--seed", type=int, default=223)
    fit.add_argument("--device", default="cuda")
    run = cmd.add_parser("serve")
    run.add_argument("--checkpoint", type=Path, required=True)
    run.add_argument("--replan", choices=(1, 2, 3, 4, 8), default=3, type=int)
    run.add_argument("--drawer-detector", type=Path)
    run.add_argument("--mug-detector", type=Path)
    run.add_argument("--pantry-detector",type=Path)
    run.add_argument("--pantry-keypoints-only",action="store_true")
    run.add_argument("--mug-guided-grasp", action="store_true")
    run.add_argument("--zero-missing-views", action="store_true")
    run.add_argument("--proprio-calibration", type=Path)
    args = parser.parse_args()
    train(args) if args.command == "train" else serve(args)


if __name__ == "__main__":
    main()
