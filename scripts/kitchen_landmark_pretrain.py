"""Pretrain our native multi-view contact model from matched replay labels."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from robogogogo.workbench.episodes import Episode
from robogogogo.workbench.lerobot_export import dataset_contract
from safetensors.torch import save_file

from robopolicy.artifacts import sha256, write_json
from robopolicy.kitchen_curriculum import mug_acquisition_mask
from robopolicy.kitchen_landmarks import KitchenLandmarks


def load_data(root, validation, evaluation, *, student_roots=()):
    manifest = json.loads((root / "summary.json").read_text())
    splits = {key: [] for key in ("fit", "validation", "evaluation")}
    used = {key: [] for key in splits}
    cameras, contract = (), None
    seen = set()
    scheduled = [(root, row, None) for row in manifest["episodes"]]
    for directory in student_roots:
        active = json.loads((directory / "summary.json").read_text())
        if active["task"] != manifest["task"] or active["errors"]:
            raise ValueError("Student observations must be complete and share the fitted contact target")
        student_hash = active["student_weights_sha256"]
        scheduled.extend((directory, row, student_hash) for row in active["episodes"])
    for source_root, row, student_hash in scheduled:
        if row["labels"] is None or row["error"] is not None:
            continue
        labels_path, archive = (source_root / row["labels"]).resolve(), Path(row["archive"])
        if (not labels_path.is_relative_to(source_root.resolve()) or sha256(labels_path) != row["labels_sha256"]
                or sha256(archive) != row["sha256"] or row["sha256"] in seen):
            raise ValueError("A supervised archive is duplicated or no longer matches its label receipt")
        seen.add(row["sha256"])
        label = json.loads(labels_path.read_text())
        episode = Episode(archive)
        from_student = student_hash is not None
        if from_student:
            policy = episode.manifest["policy"]
            if (row.get("origin") != "student_observations" or row["layout"] in validation | evaluation
                    or not row["group"].startswith("training-")
                    or not archive.resolve().is_relative_to(source_root.resolve())
                    or policy["name"] != "frozen-public-contact-explorer"
                    or policy["runtime"].get("uses_privileged_state") is not False
                    or policy["runtime"].get("weights_sha256") != student_hash):
                raise ValueError("Policy-visited samples may augment fitting only in their declared training layouts")
        if (label["archive_sha256"] != row["sha256"] or label["task"] != manifest["task"]
                or episode.spec.config.task != manifest["task"] or label["steps"] != episode.steps
                or (not from_student and not episode.summary()["success"])
                or episode.spec.task_metadata["layout_id"] != row["layout"]
                or episode.spec.task_metadata["privileged_state"]):
            raise ValueError("Expected aligned target labels and a successful public native trajectory")
        current = dataset_contract(episode.spec)
        if contract is None:
            cameras, contract = tuple(current["camera_shapes"]), current
        if contract != current:
            raise ValueError("Keep the body and calibrated camera contract fixed for this experiment")
        split = "validation" if row["layout"] in validation else "evaluation" if row["layout"] in evaluation else "fit"
        mask = np.ones(episode.steps, dtype=bool) if from_student else mug_acquisition_mask(episode.data["action"])
        times = tuple(int(frame["observation_index"]) for frame in label["frames"])
        if sorted(set(times)) != list(times) or times[0] != 0 or times[-1] != episode.steps:
            raise ValueError("Replay labels need ordered unique timestamps, including both endpoints")
        added = 0
        for tick, frame in zip(times, label["frames"], strict=True):
            if tick >= episode.steps or not mask[tick]:
                continue
            pixels = episode.images(tick)
            delta = np.asarray(frame["target_displacement_from_tool_base_m"], dtype=np.float32)
            direction = np.asarray(frame["target_outward_base"], dtype=np.float32)
            if (delta.shape != (3,) or direction.shape != (3,) or not np.isfinite(delta).all()
                    or not np.isclose(np.linalg.norm(direction), 1., atol=.001)):
                raise ValueError("Labels need a finite 3D displacement and unit approach direction")
            splits[split].append((np.stack([pixels[name] for name in cameras]).transpose(0, 3, 1, 2),
                                  episode.data["state"][tick], delta, direction))
            added += 1
        if added:
            used[split].append({"layout": row["layout"], "archive_sha256": row["sha256"],
                                "label_sha256": row["labels_sha256"], "samples": added,
                                "origin": "student_observations" if from_student else "expert_replay"})
    actual = {stage: {row["layout"] for row in rows} for stage, rows in used.items()}
    if not all(splits.values()) or actual["validation"] != validation or actual["evaluation"] != evaluation:
        raise ValueError(f"Missing fit or held-out labels under the locked split: {actual}")
    packets = {key: tuple(np.stack(part) for part in zip(*values, strict=True)) for key, values in splits.items()}
    return packets, used, cameras, contract


def metrics(model, data, size, *, permuted=False):
    images, obs, target, direction = data
    device = obs.device
    pieces = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(obs), size):
            index = torch.arange(start, min(start+size, len(obs)), device=device)
            guess, front = model(images[(index+len(obs)//3) % len(obs) if permuted else index].float()/255., obs[index])
            pieces.append(torch.stack(((guess-target[index]).norm(dim=1),
                                       (front*direction[index]).sum(1).clamp(-1., 1.).acos().rad2deg(),
                                       target[index].norm(dim=1)), dim=1).cpu().numpy())
    values = np.concatenate(pieces)
    near = (values[:, 2] >= .018) & (values[:, 2] <= .15)
    return {"samples": len(values), "median_position_m": float(np.median(values[:, 0])),
            "p90_position_m": float(np.quantile(values[:, 0], .90)),
            "near_samples": int(near.sum()), "near_median_position_m": float(np.median(values[near, 0])) if near.any() else None,
            "median_direction_deg": float(np.median(values[:, 1]))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validation-layout", type=int, action="append", required=True)
    parser.add_argument("--evaluation-layout", type=int, action="append", required=True)
    parser.add_argument("--student-labels", type=Path, action="append", default=[])
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--seed", type=int, default=439)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    validation, evaluation = set(args.validation_layout), set(args.evaluation_layout)
    if validation & evaluation or args.steps <= 0 or args.batch <= 0:
        raise ValueError("Use disjoint floor-plan splits and positive training budgets")
    torch.set_num_threads(2)
    packets, used, cameras, contract = load_data(args.labels, validation, evaluation, student_roots=args.student_labels)
    args.output.mkdir(parents=True, exist_ok=False)
    mean, scale = packets["fit"][1].mean(0), packets["fit"][1].std(0).clip(.02)
    device = torch.device(args.device)
    data = {part: tuple(torch.as_tensor(x, device=device) for x in (rgb, ((q-mean)/scale).clip(-7, 7), target, direction))
            for part, (rgb, q, target, direction) in packets.items()}
    images, q, target, direction = data["fit"]
    outcomes = {}
    for name, use_images in (("proprio", False), ("vision", True)):
        torch.manual_seed(args.seed)
        model = KitchenLandmarks(q.shape[1], len(cameras), vision=use_images).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.0006, weight_decay=.002)
        best_metric, best = float("inf"), None
        for step in range(1, args.steps+1):
            model.train()
            idx = torch.randint(len(q), (args.batch,), device=device)
            pixels = images[idx].float()/255. if use_images else None
            if use_images:
                aug = torch.rand((args.batch, len(cameras), 1, 1, 1), device=device)
                pixels = (pixels * (.82 + aug*.36) + (aug-.5)*.10).clamp(0, 1)
            delta, front = model(pixels, q[idx])
            weight = torch.where(target[idx].norm(dim=1) <= .15, 1.5, 1.)
            error = torch.nn.functional.smooth_l1_loss(delta, target[idx], beta=.03, reduction="none").mean(1)
            loss = ((error + .018*(1.-(front*direction[idx]).sum(1))) * weight).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.)
            optimizer.step()
            if step == 1 or step % 100 == 0 or step == args.steps:
                score = metrics(model, data["validation"], args.batch)
                print(json.dumps({"variant": name, "step": step, "train_loss": float(loss.detach()),
                                  "validation": score}), flush=True)
                if score["median_position_m"] < best_metric:
                    best_metric, best_step = score["median_position_m"], step
                    best = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        model.load_state_dict(best)
        path = args.output / (name + ".safetensors")
        save_file(best, str(path))
        outcomes[name] = {"best_step": best_step, "parameters": sum(p.numel() for p in model.parameters()),
                          "weights_sha256": sha256(path), "validation": metrics(model, data["validation"], args.batch),
                          "evaluation": metrics(model, data["evaluation"], args.batch)}
        if use_images:
            outcomes[name]["shuffled_evaluation"] = metrics(model, data["evaluation"], args.batch, permuted=True)
    write_json(args.output / "summary.json", {
        "scope": "Offline native mug contact prediction; not manipulation success", "contract": contract,
        "cameras": cameras, "sources": used, "proprio_mean": mean.tolist(), "proprio_scale": scale.tolist(),
        "seed": args.seed, "metrics": outcomes, "fit_source_sha256": sha256(Path(__file__)),
    })


if __name__ == "__main__":
    main()
