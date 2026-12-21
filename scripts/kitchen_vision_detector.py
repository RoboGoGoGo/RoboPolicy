"""Pretrain a small button detector from varied, calibrated native camera renders."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from torch import nn

from robopolicy.artifacts import sha256, write_json

SCHEMA = "robopolicy-kitchen-contact-detector-v1"
SEMANTIC_SCHEMA = "robopolicy-kitchen-semantic-contact-detector-v1"


class Conv(nn.Sequential):
    def __init__(self, a, b, stride=1, dilation=1):
        super().__init__(nn.Conv2d(a, b, 3, stride=stride, padding=dilation, dilation=dilation),
                         nn.GroupNorm(8, b), nn.SiLU())


class ButtonDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(Conv(3, 32, 2), Conv(32, 48, 2))
        self.context = nn.Sequential(Conv(48, 64), Conv(64, 64, dilation=2), Conv(64, 64, dilation=4))
        self.heat = nn.Sequential(Conv(112, 48), nn.Conv2d(48, 1, 1))
        self.presence_and_depth = nn.Sequential(nn.AdaptiveAvgPool2d(2), nn.Flatten(),
                                               nn.Linear(256, 80), nn.SiLU(), nn.Linear(80, 2))

    def forward(self, rgb):
        stem = self.stem(rgb)
        context = self.context(stem)
        heat = self.heat(torch.cat((stem, context), dim=1))[:, 0]
        value = self.presence_and_depth(context)
        return heat, value[:, 0], value[:, 1].exp()


class SemanticButtonDetector(ButtonDetector):
    """Locate the whole appliance so the keypoint does not have to find a tiny switch alone."""

    def __init__(self):
        super().__init__()
        self.foreground = nn.Sequential(Conv(112, 48), nn.Conv2d(48, 1, 1))
        self.local_shape = nn.Sequential(nn.Linear(66, 80), nn.SiLU(), nn.Linear(80, 2))

    def with_mask(self, rgb):
        stem = self.stem(rgb)
        context = self.context(stem)
        fused = torch.cat((stem, context), dim=1)
        mask = self.foreground(fused)
        probability = mask.sigmoid()
        # Keep a finite, soft prior so an amodal keypoint can lie behind an occluder.
        support = nn.functional.avg_pool2d(probability, 5, stride=1, padding=2)
        heat = (self.heat(fused) + 0.65 * (support + 0.04).log())[:, 0]
        mass = probability.sum((-1, -2)).clamp_min(0.1)
        pooled = (context * probability).sum((-1, -2)) / mass
        coverage = probability.mean((-1, -2))
        peak = probability.amax((-1, -2))
        values = self.local_shape(torch.cat((pooled, coverage, peak), dim=1))
        return heat, values[:, 0], values[:, 1].exp(), mask[:, 0]

    def forward(self, rgb):
        return self.with_mask(rgb)[:3]


def pixel_from_heat(heat, image_size):
    h, w = heat.shape[-2:]
    peak = heat.flatten(1).argmax(1)
    yy, xx = torch.meshgrid(torch.arange(h, device=heat.device), torch.arange(w, device=heat.device), indexing="ij")
    near = ((yy - (peak // w)[:, None, None]).abs() < 3) & ((xx - (peak % w)[:, None, None]).abs() < 3)
    logits = heat.masked_fill(~near, -torch.inf).flatten(1)
    kernel = logits.softmax(1)
    return torch.stack((kernel @ (xx.flatten() + 0.5) * image_size / w,
                        kernel @ (yy.flatten() + 0.5) * image_size / h), dim=1)


def load_data(directory, supplements=()):
    from kitchen_records import digest

    plan = json.loads((directory / "plan.json").read_text())
    information = json.loads((directory / "summary.json").read_text())
    if information["plan_sha256"] != digest(plan):
        raise ValueError("Vision pretraining plan changed")
    task = information.get("target_task", "TurnOnMicrowave")
    repaired = {}
    for folder in supplements:
        extra = json.loads((folder / "summary.json").read_text())
        if (extra["plan_sha256"] != information["plan_sha256"]
                or digest(json.loads((folder / "plan.json").read_text())) != information["plan_sha256"]
                or extra["size"] != information["size"] or extra.get("semantic") != information.get("semantic")
                or extra.get("mount_only", False) != information.get("mount_only", False)
                or extra.get("target_task", "TurnOnMicrowave") != task):
            raise ValueError("A recovered render does not match the original scene and camera plan")
        for replacement in extra["episodes"]:
            key = (replacement["group"], replacement["seed"])
            if key in repaired or "archive" not in replacement:
                raise ValueError("Duplicate or incomplete recovery case")
            repaired[key] = (replacement, folder)
    groups = {g["id"]: g for g in plan["groups"]}
    rows = []
    cameras = {}
    for item in information["episodes"]:
        base = directory
        if "archive" not in item:
            key = (item["group"], item["seed"])
            if key not in repaired:
                raise ValueError(f"Incomplete rendered source case {item['group']}")
            item, base = repaired.pop(key)
        path = (base / item["archive"]).resolve()
        group = groups[item["group"]]
        if not path.is_relative_to(base.resolve()) or sha256(path) != item["sha256"]:
            raise ValueError(f"Rendered packet changed: {path.name}")
        layout = group["config"]["kwargs"]["layout_and_style_ids"][0][0]
        if (group["split"] != item["split"] or item["seed"] not in plan["suite"]["seeds"]
                or group["config"]["task"] != task):
            raise ValueError("Vision case changed its training or holdout membership")
        kwargs = group["config"]["kwargs"]
        key = {
            **({"camera_rig": "robocasa-cotraining"} if kwargs.get("use_cotraining_cameras") else {}),
            **({"camera_vertical_fov_deg": kwargs["camera_vertical_fov_deg"]}
               if "camera_vertical_fov_deg" in kwargs else {}),
        }
        if rows and key != cameras:
            raise ValueError("The rendered data mixes camera rigs")
        cameras = key
        with np.load(path, allow_pickle=False) as stored:
            packet = {field: stored[field] for field in stored.files}
        if len(packet["rgb"]) != item["frames"]:
            raise ValueError("Rendered frame denominator changed")
        rows.append((layout, item["split"], packet))
    if repaired:
        raise ValueError("Recovery should only supply cases that failed in the original run")
    return rows, {**information, "camera_contract": cameras}


def profile(sets, cameras):
    calibration = {}
    for index, camera in enumerate(cameras):
        angles, poses = [], []
        for _, _, b in sets:
            mask = (b["camera_mode"] == 0) & (b["camera_index"] == index)
            angles += b["camera_vertical_fov"][mask].tolist()
            poses += b["camera_in_robot_frame"][mask].tolist()
        if not poses or np.max(np.abs(np.array(poses) - poses[0])) > 0.001:
            raise ValueError(f"Cannot use {camera} as a calibrated rigid view")
        if max(angles) - min(angles) > 0.001:
            raise ValueError("Native focal angle changed across layouts")
        calibration[camera] = {"position_robot_m": poses[0][:3], "rotation_camera_to_robot": poses[0][3:],
                               "vertical_fov_deg": angles[0]}
    return calibration


def tensors(rows, device):
    values = []
    for _, _, row in rows:
        image = row["rgb"].transpose(0, 3, 1, 2)
        visible = row["ray_visible"]
        uv = np.nan_to_num(row["uv_px"], nan=0.0)
        pose = row["camera_in_robot_frame"]
        target = row.get("frame_target_xyz_base_m", row["target_xyz_base_m"])
        camera_vec = target - pose[:, :3]
        depth = -np.einsum("ij,ij->i", camera_vec, pose[:, 3:].reshape(-1, 3, 3)[:, :, 2])
        mask = row.get("fixture_mask", np.zeros(image.shape[:1] + image.shape[2:], dtype=bool))
        projection = row["in_frame"] & (mask.sum(axis=(1, 2)) >= 42)
        values.append((image, visible, uv, np.clip(depth, 0.08, 3), row["camera_mode"], pose, mask, projection))
    return tuple(torch.from_numpy(np.concatenate(item, axis=0)).to(device)
                 for item in zip(*values, strict=True))


def train(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    device = torch.device(args.device)
    rows, info = load_data(args.dataset, args.recovered)
    training = [r for r in rows if r[1] == "training" and r[0] not in args.validate]
    validation = [r for r in rows if r[1] == "training" and r[0] in args.validate]
    evaluation = [r for r in rows if r[1] == "evaluation"]
    if not (training and validation and evaluation):
        raise ValueError("Require separate fitted, model-selection, and evaluation floor plans")
    if set(r[0] for r in evaluation) & set(r[0] for r in training + validation):
        raise ValueError("Fresh evaluation leaked into the fit")
    calibration = profile(training, ("robot0_agentview_left", "robot0_agentview_right"))
    args.output.mkdir(parents=True, exist_ok=False)
    a, b, c = (tensors(part, device) for part in (training, validation, evaluation))
    semantic = info.get("semantic", False)
    target_task = info.get("target_task", "TurnOnMicrowave")
    selection_view = "native" if target_task == "RoboScenarioPlacePantryPackageOnPrepStation" else "all"
    sparse_mask = None
    if args.sparse_package_mask:
        if not semantic or target_task != "RoboScenarioPlacePantryPackageOnPrepStation":
            raise ValueError("Sparse-package mask supervision requires native semantic package images")
        from robopolicy.kitchen_sparse_mask import sparse_foreground_loss

        sparse_mask = sparse_foreground_loss
    net = (SemanticButtonDetector if semantic else ButtonDetector)().to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=9e-4, weight_decay=0.002)
    size = a[0].shape[-1]

    def calculate(images, visible, uv, depth, mask, projected, *, perturb=False):
        rgb = images.float() / 255
        if perturb:
            shape = (len(rgb), 1, 1, 1)
            rgb = (rgb * (0.77 + 0.46 * torch.rand(shape, device=device))
                   + 0.14 * (torch.rand(shape, device=device) - 0.5)).clamp(0, 1)
        if semantic:
            heat, logits, inferred_depth, predicted_mask = net.with_mask(rgb)
            accepted = projected if target_task == "TurnOnMicrowave" else visible
        else:
            heat, logits, inferred_depth = net(rgb)
            predicted_mask = None
            accepted = visible
        h, w = heat.shape[-2:]
        yy, xx = torch.meshgrid((torch.arange(h, device=device) + 0.5) * size / h,
                                (torch.arange(w, device=device) + 0.5) * size / w, indexing="ij")
        distance = (xx - uv[:, 0, None, None]).square() + (yy - uv[:, 1, None, None]).square()
        target = (-distance / (2 * 3.4 ** 2)).flatten(1).softmax(-1)
        position = (-(target * heat.flatten(1).log_softmax(-1)).sum(1) * accepted).sum() / accepted.sum().clamp_min(1)
        confidence = nn.functional.binary_cross_entropy_with_logits(logits, accepted.float())
        scale = (nn.functional.smooth_l1_loss(inferred_depth, depth, reduction="none") * accepted).sum() / accepted.sum().clamp_min(1)
        total = position + 0.65 * confidence + 1.5 * scale
        if sparse_mask is not None:
            total = total + 1.2*sparse_mask(predicted_mask,mask)
        elif semantic:
            mip = nn.functional.adaptive_avg_pool2d(mask.float().unsqueeze(1), (h, w))[:, 0]
            mask_loss = nn.functional.binary_cross_entropy_with_logits(predicted_mask, mip)
            values = predicted_mask.sigmoid()
            overlap = (2 * (values * mip).sum((-1, -2)) + 1.0) / (values.sum((-1, -2)) + mip.sum((-1, -2)) + 1.0)
            total = total + 1.2 * (mask_loss + 1.0 - overlap.mean())
        return total, heat, logits, inferred_depth, predicted_mask

    def measure(data):
        net.eval()
        outcome = []
        with torch.inference_mode():
            for start in range(0, len(data[0]), args.batch):
                batch = tuple(data[k][start:start + args.batch] for k in (0, 1, 2, 3, 6, 7))
                _, heat, p, depth, foreground = calculate(*batch)
                delta = (pixel_from_heat(heat, size) - batch[2]).norm(dim=1)
                peak = (foreground.sigmoid().flatten(1).amax(1) if foreground is not None else torch.zeros_like(delta))
                outcome.append(torch.stack((delta, p.sigmoid(), (depth - batch[3]).abs(), peak), dim=1).cpu().numpy())
        result = np.concatenate(outcome)
        visible, modes = data[1].cpu().numpy(), data[4].cpu().numpy()
        seen = result[:, 1] >= 0.5

        def section(mask):
            good = mask & visible
            bad = mask & ~visible
            return {"frames": int(mask.sum()), "visible": int(good.sum()),
                    "pixel_median": float(np.median(result[good, 0])) if good.any() else None,
                    "pixel_within_8": float(np.mean(result[good, 0] <= 8)) if good.any() else None,
                    "depth_median_error_m": float(np.median(result[good, 2])) if good.any() else None,
                    "visible_recall": float(np.mean(seen[good])) if good.any() else None,
                    "false_positive_rate": float(np.mean(seen[bad])) if bad.any() else None,
                    **({"foreground_peak_p10":float(np.quantile(result[good,3],.10)),
                        "foreground_peak_median":float(np.median(result[good,3]))} if semantic and good.any() else {})}

        return {"all": section(np.ones(len(result), dtype=bool)), "native": section(modes == 0)}

    best, best_step = float("inf"), 0
    with (args.output / "metrics.jsonl").open("x", buffering=1) as log:
        for step in range(1, args.steps + 1):
            net.train()
            index = torch.randint(len(a[0]), (args.batch,), device=device)
            loss, *_ = calculate(*(a[k][index] for k in (0, 1, 2, 3, 6, 7)), perturb=True)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if step == 1 or step % 100 == 0 or step == args.steps:
                measured = measure(b)
                score = measured[selection_view]["pixel_median"]
                row = {"step": step, "train_loss": float(loss.detach()), "validation": measured}
                line = json.dumps(row)
                print(line, file=log)
                print(line, flush=True)
                if score is not None and score < best:
                    best, best_step = score, step
                    save_file({k: v.detach().cpu().contiguous() for k, v in net.state_dict().items()},
                              str(args.output / "model.safetensors"))
    from safetensors.torch import load_file

    net.load_state_dict(load_file(str(args.output / "model.safetensors")))
    write_json(args.output / "detector.json", {
        "schema": SEMANTIC_SCHEMA if semantic else SCHEMA, "image_size": size, "seed": args.seed,
        "params": sum(p.numel() for p in net.parameters()), "best_step": best_step,
        "weights_sha256": sha256(args.output / "model.safetensors"), "source_sha256": sha256(Path(__file__)),
        "dataset_plan_sha256": info["plan_sha256"], "training_layouts": [r[0] for r in training],
        "target_task": target_task,
        "validation_selection_view": selection_view,
        "sparse_package_mask":args.sparse_package_mask,
        "recovered_render_source_sha256": [sha256(path / "summary.json") for path in args.recovered],
        "validation_layouts": [r[0] for r in validation], "evaluation_layouts": [r[0] for r in evaluation],
        "camera_profile": calibration,
        "camera_contract": info["camera_contract"],
        "validation": measure(b), "evaluation": measure(c),
    })


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--validate", type=int, action="append", required=True)
    p.add_argument("--recovered", type=Path, action="append", default=[])
    p.add_argument("--seed", default=283, type=int)
    p.add_argument("--steps", default=900, type=int)
    p.add_argument("--batch", default=32, type=int)
    p.add_argument("--device", default="cuda")
    p.add_argument("--sparse-package-mask",action="store_true",help="Balance tiny foreground targets against background")
    train(p.parse_args())


if __name__ == "__main__":
    main()
