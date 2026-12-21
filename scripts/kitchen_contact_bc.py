"""Distill simulated contact frames as auxiliary visual bottlenecks for kitchen BC."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from kitchen_bc import CAM_CHUNK, objective, serve
from PIL import Image
from robogogogo.workbench.episodes import Episode
from robogogogo.workbench.lerobot_export import dataset_contract
from kitchen_records import collect_training
from safetensors.torch import save_file
from torch import nn

from robopolicy.artifacts import sha256, write_json

SCHEMA = "robopolicy-kitchen-contact-bc-v2"


class ViewContactPolicy(nn.Module):
    def __init__(self, states, controls, views, chunk=CAM_CHUNK):
        super().__init__()
        self.chunk, self.controls = chunk, controls
        self.visual = nn.Sequential(*[
            layer for incoming, outgoing in ((3, 24), (24, 40), (40, 64), (64, 80))
            for layer in (nn.Conv2d(incoming, outgoing, 3, stride=2, padding=1),
                          nn.GroupNorm(8, outgoing), nn.SiLU())
        ])
        self.spatial = nn.Conv2d(80, 1, kernel_size=1)
        self.visible = nn.Linear(80, 1)
        self.features = nn.Sequential(nn.AdaptiveAvgPool2d((3, 3)), nn.Flatten(),
                                      nn.Linear(720, 96), nn.LayerNorm(96), nn.SiLU())
        self.proprio = nn.Sequential(nn.Linear(states, 96), nn.LayerNorm(96), nn.SiLU())
        self.objective = nn.Embedding(4, 24)
        width = (96 + 3) * views + 96 + 24
        self.contact = nn.Sequential(nn.Linear(width, 128), nn.SiLU(), nn.Linear(128, 6))
        self.action = nn.Sequential(nn.Linear(width + 6, 192), nn.LayerNorm(192), nn.SiLU(),
                                    nn.Linear(192, 192), nn.SiLU(), nn.Linear(192, chunk * controls))

    def predict(self, pictures, proprio, objective_token):
        batch, views = pictures.shape[:2]
        spatial = self.visual(pictures.flatten(0, 1))
        height, width = spatial.shape[-2:]
        grid_x = (torch.arange(width, device=pictures.device, dtype=pictures.dtype) + 0.5) * 2 / width - 1
        grid_y = (torch.arange(height, device=pictures.device, dtype=pictures.dtype) + 0.5) * 2 / height - 1
        yy, xx = torch.meshgrid(grid_y, grid_x, indexing="ij")
        p = self.spatial(spatial).flatten(1).softmax(-1)
        uv = (p @ torch.stack((xx.flatten(), yy.flatten()), dim=-1)).reshape(batch, views, 2)
        visible = self.visible(spatial.mean((-1, -2))).reshape(batch, views)
        context = torch.cat((self.features(spatial).reshape(batch, -1), uv.reshape(batch, -1),
                             visible.sigmoid(), self.proprio(proprio), self.objective(objective_token)), dim=-1)
        contact = self.contact(context)
        action = self.action(torch.cat((context, contact), dim=-1)).reshape(batch, self.chunk, self.controls)
        return action, contact, uv, visible

    def forward(self, pictures, proprio, objective_token):
        return self.predict(pictures, proprio, objective_token)[0]


def selected_runs(directories):
    archives, selection = collect_training(directories)
    source = {}
    for directory in directories:
        for row in json.loads((directory / "summary.json").read_text())["episodes"]:
            if row["archive"]:
                source[(directory / row["archive"]).resolve()] = (directory, row)
    return list(zip(archives, selection["kept"], (source[a] for a in archives), strict=True)), selection


def records(data, cameras, size):
    accum = []
    for archive, selected, (folder, row) in data:
        episode = Episode(archive)
        ticks = episode.steps
        state, actions = episode.data["state"][:-1].astype("float32"), episode.data["action"].astype("float32")
        images = np.empty((ticks, len(cameras), 3, *size), dtype=np.uint8)
        for tick in range(ticks):
            public = episode.images(tick)
            for view, camera in enumerate(cameras):
                pixels = public[camera]
                if pixels.shape[:2] != tuple(size):
                    pixels = np.array(Image.fromarray(pixels).resize(size[::-1], Image.Resampling.BILINEAR))
                images[tick, view] = pixels.transpose(2, 0, 1)
        goals = np.zeros((ticks, 6), dtype="float32")
        uv = np.zeros((ticks, len(cameras), 2), dtype="float32")
        in_frame = np.zeros((ticks, len(cameras)), dtype=bool)
        labeled = np.zeros(ticks, dtype=bool)
        if row.get("affordances"):
            receipt = row["affordances"]
            annotation = (folder / receipt["file"]).resolve()
            labels = json.loads(annotation.read_text())
            if (not annotation.is_relative_to(folder.resolve()) or sha256(annotation) != receipt["sha256"]
                    or labels["archive_sha256"] != selected["sha256"] or len(labels["frames"]) != ticks + 1):
                raise ValueError("Affordance labels do not match the archived public stream")
            h, w = episode.spec.config.camera_size
            for tick, frame in enumerate(labels["frames"][:-1]):
                if frame["observation_index"] != tick:
                    raise ValueError("Affordance time index differs from the observation index")
                goals[tick] = frame["target_displacement_from_tool_base_m"] + frame["target_outward_base"]
                for view, camera in enumerate(cameras):
                    pt = frame["projections"][camera]
                    if pt["in_frame"] is True:
                        x, y = pt["uv_px"]
                        in_frame[tick, view] = True
                        uv[tick, view] = 2 * x / w - 1, 2 * y / h - 1
            labeled[:] = True
        ks = np.arange(ticks)[:, None] + np.arange(CAM_CHUNK)[None]
        task = np.full(ticks, objective(episode.spec.config.instruction), dtype=np.int64)
        accum.append((images, state, actions[np.minimum(ks, ticks - 1)], ks < ticks,
                      task, goals, uv, in_frame, labeled))
        print(archive.name, ticks, "labeled" if labeled.any() else "action-only", flush=True)
    return tuple(np.concatenate(arrays, axis=0) for arrays in zip(*accum, strict=True))


def train(args):
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    labeled, label_selection = selected_runs(args.labeled)
    unlabelled, old_selection = selected_runs(args.action_only) if args.action_only else ([], None)
    contract = dataset_contract(Episode(labeled[0][0]).spec)
    cameras = list(contract["camera_shapes"])
    size = tuple(contract["camera_shapes"][cameras[0]][:2])
    for archive, _, _ in unlabelled:
        old = dataset_contract(Episode(archive).spec)
        if list(old["camera_shapes"]) != cameras or any(
            old[key] != contract[key] for key in contract if key != "camera_shapes"
        ):
            raise ValueError("Action-only transfers require the same robot and camera names")
    validated = set(args.validation_layout)
    train_rows = [row for row in labeled + unlabelled if row[1]["layout"] not in validated]
    val_rows = [row for row in labeled + unlabelled if row[1]["layout"] in validated]
    if (not train_rows or not val_rows or not any(row[1]["layout"] in validated for row in labeled)
            or not any(row[1]["layout"] not in validated for row in labeled)):
        raise ValueError("Use a layout holdout with labeled cases on both sides")
    args.output.mkdir(parents=True, exist_ok=False)
    fit, validation = records(train_rows, cameras, size), records(val_rows, cameras, size)
    qmean, qstd = fit[1].mean(0), np.maximum(fit[1].std(0), 0.02)
    amean, astd = fit[2][:, 0].mean(0), np.maximum(fit[2][:, 0].std(0), 0.07)

    def tensors(rows):
        images, q, action, pad, goal, geometry, uv, seen, labeled = rows
        return tuple(torch.from_numpy(x).to(device) for x in (
            images, np.clip((q - qmean) / qstd, -7, 7), (action - amean) / astd,
            pad, goal, geometry, uv, seen, labeled
        ))

    a, b = tensors(fit), tensors(validation)
    model = ViewContactPolicy(len(qmean), len(amean), len(cameras)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=0.003)
    count = len(a[0])

    def losses(values, augment=False):
        images, q, target_action, valid, goal, target_contact, target_uv, in_frame, noted = values
        image = images.float() / 255
        if augment:
            shape = (*image.shape[:2], 1, 1, 1)
            image = (image * (0.86 + 0.28 * torch.rand(shape, device=device))
                     + (torch.rand(shape, device=device) - 0.5) * 0.13).clamp(0, 1)
        action, contact, uv, visible = model.predict(image, q, goal)
        action_loss = (nn.functional.smooth_l1_loss(action, target_action, reduction="none").mean(-1)
                       * valid).sum() / valid.sum().clamp_min(1)
        geom = ((contact - target_contact).square().mean(-1) * noted).sum() / noted.sum().clamp_min(1)
        offset = ((uv - target_uv).square().mean(-1) * in_frame).sum() / in_frame.sum().clamp_min(1)
        frustum = (nn.functional.binary_cross_entropy_with_logits(
            visible, in_frame.float(), reduction="none"
        ) * noted[:, None]).sum() / (noted.sum() * len(cameras)).clamp_min(1)
        return action_loss, geom, offset, frustum

    best, best_step = float("inf"), 0
    with (args.output / "metrics.jsonl").open("x", buffering=1) as stream:
        for step in range(1, args.steps + 1):
            indices = torch.randint(count, (args.batch,), device=device)
            optimizer.zero_grad(set_to_none=True)
            pieces = losses(tuple(v[indices] for v in a), augment=True)
            loss = pieces[0] + args.aux_weight * (pieces[1] + pieces[2] + 0.3 * pieces[3])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2)
            optimizer.step()
            if step == 1 or step % 100 == 0 or step == args.steps:
                model.eval()
                with torch.inference_mode():
                    measured = np.zeros(4)
                    for start in range(0, len(b[0]), args.batch):
                        end = min(start + args.batch, len(b[0]))
                        measured += (end - start) * np.array([float(x) for x in losses(tuple(v[start:end] for v in b))])
                    measured /= len(b[0])
                model.train()
                row = {"step": step, "action": float(measured[0]), "geometry": float(measured[1]),
                       "reprojection": float(measured[2]), "in_frame": float(measured[3])}
                print(json.dumps(row), file=stream)
                print(row, flush=True)
                if row["action"] < best:
                    best, best_step = row["action"], step
                    save_file({key: val.detach().cpu().contiguous() for key, val in model.state_dict().items()},
                              str(args.output / "model.safetensors"))
    write_json(args.output / "checkpoint.json", {
        "schema": SCHEMA, "contract": contract, "cameras": cameras,
        "params": sum(p.numel() for p in model.parameters()), "states": len(qmean), "actions": len(amean),
        "chunk": CAM_CHUNK, "weights_sha256": sha256(args.output / "model.safetensors"),
        "source_sha256": sha256(Path(__file__)), "aux_weight": args.aux_weight,
        "seed": args.seed, "best_step": best_step, "best_validation_loss": best,
        "fit_frames": count, "validation_frames": len(b[0]), "validation_layouts": args.validation_layout,
        "qmean": qmean.tolist(), "qstd": qstd.tolist(), "amean": amean.tolist(), "astd": astd.tolist(),
        "fit_archive_sha256": [row[1]["sha256"] for row in train_rows],
        "validation_archive_sha256": [row[1]["sha256"] for row in val_rows],
        "data": {"contact_labeled": label_selection, "action_only": old_selection},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("train")
    fit.add_argument("--labeled", type=Path, nargs="+", required=True)
    fit.add_argument("--action-only", type=Path, nargs="*")
    fit.add_argument("--output", type=Path, required=True)
    fit.add_argument("--validation-layout", type=int, action="append", required=True)
    fit.add_argument("--steps", type=int, default=1250)
    fit.add_argument("--batch", type=int, default=64)
    fit.add_argument("--seed", type=int, default=223)
    fit.add_argument("--device", default="cuda")
    fit.add_argument("--aux-weight", type=float, default=0.30)
    run = commands.add_parser("serve")
    run.add_argument("--checkpoint", type=Path, required=True)
    run.add_argument("--replan", choices=(1, 2, 3, 4, 8), type=int, default=3)
    args = parser.parse_args()
    if args.command == "train":
        train(args)
    else:
        serve(args, schema=SCHEMA, factory=ViewContactPolicy)


if __name__ == "__main__":
    main()
