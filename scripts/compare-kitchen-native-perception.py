"""Verify identical held-out native renders and compare pixel and stereo errors."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from kitchen_stereo_servo import camera_from_native
from kitchen_vision_detector import SEMANTIC_SCHEMA, SemanticButtonDetector, pixel_from_heat
from kitchen_records import digest
from safetensors.torch import load_file

from robopolicy.artifacts import sha256, write_json
from robopolicy.view_geometry import triangulate

NATIVE_SENSOR_NAMES = ("robot0_agentview_left", "robot0_agentview_right")


def load_arm(root):
    detector_root, dataset_root = root / "detector", root / "vision"
    detector = json.loads((detector_root / "detector.json").read_text())
    manifest = json.loads((dataset_root / "summary.json").read_text())
    plan = json.loads((dataset_root / "plan.json").read_text())
    if (detector["schema"] != SEMANTIC_SCHEMA or digest(plan) != manifest["plan_sha256"]
            or sha256(detector_root / "model.safetensors") != detector["weights_sha256"]
            or detector["image_size"] != manifest["size"]
            or detector["target_task"] != manifest["target_task"]):
        raise ValueError("Inconsistent detector or native image dataset")
    model = SemanticButtonDetector()
    model.load_state_dict(load_file(str(detector_root / "model.safetensors")))
    cases = {}
    for row in manifest["episodes"]:
        if row["split"] != "evaluation":
            continue
        key = row["group"], row["seed"]
        if key in cases:
            raise ValueError(f"Duplicated evaluation group and seed {key}")
        path = (dataset_root / row["archive"]).resolve()
        if not path.is_relative_to(dataset_root.resolve()) or sha256(path) != row["sha256"]:
            raise ValueError(f"Changed native packet {path.name}")
        with np.load(path, allow_pickle=False) as source:
            idx = np.flatnonzero(source["camera_mode"] == 0)
            idx = idx[np.argsort(source["camera_index"][idx])]
            if source["camera_index"][idx].tolist() != [0, 1]:
                raise ValueError("Each native comparison case needs both untouched cameras")
            cases[key] = {field: source[field][idx] for field in (
                "rgb", "uv_px", "ray_visible", "camera_in_robot_frame", "camera_vertical_fov")}
            cases[key]["target_xyz_base_m"] = source["target_xyz_base_m"]
    return detector, model.eval(), cases


def evaluate(model, detector, packet):
    images = torch.from_numpy(packet["rgb"]).permute(0, 3, 1, 2).float() / 255.0
    with torch.inference_mode():
        heat, presence, _ = model(images)
        pixels = pixel_from_heat(heat, detector["image_size"]).numpy()
        certainty = presence.sigmoid().numpy()
    camera = [camera_from_native(detector["camera_profile"][name], detector["image_size"])
              for name in NATIVE_SENSOR_NAMES]
    points = [(c, uv, float(score)) for c, uv, score in zip(camera, pixels, certainty, strict=True)]
    fusion = triangulate(points, max_pixel_error=10, max_ray_error=0.06) if min(certainty) >= 0.5 else None
    errors = np.linalg.norm(pixels - packet["uv_px"], axis=1)
    return {
        "visible_pixel_errors": errors[packet["ray_visible"]].tolist(),
        "certainty": certainty.tolist(),
        "stereo_error_m": (float(np.linalg.norm(fusion.point - packet["target_xyz_base_m"]))
                           if fusion is not None else None),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("control", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    baseline, model_a, a = load_arm(args.control)
    candidate, model_b, b = load_arm(args.candidate)
    if not a or a.keys() != b.keys() or (
        baseline["target_task"], baseline["camera_profile"], baseline["image_size"]
    ) != (candidate["target_task"], candidate["camera_profile"], candidate["image_size"]):
        raise ValueError("The native cases, camera calibration, or target changed")
    rows = []
    for key in sorted(a):
        if any(not np.array_equal(a[key][field], b[key][field], equal_nan=True) for field in a[key]):
            raise ValueError(f"Native pixels or physical labels changed for {key}")
        group, seed = key
        rows.append({"group": group, "seed": seed, "control": evaluate(model_a, baseline, a[key]),
                     "candidate": evaluate(model_b, candidate, b[key])})
    summary = {}
    for label in ("control", "candidate"):
        pixels = [error for row in rows for error in row[label]["visible_pixel_errors"]]
        stereo = [row[label]["stereo_error_m"] for row in rows if row[label]["stereo_error_m"] is not None]
        summary[label] = {"visible_views": len(pixels), "pixel_median": float(np.median(pixels)) if pixels else None,
                          "stereo_estimates": len(stereo),
                          "stereo_median_m": float(np.median(stereo)) if stereo else None}
    write_json(args.output, {"scope": "Matched untouched camera images and native labels, not robot control",
                             "matched_cases": len(rows), **summary, "rows": rows})


if __name__ == "__main__":
    main()
