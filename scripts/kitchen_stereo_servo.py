"""Infer an actionable contact point from independently calibrated native views."""

import argparse
import base64
import io
import json
import sys
from pathlib import Path

import numpy as np
import torch
from kitchen_bc import objective
from kitchen_contact_bc import SCHEMA as POLICY_SCHEMA
from kitchen_contact_bc import ViewContactPolicy
from kitchen_contact_servo import PressServo
from kitchen_vision_detector import SCHEMA as DETECTOR_SCHEMA
from kitchen_vision_detector import (
    SEMANTIC_SCHEMA,
    ButtonDetector,
    SemanticButtonDetector,
    pixel_from_heat,
)
from PIL import Image
from robogogogo.workbench.contracts import EnvironmentSpec
from robogogogo.workbench.lerobot_export import dataset_contract
from safetensors.torch import load_file

from robopolicy.artifacts import sha256
from robopolicy.view_geometry import Camera, triangulate


def camera_from_native(camera, size):
    rotation = np.asarray(camera["rotation_camera_to_robot"]).reshape(3, 3) @ np.diag([1, -1, -1])
    focus = 0.5 * size / np.tan(np.deg2rad(camera["vertical_fov_deg"]) / 2)
    pinhole = np.array([[focus, 0, size / 2], [0, focus, size / 2], [0, 0, 1]])
    return Camera(pinhole, rotation, camera["position_robot_m"])


def vision_image(raw, size):
    if raw.shape[:2] != (size, size):
        raw = np.asarray(Image.fromarray(raw).resize((size, size), Image.Resampling.BILINEAR))
    return raw.copy()


def pixels(encoded):
    if encoded["encoding"] != "png":
        raise ValueError("Native policy protocol requires PNG frames")
    with Image.open(io.BytesIO(base64.b64decode(encoded["data"], validate=True))) as im:
        return np.array(im.convert("RGB"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("serve", choices=("serve",))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--proprio-calibration", type=Path, required=True)
    parser.add_argument("--detector", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    config = json.loads((args.checkpoint / "checkpoint.json").read_text())
    profile = json.loads(args.proprio_calibration.read_text())
    detected = json.loads((args.detector / "detector.json").read_text())
    policy_weights = args.checkpoint / "model.safetensors"
    detector_weights = args.detector / "model.safetensors"
    if (config["schema"] != POLICY_SCHEMA or profile["schema"] != "roboscenario-proprio-tool-frame-v1"
            or config["contract"] != profile["contract"] or detected["schema"] not in (DETECTOR_SCHEMA, SEMANTIC_SCHEMA)
            or detected.get("target_task", "TurnOnMicrowave") != "TurnOnMicrowave"
            or sha256(detector_weights) != detected["weights_sha256"]
            or sha256(policy_weights) != config["weights_sha256"]):
        raise ValueError("Detector, policy or telemetry calibration receipt changed")
    detector = (SemanticButtonDetector if detected["schema"] == SEMANTIC_SCHEMA else ButtonDetector)()
    detector.load_state_dict(load_file(str(detector_weights)))
    detector.eval()
    camera_profile = detected["camera_profile"]
    cams = tuple(camera_profile)
    policy = ViewContactPolicy(config["states"], config["actions"], len(config["cameras"]), config["chunk"])
    policy.load_state_dict(load_file(str(policy_weights)))
    policy.eval()
    qmean, qstd, amean, astd = (torch.tensor(config[k]) for k in ("qmean", "qstd", "amean", "astd"))
    low, high = (np.array(config["contract"][key]) for key in ("action_low", "action_high"))
    network_size = config["contract"]["camera_shapes"][config["cameras"][0]][0]
    image_size = detected["image_size"]
    calibration = [camera_from_native(camera_profile[name], image_size) for name in cams]
    controller = None
    cache = None
    for line in sys.stdin:
        req = {}
        try:
            req = json.loads(line)
            if req["type"] == "reset":
                spec = EnvironmentSpec.from_dict(req["environment"])
                contract = dataset_contract(spec)
                if (any(contract[k] != config["contract"][k] for k in contract if k != "camera_shapes")
                        or set(contract["camera_shapes"]) != set(config["cameras"])
                        or spec.config.kwargs.get("randomize_cameras")
                        or objective(spec.config.instruction) != 0):
                    raise ValueError("Stereo press requires the calibrated native camera and robot contract")
                controller = PressServo(profile)
                cache = None
                answer = {"ready": True, "metadata": {"weights_sha256": config["weights_sha256"],
                          "detector_sha256": detected["weights_sha256"], "uses_instruction": True,
                          "uses_privileged_state": False, "servo": "stereo-contact-v1"}}
            elif req["type"] == "observation" and controller is not None:
                public = {name: pixels(req["images"][name]) for name in config["cameras"]}
                frames = torch.from_numpy(np.stack([vision_image(public[name], image_size) for name in cams]))
                frames = frames.permute(0, 3, 1, 2).float() / 255.0
                views = torch.from_numpy(np.stack([vision_image(public[name], network_size) for name in config["cameras"]]))
                views = views.permute(0, 3, 1, 2).float()[None] / 255.0
                state = np.array(req["state"], dtype=np.float32)
                proprio = ((torch.from_numpy(state) - qmean) / qstd).clamp(-7, 7)[None]
                with torch.inference_mode():
                    heat, presence, depth = detector(frames)
                    uv = pixel_from_heat(heat, image_size).numpy()
                    probs, depth = presence.sigmoid().numpy(), depth.numpy()
                    u, geometry, _, _ = policy.predict(views, proprio, torch.tensor([0]))
                    fallback = (u[0, 0] * astd + amean).numpy()
                    estimate = geometry[0].numpy().copy()
                points = [(camera, uv[i], float(probs[i])) for i, camera in enumerate(calibration)]
                fusion = triangulate(points, max_pixel_error=10, max_ray_error=0.06) if min(probs) >= 0.55 else None
                selected = fusion.point if fusion else None
                gap = fusion.ray_disagreement_metres if fusion else None
                mode = "stereo" if selected is not None else "regression"
                best = int(np.argmax(probs))
                if selected is None and probs[best] >= 0.65:
                    camera = calibration[best]
                    ray = camera.ray(uv[best])
                    axial = max(float(camera.rotation[:, 2] @ ray), 0.1)
                    selected = camera.origin + ray * np.clip(depth[best], 0.2, 2.3) / axial
                    mode = "single-view"
                if selected is not None and not (0.05 < selected[0] < 1.2 and abs(selected[1]) < 0.9
                                                 and 0.30 < selected[2] < 1.30):
                    selected, mode = None, "regression"
                if selected is not None:
                    if cache is None:
                        cache = selected
                    elif np.linalg.norm(selected - cache) < 0.23:
                        alpha = 0.20 if mode == "stereo" else 0.07
                        cache = alpha * selected + (1 - alpha) * cache
                if cache is not None:
                    span = slice(*profile["state_slices"]["tool_xyz"])
                    tool = controller.matrix @ state[span] + controller.bias
                    estimate[:3] = cache - tool
                command, diagnostic = controller.action(state, estimate, fallback)
                if controller.ticks % 25 == 0:
                    record = {"tick": controller.ticks, "mode": mode, "ray_gap_m": gap,
                              "confidence": probs.tolist(), "pixel_px": uv.tolist(), **diagnostic}
                    print(json.dumps(record, allow_nan=False), file=sys.stderr, flush=True)
                answer = {"action": np.clip(command, low, high).tolist()}
            else:
                raise ValueError("Reset the checkpoint before control")
        except Exception as error:
            answer = {"error": f"{type(error).__name__}: {error}"}
        print(json.dumps({"id": req.get("id"), **answer}, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
