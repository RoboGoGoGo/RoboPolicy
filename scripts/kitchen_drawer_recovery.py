"""A bounded visual recentering stage before the unchanged drawer action policy."""

import json
import sys

import numpy as np
import torch
from kitchen_vision_detector import SEMANTIC_SCHEMA, SemanticButtonDetector, pixel_from_heat
from PIL import Image
from safetensors.torch import load_file

from robopolicy.artifacts import sha256
from robopolicy.view_geometry import Camera, triangulate

TASK = "RoboScenarioClosePrepStationDrawer"


class DrawerRecovery:
    def __init__(self, directory, contract):
        model = json.loads((directory / "detector.json").read_text())
        weights = directory / "model.safetensors"
        if (model["schema"] != SEMANTIC_SCHEMA or model["target_task"] != TASK
                or sha256(weights) != model["weights_sha256"]):
            raise ValueError("Drawer detector identity or weights mismatch")
        if (contract["robots"] != ["PandaOmron"] or contract["backend"] != "robocasa"
                or len(contract["action_names"]) != 12):
            raise ValueError("Drawer visual recovery needs the verified mobile PandaOmron action ordering")
        optics = {key: contract[key] for key in ("camera_rig", "camera_vertical_fov_deg")
                  if key in contract}
        if model.get("camera_contract", {}) != optics:
            raise ValueError("Drawer detector uses different camera optics")
        self.sha = model["weights_sha256"]
        self.size = model["image_size"]
        self.net = SemanticButtonDetector()
        self.net.load_state_dict(load_file(str(weights)))
        self.net.eval()
        self.cameras = {
            name: self.camera(calibration) for name, calibration in model["camera_profile"].items()
        }
        if len(self.cameras) != 2 or not self.cameras.keys() <= contract["camera_shapes"].keys():
            raise ValueError("Drawer visual recovery needs both rigid calibrated RGB views")
        self.reset()

    def camera(self, calibration):
        tilt = np.asarray(calibration["rotation_camera_to_robot"]).reshape(3, 3) @ np.diag([1, -1, -1])
        center = self.size / 2
        focal = center / np.tan(np.deg2rad(calibration["vertical_fov_deg"]) / 2)
        intrinsics = [[focal, 0, center], [0, focal, center], [0, 0, 1]]
        return Camera(intrinsics, tilt, calibration["position_robot_m"])

    def reset(self):
        self.done = False
        self.ticks = self.ready = 0
        self.translation = np.zeros(2)

    def action(self, public_frames):
        if self.done:
            return None
        self.ticks += 1
        if self.ticks > 65:
            self.done = True
            return None
        point, scores, mode = None, None, None
        if (self.ticks - 1) % 4 == 0:
            frames = np.stack([
                np.asarray(Image.fromarray(public_frames[name]).resize(
                    (self.size, self.size), Image.Resampling.BILINEAR
                )) for name in self.cameras
            ])
            frames = torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255
            with torch.inference_mode():
                heat, probability, depth = self.net(frames)
                uv = pixel_from_heat(heat, self.size).numpy()
                scores = probability.sigmoid().numpy()
            if scores.min() >= 0.57:
                rays = [(camera, uv[i], float(scores[i]))
                        for i, camera in enumerate(self.cameras.values())]
                estimate = triangulate(rays, max_pixel_error=9, max_ray_error=0.055)
                if estimate is not None:
                    point, mode = estimate.point, "stereo"
            if point is None and scores.max() >= 0.68:
                index = int(scores.argmax())
                camera = tuple(self.cameras.values())[index]
                ray = camera.ray(uv[index])
                axial = float(ray @ camera.rotation[:, 2])
                if axial > 0.2:
                    point = camera.origin + ray * float(depth[index].clamp(0.2, 2.4)) / axial
                    mode = "mono"
            if point is not None and (
                abs(point[0]) > 0.36 or not 0.17 < abs(point[1]) < 0.9 or not -0.15 < point[2] < 0.27
            ):
                point, mode = None, None
            if point is not None:
                # Successful teacher starts put the handle to either side of this PandaOmron.
                # Preserve the side and camera orientation while restoring the measured reach.
                residual = point[:2] - np.array([0.0, np.copysign(0.42, point[1])])
                self.ready = self.ready + 1 if np.linalg.norm(residual) <= 0.085 else 0
                self.translation = np.clip(residual * (1.6 if mode == "stereo" else 0.85), -0.26, 0.26)
            else:
                self.ready = 0
                self.translation[:] = 0.0
                if self.ticks >= 9:
                    self.done = True
                    return None
            if self.ticks <= 5 or self.ticks % 24 == 1 or self.ready >= 2:
                print(json.dumps({
                    "tick": self.ticks, "point_m": None if point is None else point.tolist(),
                    "confidence": scores.tolist(), "base_translation": self.translation.tolist(),
                    "mode": mode, "ready": self.ready,
                }), file=sys.stderr, flush=True)
            if self.ready >= 2:
                self.done = True
                return None
        command = np.zeros(12, dtype=np.float32)
        command[7:9] = self.translation
        command[10:] = [1.0, 1.0]
        return command.tolist()
