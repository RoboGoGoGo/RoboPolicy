"""Coarse mug approach using public stereo and a frozen tool-frame calibration."""

import json

import numpy as np
import torch
from kitchen_stereo_servo import camera_from_native, vision_image
from kitchen_vision_detector import SEMANTIC_SCHEMA, SemanticButtonDetector, pixel_from_heat
from safetensors.torch import load_file
from scipy.spatial.transform import Rotation

from robopolicy.artifacts import sha256
from robopolicy.view_geometry import triangulate

TASK = "RoboScenarioPlaceMugOnPrepStation"


class MugVisualAcquire:
    """Stop above the estimated handle, then leave actual grasping to the actor."""

    target_task = TASK

    def __init__(self, detector, calibration, contract):
        receipt = json.loads((detector / "detector.json").read_text())
        profile = json.loads(calibration.read_text())
        weights = detector / "model.safetensors"
        if (receipt["schema"] != SEMANTIC_SCHEMA or receipt["target_task"] != self.target_task
                or sha256(weights) != receipt["weights_sha256"]
                or profile["schema"] != "roboscenario-proprio-tool-frame-v1" or profile["contract"] != contract):
            raise ValueError("Native stereo acquisition requires a verified task detector and tool calibration")
        self.net = SemanticButtonDetector()
        self.net.load_state_dict(load_file(str(weights)))
        self.net.eval()
        self.sha = receipt["weights_sha256"]
        self.size = receipt["image_size"]
        self.names = ("robot0_agentview_left", "robot0_agentview_right")
        self.cameras = [camera_from_native(receipt["camera_profile"][name], self.size) for name in self.names]
        self.origin = np.asarray(profile["origin_bias_m"])
        self.matrix = np.asarray(profile["controller_from_base"])
        self.tool_xyz = slice(*profile["state_slices"]["tool_xyz"])
        self.tool_quat = slice(*profile["state_slices"]["tool_q"])
        self.arm = slice(*profile["action_slices"]["right"])
        self.gripper = slice(*profile["action_slices"]["right_gripper"])
        self.controls = len(contract["action_names"])
        self.reset()

    def reset(self):
        self.ticks = 0
        self.target = None
        self.complete = False
        self.used = 0

    def action(self, public, state):
        if self.complete:
            return None
        self.ticks += 1
        if self.ticks > 55:
            self.complete = True
            return None
        if self.ticks == 1 or self.ticks % 4 == 0:
            batch = np.stack([vision_image(public[name], self.size) for name in self.names])
            rgb = torch.from_numpy(batch).permute(0, 3, 1, 2).float() / 255.0
            with torch.inference_mode():
                heat, logits, _ = self.net(rgb)
                pixels = pixel_from_heat(heat, self.size).numpy()
                ps = logits.sigmoid().numpy()
            fused = None
            if min(ps) >= 0.5:
                fused = triangulate(
                    list(zip(self.cameras, pixels, map(float, ps), strict=True)),
                    max_pixel_error=10, max_ray_error=0.06,
                )
            if fused is not None:
                point = fused.point
                if 0.12 <= point[0] <= 1.10 and abs(point[1]) <= 0.65 and 0.42 <= point[2] <= 1.24:
                    if self.target is None:
                        self.target = point
                    elif np.linalg.norm(point - self.target) <= 0.13:
                        self.target = 0.72 * self.target + 0.28 * point
        if self.target is None:
            # Do not take over later after the learner may have moved its base.
            self.complete = True
            return None
        tool = self.matrix @ state[self.tool_xyz] + self.origin
        goal = self.target + [0., 0., 0.125]
        delta = goal - tool
        if np.linalg.norm(delta) <= 0.045:
            self.complete = True
            return None
        action = np.zeros(self.controls)
        action[self.arm] = np.r_[np.clip(delta * 7.0, -0.52, 0.52), 0., 0., 0.]
        action[self.gripper] = -1.0
        action[-1] = -1.
        self.used += 1
        return action.tolist()


class MugGuidedGrasp(MugVisualAcquire):
    """Use calibrated public vision and wrist orientation to attempt a real grasp."""

    def reset(self):
        super().reset()
        self.stage, self.age = "locate", 0
        self.orientation = None

    def observe_pair(self, public):
        images = np.stack([vision_image(public[name], self.size) for name in self.names])
        rgb = torch.from_numpy(images).permute(0, 3, 1, 2).float()/255.
        with torch.inference_mode():
            heat, logits, depth, masks = self.net.with_mask(rgb)
            pixels = pixel_from_heat(heat, self.size).numpy()
            certainty = logits.sigmoid().numpy()
            centers = []
            for mask in masks.sigmoid().numpy():
                rows, cols = np.where(mask >= .5)
                if not len(rows) >= 9:
                    return None
                weight = mask[rows, cols]
                centers.append(np.r_[np.average(cols+.5, weights=weight)*self.size/mask.shape[1],
                                     np.average(rows+.5, weights=weight)*self.size/mask.shape[0]])
        if min(certainty) < .5:
            return None
        pair = list(zip(self.cameras, pixels, map(float, certainty), strict=True))
        fused = triangulate(pair, max_pixel_error=10, max_ray_error=.06)
        body = triangulate(list(zip(self.cameras, centers, map(float, certainty), strict=True)),
                           max_pixel_error=12, max_ray_error=.075)
        if fused is None or body is None:
            return None
        camera_z = [(camera.rotation.T @ (fused.point-camera.origin))[2] for camera in self.cameras]
        if np.max(np.abs(np.asarray(camera_z)-depth.numpy())) > .145:
            return None
        forward = fused.point-body.point
        forward[2] = 0.
        length = np.linalg.norm(forward)
        x, y, z = fused.point
        if not (.020 <= length <= .125 and .12 <= x <= 1.0 and abs(y) <= .60 and .42 <= z <= 1.19):
            return None
        return fused.point.copy(), forward/length

    def wrist_action(self, tool, tool_rotation, goal, grip):
        rotation_error = Rotation.from_matrix(self.orientation @ tool_rotation.T).as_rotvec()
        action = np.zeros(self.controls)
        action[self.arm] = np.r_[np.clip((goal-tool)*8.5, -.48, .48), np.clip(rotation_error*1.4, -.46, .46)]
        action[self.gripper] = grip
        action[-1] = -1.
        self.used += 1
        return action.tolist()

    def action(self, public, state):
        if self.complete:
            return None
        self.ticks += 1
        self.age += 1
        tool = self.matrix @ state[self.tool_xyz] + self.origin
        tool_rotation = self.matrix @ Rotation.from_quat(state[self.tool_quat]).as_matrix()
        if self.stage == "locate":
            pair = self.observe_pair(public)
            if pair is None:
                self.complete = True
                return None
            self.target, outward = pair
            if tool_rotation[:, 0] @ outward < 0:
                outward = -outward
            down = np.asarray([0., 0., -1.])
            self.orientation = np.column_stack((outward, np.cross(down, outward), down))
            self.stage, self.age = "align", 0
        if self.stage == "align":
            if self.age > 0 and self.age % 6 == 0:
                pair = self.observe_pair(public)
                if pair is not None and np.linalg.norm(pair[0]-self.target) <= .04:
                    self.target = .75*self.target + .25*pair[0]
            above = self.target+[0., 0., .10]
            angle = Rotation.from_matrix(self.orientation @ tool_rotation.T).magnitude()
            if np.linalg.norm(above-tool) <= .036 and angle <= .45:
                self.stage, self.age = "descend", 0
            elif self.age >= 58:
                self.complete = True
                return None
            else:
                return self.wrist_action(tool, tool_rotation, above, -1.)
        if self.stage == "descend":
            pinch = self.target+[0., 0., .004]
            if np.linalg.norm(pinch-tool) <= .019:
                self.stage, self.age = "pinch", 0
            elif self.age >= 42:
                self.complete = True
                return None
            else:
                return self.wrist_action(tool, tool_rotation, pinch, -1.)
        if self.stage == "pinch":
            if self.age >= 20:
                self.stage, self.age = "lift", 0
            else:
                return self.wrist_action(tool, tool_rotation, self.target+[0., 0., .004], 1.)
        if self.stage == "lift":
            goal = self.target+[0., 0., .15]
            if np.linalg.norm(goal-tool) <= .04 or self.age >= 48:
                self.complete = True
                return None
            return self.wrist_action(tool, tool_rotation, goal, 1.)
        return None
