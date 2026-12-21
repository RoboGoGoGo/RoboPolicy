"""Close the microwave press loop around predicted contact and measured tool pose."""

import argparse
import base64
import io
import json
import sys
from pathlib import Path

import numpy as np
import torch
from kitchen_bc import objective
from kitchen_contact_bc import SCHEMA, ViewContactPolicy
from PIL import Image
from robogogogo.workbench.contracts import EnvironmentSpec
from robogogogo.workbench.lerobot_export import dataset_contract
from safetensors.torch import load_file
from scipy.spatial.transform import Rotation

from robopolicy.artifacts import sha256


class PressServo:
    """Use only model-predicted geometry and calibrated robot telemetry."""

    def __init__(self, profile):
        self.profile = profile
        self.matrix = np.array(profile["controller_from_base"])
        self.bias = np.array(profile["origin_bias_m"])
        self.stage, self.age, self.retry = "approach", 0, 0
        self.target_base = None
        self.lateral_sign = None
        self.ticks = 0

    def action(self, state, predicted, fallback):
        self.ticks += 1
        begin, end = self.profile["state_slices"]["tool_xyz"]
        tool = self.matrix @ state[begin:end] + self.bias
        begin, end = self.profile["state_slices"]["tool_q"]
        ori = self.matrix @ Rotation.from_quat(state[begin:end]).as_matrix()
        displacement, axis = predicted[:3], predicted[3:].copy()
        axis[2] = 0.0
        if np.linalg.norm(displacement) > 1.4 or np.linalg.norm(axis) < 0.35:
            return fallback, {"stage": "bounded_model_fallback"}
        axis /= np.linalg.norm(axis)
        sensed = tool + displacement
        if self.target_base is None:
            self.target_base = sensed.copy()
            self.forward = axis.copy()
        else:
            gain = 0.12 if self.stage == "approach" else 0.06
            self.target_base = (1.0 - gain) * self.target_base + gain * sensed
            self.forward += 0.08 * (axis - self.forward)
            self.forward /= np.linalg.norm(self.forward)
        outward = self.forward
        lateral = np.cross([0.0, 0.0, 1.0], outward)
        if self.lateral_sign is None:
            self.lateral_sign = 1.0 if lateral @ ori[:, 0] >= 0 else -1.0
        lateral *= self.lateral_sign
        roll, side, height = ((0., 0., 0.), (np.pi / 2, 0., 0.), (-np.pi / 2, 0.012, 0.008),
                              (np.pi, -0.014, -0.008))[self.retry % 4]
        axes = np.column_stack((lateral, np.cross(-outward, lateral), -outward))
        desired = Rotation.from_rotvec(-outward * roll).as_matrix() @ axes
        dori = Rotation.from_matrix(desired @ ori.T).as_rotvec()
        press_point = self.target_base + lateral * side + [0.0, 0.0, height]
        approach_error = np.linalg.norm(press_point + outward * 0.16 - tool)
        self.age += 1
        if self.stage == "approach" and (
            (approach_error < 0.055 and np.linalg.norm(dori) < 0.65) or self.age > 76
        ):
            self.stage, self.age = "press", 0
        elif self.stage == "press" and self.age > 80:
            self.stage, self.age = "retract", 0
        elif self.stage == "retract" and self.age > 22:
            self.stage, self.age = "approach", 0
            self.retry += 1
        offset = (max(-0.043, 0.16 - 0.0042 * self.age) if self.stage == "press"
                  else 0.23 if self.stage == "retract" else 0.16)
        error = press_point + outward * offset - tool
        command = np.zeros_like(fallback)
        arm = self.profile["action_slices"]["right"]
        grip = self.profile["action_slices"]["right_gripper"]
        command[slice(*arm)] = np.r_[np.clip(error * 11.0, -0.65, 0.65), np.clip(dori * 1.7, -0.65, 0.65)]
        command[slice(*grip)] = 1.0
        command[-1] = -1.0
        return command, {"stage": self.stage, "retry": self.retry, "estimated_target_xyz_m": self.target_base.tolist(),
                         "estimated_outward": outward.tolist(), "approach_error_m": float(approach_error)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("serve", choices=("serve",))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--proprio-calibration", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    config = json.loads((args.checkpoint / "checkpoint.json").read_text())
    profile = json.loads(args.proprio_calibration.read_text())
    weights = args.checkpoint / "model.safetensors"
    if (config["schema"] != SCHEMA or profile["schema"] != "roboscenario-proprio-tool-frame-v1"
            or profile["contract"] != config["contract"] or sha256(weights) != config["weights_sha256"]):
        raise ValueError("Checkpoint, tool calibration, and physical contract do not agree")
    model = ViewContactPolicy(config["states"], config["actions"], len(config["cameras"]), config["chunk"])
    model.load_state_dict(load_file(str(weights)))
    model.eval()
    qmean, qstd, amean, astd = (torch.tensor(config[k]) for k in ("qmean", "qstd", "amean", "astd"))
    limits = (np.array(config["contract"]["action_low"]), np.array(config["contract"]["action_high"]))
    controller = None
    for line in sys.stdin:
        req = {}
        try:
            req = json.loads(line)
            if req["type"] == "reset":
                spec = EnvironmentSpec.from_dict(req["environment"])
                if dataset_contract(spec) != profile["contract"] or objective(spec.config.instruction) != 0:
                    raise ValueError("The current contact servo supports the qualified microwave tool contract")
                controller = PressServo(profile)
                answer = {"ready": True, "metadata": {"weights_sha256": config["weights_sha256"],
                          "uses_instruction": True, "uses_privileged_state": False,
                          "servo": "predicted-tool-contact-v1", "calibration_sha256": sha256(args.proprio_calibration)}}
            elif req["type"] == "observation" and controller is not None:
                frames = []
                for camera in config["cameras"]:
                    frame = req["images"][camera]
                    if frame["encoding"] != "png":
                        raise ValueError("Expected PNG observations")
                    with Image.open(io.BytesIO(base64.b64decode(frame["data"], validate=True))) as im:
                        frames.append(np.array(im.convert("RGB")))
                pixels = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).float()[None] / 255
                state = np.array(req["state"], dtype=np.float32)
                proprio = ((torch.from_numpy(state) - qmean) / qstd).clamp(-7, 7)[None]
                with torch.inference_mode():
                    predicted, geometry, _, _ = model.predict(pixels, proprio, torch.tensor([0]))
                    fallback = (predicted[0, 0] * astd + amean).numpy()
                action, diagnostics = controller.action(state, geometry[0].numpy(), fallback)
                if controller.ticks % 25 == 0:
                    print(json.dumps({"tick": controller.ticks, **diagnostics}), file=sys.stderr, flush=True)
                answer = {"action": np.clip(action, *limits).tolist(), "diagnostics": diagnostics}
            else:
                raise ValueError("Reset the model contract before control")
        except Exception as error:
            answer = {"error": f"{type(error).__name__}: {error}"}
        print(json.dumps({"id": req.get("id"), **answer}, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
