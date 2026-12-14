"""Train the first car skill and export its exact actor for simulation or a car bridge."""

import argparse
import json
from pathlib import Path

import numpy as np

from .artifacts import read_json, sha256, write_json


def export(artifact, output):
    from robogogogo.workbench.car import ACTION_NAMES, STATE_NAMES
    from robogogogo.workbench.car_policy import SCHEMA, CarPolicy
    from robogogogo.workbench.sac_policy import SACActor
    from robogogogo_sdk.online import fingerprint
    from safetensors.numpy import load_file

    from .online import checkpoint_folder

    folder = checkpoint_folder(Path(artifact))
    # Verify the receipt and every inference file before reading the weights.
    actor = SACActor(folder)
    definition = actor.definition
    if definition["task_config"]["backend"] != "car" or actor.normalization != {"enabled": False}:
        raise ValueError("Choose an unnormalized car SAC checkpoint")
    weights = load_file(folder / "model.safetensors")
    architecture = read_json(folder / "actor.json")["net_arch"]
    names = [f"latent_pi.{2 * i}" for i in range(len(architecture))] + ["mu"]
    value = {
        "schema": SCHEMA,
        "state_names": list(STATE_NAMES),
        "action_names": list(ACTION_NAMES),
        "stop_distance_m": definition["task_config"]["kwargs"]["stop_distance_m"],
        "normalization": actor.normalization,
        "checkpoint_sha256": actor.weight_sha256,
        "checkpoint_receipt_sha256": sha256(folder / "checkpoint.json"),
        "training_steps": read_json(folder / "checkpoint.json")["steps"],
        "layers": [
            {"weight": weights[name + ".weight"].tolist(), "bias": weights[name + ".bias"].tolist()}
            for name in names
        ],
        "training_backend_version": definition["environment_spec"]["backend_version"],
        "training_task_metadata": definition["environment_spec"].get("task_metadata", {}),
        "scope": "Camera-derived target features; the recorded simulation backend is qualified separately from physical hardware",
    }
    value["policy_sha256"] = fingerprint(value)
    portable = CarPolicy(value)
    rng = np.random.default_rng(819)
    probes = np.column_stack([np.ones(100), rng.uniform(-0.7, 0.7, 100), rng.uniform(0.3, 3, 100)])
    for probe in probes:
        np.testing.assert_allclose(
            portable.predict(probe), actor.predict(probe.astype(np.float32)), atol=1e-6
        )
    output = Path(output)
    if output.exists():
        raise ValueError("Use a fresh car-policy output file")
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, value)
    return {
        "policy": str(output),
        "policy_sha256": value["policy_sha256"],
        "checkpoint_sha256": actor.weight_sha256,
        "parity_probes": len(probes),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="operation", required=True)
    p = sub.add_parser("train")
    p.add_argument("--output", required=True)
    p.add_argument("--steps", type=int, default=12000)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--stop-distance", type=float, default=0.45)
    p = sub.add_parser("export")
    p.add_argument("--artifact", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--toy-output", help="Also export the lightweight voice/camera toy runtime")
    args = parser.parse_args()
    if args.operation == "export":
        result = export(args.artifact, args.output)
    else:
        from robogogogo.workbench.car import task_config
        from robogogogo_sdk.online import training_request

        from .online import train

        request = training_request(
            task_config(args.stop_distance).to_dict(),
            steps=args.steps,
            seed=args.seed,
            workers=1,
            net_arch=[64, 64],
            batch_size=128,
            buffer_size=20000,
            learning_starts=300,
            checkpoint_every=3000,
            eval_every=3000,
            eval_seeds=list(range(200000, 200010)),
            normalize=False,
        )
        result = train(request, args.output)
        result["car_policy"] = export(args.output, Path(args.output) / "car-policy.json")
    if args.operation == "export" and args.toy_output:
        from robogogogo.workbench.toy_bundle import export as toy_bundle

        result["toy_bundle"] = toy_bundle(args.output, args.toy_output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
