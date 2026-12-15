"""Fit and execute a goal-conditioned RGB trajectory policy for RoboScenario Panda."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np


def _centroid(mask):
    y, x = np.nonzero(mask)
    if len(x) < 6:
        raise ValueError("Required visual region is missing")
    return [x.mean() / mask.shape[1], y.mean() / mask.shape[0]]


def features(image, goal):
    """Locate the requested package and target using the initial RGB frame."""
    if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
        raise ValueError("Expected an RGB uint8 frame")
    r, g, b = image.astype(float).transpose(2, 0, 1)
    color, target = goal.split("-") if "-" in goal else ("red", goal)
    packages = {
        "red": (r > 150) & (r > 1.9 * g) & (b > g * 1.1) & (b > 45),
        "green": (g > 130) & (g > 2 * r) & (g > 1.8 * b),
    }
    targets = {
        "blue": (b > 160) & (b > 1.6 * g) & (b > 3 * r),
        "orange": (r > 170) & (r > 1.55 * g) & (g > 2 * b) & (g > 70),
    }
    if color not in packages or target not in targets:
        raise ValueError("Unknown package or destination")
    return np.array(_centroid(packages[color]) + _centroid(targets[target]))


def train(source, checkpoint):
    from roboscenario.panda_physics import audit, digest

    audit(source)
    manifest = source / "manifest.json"
    doc = json.loads(manifest.read_text())
    records = doc["episodes"]
    by_goal = {g: [] for g in doc["config"]["goals"]}
    x, y, used = [], [], []
    for key, meta in records.items():
        if meta["split"] != "train" or meta["control"] or meta["status"] != "success":
            continue
        with np.load(source / (key + ".npz"), allow_pickle=False) as d:
            goal = meta["goal"]
            actions = d["action"]
            by_goal[goal].append(actions)
            used.append(key)
            if goal != "still":
                x.append(features(d["rgb"][0], goal))
                y.append(actions.ravel())
    if not all(by_goal.values()) or len(x) < 6:
        raise ValueError(
            "Need successful training episodes for all commands and three or more layouts"
        )
    # Multi-output ridge regression maps the initial image and selected destination
    # to an entire Cartesian setpoint sequence. No teacher geometry enters the fit.
    x = np.stack(x)
    y = np.stack(y)
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    if np.min(scale) < 1e-5:
        raise ValueError("Insufficient image variation")
    z = (x - mean) / scale
    weights = np.linalg.solve(z.T @ z + 0.01 * np.eye(z.shape[1]), z.T @ (y - y.mean(axis=0)))
    payload = {
        "schema": "robopolicy.panda-transfer.v1",
        "manifest_sha256": digest(manifest),
        "instructions": doc["config"]["goals"],
        "training_episodes": used,
        "shape": list(actions.shape),
        "means": {g: np.mean(a, axis=0).tolist() for g, a in by_goal.items()},
        "center": mean.tolist(),
        "scale": scale.tolist(),
        "weights": weights.tolist(),
        "bias": y.mean(axis=0).tolist(),
    }
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=checkpoint.parent) as tmp:
        candidate = Path(tmp) / "checkpoint.json"
        candidate.write_text(json.dumps(payload, allow_nan=False))
        checkpoint.hardlink_to(candidate)
    return {"training_episodes": len(used), "checkpoint_sha256": digest(checkpoint)}


class Policy:
    def __init__(self, path):
        self.data = json.loads(Path(path).read_text())
        if self.data["schema"] != "robopolicy.panda-transfer.v1":
            raise ValueError("Unsupported checkpoint")

    def predict(self, image, instruction, *, baseline=False):
        choices = {text: key for key, text in self.data["instructions"].items()}
        if instruction not in choices:
            raise ValueError("Instruction outside the trained vocabulary")
        goal = choices[instruction]
        if baseline or goal == "still":
            action = np.array(self.data["means"][goal])
        else:
            x = (features(image, goal) - self.data["center"]) / self.data["scale"]
            action = (x @ self.data["weights"] + self.data["bias"]).reshape(self.data["shape"])
        if not np.isfinite(action).all():
            raise ValueError("Invalid prediction")
        return action


def _trial(env, cam, job):
    from roboscenario.panda_physics import digest, execute, measure, reset, start_hash

    policy, scene, text, expected, path, trial = job
    try:
        obs = reset(env, scene)
        cam.configure(scene)
        frame = cam.frame(obs)
        actions = policy.predict(frame, text, baseline=trial["policy"] == "mean")
        trace = execute(env, cam, actions)
        h = start_hash(trace)
        if h != expected or not np.array_equal(frame, trace["rgb"][0]):
            raise ValueError("Initial states differ")
        metrics = measure(trace, scene, trial["goal"], env.floor)
        np.savez_compressed(path, **trace)
        trial.update(
            status="success" if metrics["success"] else "failure",
            start=h,
            metrics=metrics,
            sha256=digest(path),
        )
    except Exception as exc:
        trial.update(status="error", error=f"{type(exc).__name__}: {exc}")
    return trial


def evaluate(source, checkpoint, output, *, workers=1):
    from roboscenario.panda_physics import atomic_json, audit, digest, rendered_trials

    if workers < 1:
        raise ValueError("Expected a positive worker count")
    audit(source)
    manifest = source / "manifest.json"
    policy = Policy(checkpoint)
    if policy.data["manifest_sha256"] != digest(manifest):
        raise ValueError("The checkpoint belongs to a different data revision")
    doc = json.loads(manifest.read_text())
    cfg = doc["config"]
    if "camera" not in cfg:
        raise ValueError(
            "Legacy camera recordings support audit and review. Collect a new native run for paired evaluation."
        )
    output.mkdir(parents=True, exist_ok=False)
    report = {
        "checkpoint_sha256": digest(checkpoint),
        "manifest_sha256": digest(manifest),
        "trials": [],
    }
    jobs = []
    for case in cfg["cases"]:
        if case["split"] != "test":
            continue
        for goal, text in cfg["goals"].items():
            key = f"{case['id']}-{goal}"
            expected = doc["episodes"][key]["start"]
            for version in ("mean", "rgb"):
                trial = {"case": case["id"], "goal": goal, "policy": version}
                jobs.append(
                    (policy, case["layout"], text, expected, output / f"{key}-{version}.npz", trial)
                )
    for trial in rendered_trials(
        _trial,
        jobs,
        cfg["size"],
        cfg.get("scene_revision", 1),
        workers,
        pad_model=cfg.get("pad_compliance"),
        substeps=cfg["substeps"],
        workcell=cfg.get("workcell"),
        rotation_method=cfg.get("rotation_method", "frozen"),
    ):
        report["trials"].append(trial)
        atomic_json(output / "report.json", report)
        key = "-".join(trial[k] for k in ("case", "goal", "policy"))
        print(key, trial["status"], trial.get("error", ""), flush=True)
    if any(t["status"] == "error" for t in report["trials"]):
        raise RuntimeError("Incomplete comparison, see report.json")
    report["summary"] = {
        version: sum(t["policy"] == version and t["status"] == "success" for t in report["trials"])
        for version in ("mean", "rgb")
    } | {"trials_each": len(report["trials"]) // 2}
    atomic_json(output / "report.json", report)
    return report["summary"]


def run(
    path,
    train_layouts,
    test_layouts,
    seed,
    size,
    resume,
    *,
    two_packages=False,
    compliant_pads=False,
    finite_pads=False,
    link_collisions=False,
    physics_hz=500,
    replay_workers=1,
    workers=1,
):
    """One run always includes a dynamics replay and an independent policy rollout."""
    from roboscenario.panda_physics import atomic_json, audit, collect, digest, plan

    if train_layouts < 3:
        raise ValueError("Use at least three training layouts")
    if min(workers, replay_workers) < 1:
        raise ValueError("Expected positive worker counts")
    if path.exists() and not resume:
        raise FileExistsError("Run directory already exists. Use --resume or a new path")
    dataset = path / "episodes"
    print("Collecting RGB and physics trajectories", flush=True)
    collect(
        dataset,
        plan(seed, train_layouts, test_layouts, revision=3 if two_packages else 2),
        size,
        resume=resume,
        workers=workers,
        compliant_pads=compliant_pads,
        finite_pads=finite_pads,
        link_collisions=link_collisions,
        physics_hz=physics_hz,
    )
    print(
        "Replaying controls and checking states, contacts, efforts and camera channels", flush=True
    )
    counts = audit(dataset, replay=True, workers=replay_workers)
    checkpoint = path / "policy.json"
    if not checkpoint.exists():
        print("Fitting policy on verified training successes", flush=True)
        train(dataset, checkpoint)
    model = Policy(checkpoint)
    report = {
        "collected": counts,
        "training_episodes": len(model.data["training_episodes"]),
        "checkpoint_sha256": digest(checkpoint),
    }
    evaluation = path / "evaluation"
    index = 0
    while evaluation.exists():
        index += 1
        evaluation = path / f"evaluation-{index}"
    print("Evaluating the baseline and RGB policy in fresh simulations", flush=True)
    report["results"] = evaluate(dataset, checkpoint, evaluation, workers=workers)
    report["evaluation"] = evaluation.name
    from .panda_review import build_review

    build_review(dataset, evaluation, evaluation / "review.html")
    print("Offline review saved to", evaluation / "review.html", flush=True)
    atomic_json(path / "summary.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("verify", help="Replay held-out policies and refine timestep")
    check.add_argument("path", type=Path)
    check.add_argument("--workers", type=int, default=1)
    check.add_argument("--factor", type=int, choices=(2, 4), default=2)
    viewer = commands.add_parser(
        "review", help="Export side-by-side HTML from a completed comparison"
    )
    viewer.add_argument("source", type=Path)
    viewer.add_argument("evaluation", type=Path)
    viewer.add_argument("output", type=Path)
    workflow = commands.add_parser("run", help="Collect and verify experience, fit and evaluate")
    workflow.add_argument("path", type=Path)
    workflow.add_argument("--train-layouts", type=int, default=8)
    workflow.add_argument("--test-layouts", type=int, default=3)
    workflow.add_argument("--seed", type=int, default=42)
    workflow.add_argument("--size", type=int, default=128, choices=(96, 128, 160, 224))
    workflow.add_argument("--resume", action="store_true")
    workflow.add_argument("--two-packages", action="store_true")
    workflow.add_argument("--link-collisions", action="store_true")
    pads = workflow.add_mutually_exclusive_group()
    pads.add_argument("--compliant-pads", action="store_true")
    pads.add_argument(
        "--finite-pads", action="store_true", help="Compliant contacts with 2 mm friction patches"
    )
    workflow.add_argument("--physics-hz", type=int, choices=(500, 1000, 2000), default=500)
    workflow.add_argument("--replay-workers", type=int, default=1)
    workflow.add_argument("--workers", type=int, default=1)
    for operation in ("train", "evaluate"):
        sub = commands.add_parser(operation)
        sub.add_argument("source", type=Path)
        sub.add_argument("checkpoint", type=Path)
        if operation == "evaluate":
            sub.add_argument("output", type=Path)
            sub.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    if args.command == "verify":
        from .panda_verify import verify

        result = verify(args.path, workers=args.workers, factor=args.factor)
    elif args.command == "review":
        from .panda_review import build_review

        result = build_review(args.source, args.evaluation, args.output)
    elif args.command == "run":
        result = run(
            args.path,
            args.train_layouts,
            args.test_layouts,
            args.seed,
            args.size,
            args.resume,
            two_packages=args.two_packages,
            compliant_pads=args.compliant_pads,
            finite_pads=args.finite_pads,
            link_collisions=args.link_collisions,
            physics_hz=args.physics_hz,
            replay_workers=args.replay_workers,
            workers=args.workers,
        )
    elif args.command == "train":
        result = train(args.source, args.checkpoint)
    else:
        result = evaluate(args.source, args.checkpoint, args.output, workers=args.workers)
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    main()
