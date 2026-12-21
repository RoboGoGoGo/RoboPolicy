"""Fit an open-loop instruction and RGB policy on archived Panda recordings."""

import argparse
import json
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np

FORMAT = "robopolicy.path-bc/1"
STEPS = 92


def _palette(images, bins, chroma):
    pixels = images.astype(np.float32)
    scale = np.maximum(1, pixels.max(axis=-1, keepdims=True)) if chroma else 255.0
    levels = np.rint(pixels * bins / scale).astype(np.int32)
    return levels @ np.array([1, bins + 1, (bins + 1) ** 2], dtype=np.int32)


def _moments(labels, colors):
    """Area, centroid and spread of every chosen colour bin in every camera."""
    h, w = labels.shape[-2:]
    y, x = np.mgrid[:h, :w].reshape(2, -1).astype(float)
    grid = np.stack([x, y, x * x, y * y], axis=-1)
    features = []
    for i, values in enumerate(colors):
        for value in values:
            mask = (labels[:, i] == value).reshape(len(labels), -1)
            count = mask.sum(1)[:, None]
            avg = (mask @ grid) / np.maximum(count, 1)
            spread = np.sqrt(np.maximum(0, avg[:, 2:] - avg[:, :2] ** 2))
            features.append(np.column_stack([avg[:, :2], spread, count]))
    return np.stack(features, axis=1)


def _ridge(x, y):
    """Select shrinkage by training-only leave-one-out residuals with a free intercept."""
    center = x.mean(0)
    scale = x.std(0)
    scale[scale < 1e-6] = 1
    u, s, vt = np.linalg.svd((x - center) / scale, full_matrices=False)
    fit = u.T @ y
    best = None
    for penalty in (0.005, 0.05, 0.5, 5.0, 50.0):
        gain = s / (s * s + penalty)
        leverage = (u * u) @ (gain * s) + 1 / len(x)
        residual = (y - u @ ((s * gain)[:, None] * fit)) / np.maximum(1 - leverage[:, None], 1e-9)
        loss = np.mean((residual.reshape(len(x), -1, 4) * [1, 1, 1, 0.003]) ** 2)
        if best is None or loss < best[0]:
            best = loss, penalty, (vt.T * gain) @ fit / scale[:, None]
    return *best, center


def _regression(images, plans):
    bias = plans.mean(0)
    result = {"bias": bias.tolist()}
    if images is None or len(plans) < 3 or np.allclose(plans, bias, atol=1e-7, rtol=0):
        return result
    centered = plans - bias
    best = np.inf
    for bins, chroma in ((8, True), (16, True), (5, False), (16, False)):
        labels = _palette(images, bins, chroma)
        colors = []
        for i in range(images.shape[1]):
            counts = np.bincount(labels[:, i].ravel())
            colors.append(
                [
                    int(k)
                    for k in np.argsort(-counts, kind="stable")[:24]
                    if counts[k] >= 5 * len(images)
                ]
            )
        if not any(colors):
            continue
        feats = _moments(labels, colors)
        for dims in (2, 5):
            x = feats[:, :, :dims].reshape(len(labels), -1)
            loss, penalty, w, center = _ridge(x, centered)
            if loss < best:
                best = loss
                result.update(
                    bins=bins,
                    chroma=chroma,
                    colors=colors,
                    dims=dims,
                    penalty=penalty,
                    center=center.tolist(),
                    weights=w.tolist(),
                )
    return result


def _blend(instructions, request):
    """Compose word positions within a seen template. Reject unsupported text."""

    def tokens(text):
        words = text.casefold().split()
        return {(len(words), index, word) for index, word in enumerate(words)}

    rows = [tokens(t) for t in instructions]
    target = tokens(request)
    if not target:
        raise ValueError("Expected a nonempty instruction")
    if target in rows:
        return np.eye(len(rows))[rows.index(target)]
    vocab = sorted(set.union(target, *rows))
    matrix = np.array([[word in row for row in rows] for word in vocab], dtype=float)
    wanted = np.array([word in target for word in vocab], dtype=float)
    weights = np.linalg.lstsq(matrix, wanted, rcond=None)[0]
    if not np.allclose(matrix @ weights, wanted, atol=1e-9):
        raise ValueError("Instruction outside the training templates")
    return weights


def learn(dataset, views):
    """Only consume a verified TrainingSet. Average repeated demonstrations at the same input."""
    if not len(dataset):
        raise ValueError("Need at least one successful training episode")
    provenance = dataset.summary()
    names = [a["mount"]["name"] for a in provenance["cameras"]]
    if provenance["control_hz"] != 25 or (views and list(views) != names):
        raise ValueError("Expected the selected cameras at 25 Hz")
    groups = defaultdict(dict)
    for episode in dataset:
        inputs, commands = episode["inputs"], episode["action"]
        # Normalize the sampled time axis to the evaluation horizon.
        y = commands[np.arange(STEPS) * len(commands) // STEPS].astype(float)
        origin = inputs["tcp"][0]
        y[:, :3] -= origin
        image = np.stack([inputs["rgb"][v][0] for v in views]) if views else None
        key = sha256(origin.tobytes() + (image.tobytes() if views else b"")).digest()
        group = groups[inputs["instruction"]]
        if key not in group:
            group[key] = image, []
        group[key][1].append(y.ravel())
    models = {}
    for name, group in sorted(groups.items()):
        frames, targets = zip(*group.values())
        labels = np.stack([np.mean(a, axis=0) for a in targets])
        models[name] = _regression(np.stack(frames) if views else None, labels)
    return {"format": FORMAT, "training": provenance, "views": list(views), "models": models}


def _path_runtime():
    """Load the historical recording contract only for file-based operations."""
    try:
        from roboscenario_legacy import panda_rollout, vla
    except ModuleNotFoundError as exc:
        if exc.name != "roboscenario_legacy":
            raise
        raise ValueError(
            "Archived recordings require the optional path runtime. "
            "See docs/path-bc.md for the pinned archive and PYTHONPATH setup."
        ) from exc
    return vla, panda_rollout


def fit(datasets, checkpoint, *, views=("front", "wrist")):
    vla, _ = _path_runtime()
    data = vla.TrainingSet(datasets, views=views or None)
    model = learn(data, views)
    payload = json.dumps(model, separators=(",", ":"), allow_nan=False).encode()
    dest = Path(checkpoint)
    dest.parent.mkdir(exist_ok=True, parents=True)
    with dest.open("xb") as stream:
        stream.write(payload)
    return {
        "training_episodes": len(data),
        "views": model["views"],
        "sha256": sha256(payload).hexdigest(),
    }


def _predict(regression, images):
    result = np.array(regression["bias"], float)
    if "weights" in regression:
        labels = _palette(images, regression["bins"], regression["chroma"])
        feats = _moments(labels, regression["colors"])
        x = feats[:, :, : regression["dims"]].ravel()
        result += (x - regression["center"]) @ np.asarray(regression["weights"])
    return result.reshape(STEPS, 4)


class PathPolicy:
    """A single inference produces a complete path. No privileged state or contact feedback."""

    def __init__(self, model):
        if model.get("format") != FORMAT or not model.get("models"):
            raise ValueError("Expected a Panda path BC checkpoint")
        self.model = model
        self.views = model["views"]

    def __call__(self, inputs):
        models = self.model["models"]
        coefficients = _blend(list(models), inputs["instruction"])
        images = np.stack([inputs["rgb"][k] for k in self.views])[None] if self.views else None
        plan = np.zeros((STEPS, 4))
        for weight, model in zip(coefficients, models.values()):
            if abs(weight) > 1e-10:
                plan += weight * _predict(model, images)
        plan[:, :3] += inputs["tcp"]
        plan[:, 3] = np.clip(plan[:, 3], -20, 20)
        if not np.isfinite(plan).all():
            raise ValueError("Invalid prediction")
        return plan


class Factory:
    """Load a fixed checkpoint once per episode and verify it before executing."""

    def __init__(self, checkpoint):
        self.path = Path(checkpoint).resolve()
        self.sha256 = sha256(self.path.read_bytes()).hexdigest()

    def __call__(self):
        data = self.path.read_bytes()
        if sha256(data).hexdigest() != self.sha256:
            raise ValueError("Path policy checkpoint changed")
        return PathPolicy(json.loads(data))


def evaluate(
    checkpoint, dataset, run, *, source=None, asset=None, workers=1, split="test", verify=False
):
    """Restrict evaluation to declared splits of the checkpoint's original datasets."""
    _, rollout = _path_runtime()

    factory = Factory(checkpoint)
    model = factory().model
    dataset_hash = sha256((Path(dataset) / "manifest.json").read_bytes()).hexdigest()
    if dataset_hash not in {s["manifest_sha256"] for s in model["training"]["sources"]}:
        raise ValueError("Expected a predeclared split of a training source")
    if verify:
        metadata = rollout.manifest(dataset, run)
        if metadata["checkpoint_sha256"] != factory.sha256 or metadata["views"] != model["views"]:
            raise ValueError("Run belongs to another checkpoint")
        return rollout.replay(source, dataset, run, factory=factory, asset=asset, workers=workers)
    return rollout.evaluate(
        source,
        dataset,
        run,
        factory=factory,
        name=Path(checkpoint).stem,
        checkpoint_sha256=factory.sha256,
        views=model["views"],
        split=split,
        replan_every=STEPS,
        asset=asset,
        workers=workers,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("fit")
    train.add_argument("checkpoint", type=Path)
    train.add_argument("datasets", type=Path, nargs="+")
    group = train.add_mutually_exclusive_group()
    group.add_argument("--views", nargs="+", default=["front", "wrist"])
    group.add_argument("--blind", action="store_true")
    for command in ("evaluate", "verify"):
        child = sub.add_parser(command)
        child.add_argument("checkpoint", type=Path)
        child.add_argument("dataset", type=Path)
        child.add_argument("run", type=Path)
        child.add_argument("--source", type=Path, help="Only for older two-directory VLA exports")
        child.add_argument("--asset", type=Path, help="Local mug directory or cabinet XML")
        child.add_argument("--workers", type=int, default=1)
        if command == "evaluate":
            child.add_argument("--split", choices=["development", "test"], default="test")
    args = parser.parse_args(argv)
    try:
        if args.command == "fit":
            report = fit(args.datasets, args.checkpoint, views=[] if args.blind else args.views)
        else:
            report = evaluate(
                args.checkpoint,
                args.dataset,
                args.run,
                source=args.source,
                asset=args.asset,
                workers=args.workers,
                split=getattr(args, "split", "test"),
                verify=args.command == "verify",
            )
    except (ValueError, TypeError, KeyError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(report))
    return int(report.get("error", 0) > 0)


if __name__ == "__main__":
    raise SystemExit(main())
