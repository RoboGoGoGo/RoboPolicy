"""Reproduce held-out Panda rollouts and measure sensitivity to physics timestep."""

import json

import numpy as np


def _schedule(doc, report):
    cfg = doc["config"]
    cases = {case["id"]: case["layout"] for case in cfg["cases"] if case["split"] == "test"}
    expected = {
        (name, goal, method)
        for name in cases
        for goal in cfg["goals"]
        for method in ("mean", "rgb")
    }
    actual = [(row["case"], row["goal"], row["policy"]) for row in report["trials"]]
    if not expected or set(actual) != expected or len(actual) != len(expected):
        raise ValueError("Incomplete, duplicate or unexpected held-out trials")
    for row, (name, goal, _) in zip(report["trials"], actual, strict=True):
        if row["start"] != doc["episodes"][f"{name}-{goal}"]["start"]:
            raise ValueError("Trial does not share the recorded start")
    return cases


def _differences(replay, refined):
    """Worst package drift and change in control-interval average finger loads."""
    multi = "body_position" in replay
    position = "body_position" if multi else "object"
    orientation = "body_rotation" if multi else "rotation"
    forces = "body_forces" if multi else "forces"
    gap = np.linalg.norm(refined[position] - replay[position], axis=-1)
    # Frobenius distance between two rotations equals sqrt(8) sin(angle / 2).
    chord = np.linalg.norm(refined[orientation] - replay[orientation], axis=(-2, -1))
    angle = 2 * np.arcsin(np.minimum(1.0, chord / np.sqrt(8)))
    force = np.abs(refined[forces][..., :2] - replay[forces][..., :2])
    return {
        "max_position_difference_m": float(gap.max()),
        "final_position_difference_m": float(np.max(gap[-1])),
        "max_rotation_difference_rad": float(angle.max()),
        "max_pad_load_difference_N": float(force.max()),
    }


def _reproduce(env, camera, job):
    from robophysics.panda import Panda
    from roboscenario.panda_physics import digest, execute, measure, reset, start_hash

    policy, scene, text, path, row, factor = job
    if digest(path) != row["sha256"]:
        raise ValueError(f"{path.name} digest changed")
    initial = reset(env, scene)
    camera.configure(scene)
    actions = policy.predict(camera.frame(initial), text, baseline=row["policy"] == "mean")
    replay = execute(env, camera, actions)
    if start_hash(replay) != row["start"]:
        raise ValueError(f"{path.name} could not reproduce the start")
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != set(replay):
            raise ValueError(f"{path.name} channel set changed")
        for channel, array in replay.items():
            saved = archive[channel]
            if array.shape != saved.shape or array.dtype != saved.dtype:
                raise ValueError(f"{path.name} invalid {channel} layout")
            label = f"{path.name} {channel}"
            if channel in ("rgb", "depth", "instance"):
                np.testing.assert_array_equal(array, saved, err_msg=label)
            else:
                np.testing.assert_allclose(array, saved, rtol=1e-7, atol=1e-8, err_msg=label)
    goal = row["goal"]
    metrics = measure(replay, scene, goal, env.floor)
    status = "success" if metrics["success"] else "failure"
    if metrics != row["metrics"] or status != row["status"]:
        raise ValueError(f"{path.name} outcome differs on replay")
    # Keep controller rate, solver iterations, geometry and pad law fixed.
    fine = Panda(
        dt=env.dt / factor,
        substeps=env.substeps * factor,
        floor=env.floor,
        iterations=env.iterations,
        pad_compliance=env.pad_compliance,
        scene=env.scene,
        ground_plane=env.ground_plane,
        link_collisions=env.link_pairs is not None,
        rotation_method=env.rotation_method,
    )
    reset(fine, scene)
    refined = execute(fine, None, actions)
    np.testing.assert_allclose(replay["time"], refined["time"], atol=1e-12, rtol=0)
    result = measure(refined, scene, goal, fine.floor)
    return {
        "case": row["case"],
        "goal": goal,
        "policy": row["policy"],
        "original": metrics,
        "refined": result,
        "agreement": metrics["success"] == result["success"],
        **_differences(replay, refined),
    }


def verify(path, *, workers=1, factor=2):
    from roboscenario.panda_physics import atomic_json, audit, digest, rendered_trials

    from .panda_transfer import Policy

    if workers < 1 or factor not in (2, 4):
        raise ValueError("Expected positive worker count and a refinement of 2 or 4")
    source = path / "episodes"
    summary = json.loads((path / "summary.json").read_text())
    folder = (path / summary["evaluation"]).resolve()
    if folder.parent != path.resolve():
        raise ValueError("Invalid evaluation path")
    manifest = source / "manifest.json"
    checkpoint = path / "policy.json"
    policy = Policy(checkpoint)
    report_path = folder / "report.json"
    report_sha = digest(report_path)
    report = json.loads(report_path.read_text())
    if (
        digest(manifest) != report["manifest_sha256"]
        or policy.data["manifest_sha256"] != report["manifest_sha256"]
        or digest(checkpoint) != report["checkpoint_sha256"]
        or summary["checkpoint_sha256"] != report["checkpoint_sha256"]
    ):
        raise ValueError("Mismatched data, policy or evaluation")
    doc = json.loads(manifest.read_text())
    cfg = doc["config"]
    if "camera" not in cfg:
        raise ValueError("Verification requires a native camera collection")
    if audit(source) != summary["collected"]:
        raise ValueError("Collection summary changed")
    cases = _schedule(doc, report)
    jobs = []
    for row in report["trials"]:
        name, goal, method = row["case"], row["goal"], row["policy"]
        archive = folder / f"{name}-{goal}-{method}.npz"
        jobs.append((policy, cases[name], cfg["goals"][goal], archive, row, factor))
    results = list(
        rendered_trials(
            _reproduce,
            jobs,
            cfg["size"],
            cfg["scene_revision"],
            workers,
            pad_model=cfg.get("pad_compliance"),
            substeps=cfg["substeps"],
            workcell=cfg.get("workcell"),
            rotation_method=cfg.get("rotation_method", "frozen"),
        )
    )
    original = {
        method: sum(t["policy"] == method and t["original"]["success"] for t in results)
        for method in ("mean", "rgb")
    } | {"trials_each": len(results) // 2}
    if original != report["summary"] or original != summary["results"]:
        raise ValueError("Evaluation summary changed")
    if digest(report_path) != report_sha:
        raise ValueError("Report changed during verification")
    by_policy = {}
    for method in ("mean", "rgb"):
        rows = [r for r in results if r["policy"] == method]
        worst = max(rows, key=lambda r: r["max_position_difference_m"])
        by_policy[method] = {
            "trials": len(rows),
            "agreement": sum(r["agreement"] for r in rows),
            "max_position_difference_m": worst["max_position_difference_m"],
            "worst_position_trial": f"{worst['case']}-{worst['goal']}",
            "max_rotation_difference_rad": max(r["max_rotation_difference_rad"] for r in rows),
            "max_pad_load_difference_N": max(r["max_pad_load_difference_N"] for r in rows),
        }
    stats = {
        "by_policy": by_policy,
        "verified_trials": len(results),
        "original_dt_s": cfg["dt"],
        "refined_dt_s": cfg["dt"] / factor,
        "iterations": cfg["iterations"],
        "agreement": sum(r["agreement"] for r in results),
        "max_position_difference_m": max(r["max_position_difference_m"] for r in results),
        "max_final_position_difference_m": max(r["final_position_difference_m"] for r in results),
    }
    atomic_json(
        folder / f"refinement-{factor}x.json",
        {
            "summary": stats,
            "report_sha256": report_sha,
            "trials": results,
        },
    )
    return stats
