"""Native SAC learning from simulator interaction, with safe resumable checkpoints."""

import argparse
import json
import random
import shutil
import signal
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from robogogogo_sdk.online import RUNTIME, resume_contract, validate_request

from .artifacts import read_json, relative_file, sha256, write_json


def code_identity():
    import robogogogo.workbench.car as car
    import robogogogo.workbench.gym_backend as gym_native
    import robogogogo.workbench.online_environment as boundary
    import robogogogo.workbench.physics as physical
    import robogogogo.workbench.robosuite_backend as native
    import robogogogo.workbench.robotics_backend as robotics_native
    import robogogogo.workbench.sac_policy as actor_runtime
    import robogogogo_sdk.online as contract
    import robogogogo_sdk.physics as physical_contract
    import stable_baselines3.sac.sac as algorithm

    return {
        "robogogogo.car": sha256(car.__file__),
        **{
            name: sha256(path)
            for name, path in (
                ("robogogogo.car_physics", Path(car.__file__).with_name("car_physics.py")),
                ("robogogogo.car_model", Path(car.__file__).with_name("car_model.xml")),
            )
            if path.is_file()
        },
        "robopolicy.online": sha256(__file__),
        "robogogogo.online_environment": sha256(boundary.__file__),
        "robogogogo.robosuite_backend": sha256(native.__file__),
        "robogogogo.gym_backend": sha256(gym_native.__file__),
        "robogogogo.robotics_backend": sha256(robotics_native.__file__),
        "robogogogo.sac_policy": sha256(actor_runtime.__file__),
        "robogogogo.physics": sha256(physical.__file__),
        "robogogogo_sdk.physics": sha256(physical_contract.__file__),
        "robogogogo_sdk.online": sha256(contract.__file__),
        "stable_baselines3.sac": sha256(algorithm.__file__),
    }


def check_runtime(environment=None):
    from importlib.metadata import version

    for name, expected in RUNTIME.items():
        if (
            environment
            and environment.get("backend") == "car"
            and name not in {"torch", "stable-baselines3", "gymnasium", "numpy", "mujoco"}
        ):
            continue
        if version(name).split("+")[0] != expected:
            raise ValueError(f"Online SAC requires {name}=={expected}; use the online runtime")


def worker(config):
    from robogogogo.workbench.online_environment import OnlineEnvironment
    from stable_baselines3.common.monitor import Monitor

    return Monitor(OnlineEnvironment(config))


def normalization(env):
    if not hasattr(env, "obs_rms"):
        return {"enabled": False}
    values = env.obs_rms if isinstance(env.obs_rms, dict) else {"state": env.obs_rms}
    return {
        "enabled": True,
        "clip_obs": env.clip_obs,
        "epsilon": env.epsilon,
        "rms": {
            k: {"mean": v.mean.tolist(), "var": v.var.tolist(), "count": float(v.count)}
            for k, v in values.items()
        },
    }


def restore_normalization(env, value):
    if value["enabled"] != hasattr(env, "obs_rms"):
        raise ValueError("Resume normalization configuration changed")
    if value["enabled"]:
        values = env.obs_rms if isinstance(env.obs_rms, dict) else {"state": env.obs_rms}
        for key, rms in values.items():
            mean, var = (
                np.asarray(value["rms"][key][field], dtype=np.float64) for field in ("mean", "var")
            )
            if (
                mean.shape != rms.mean.shape
                or var.shape != rms.var.shape
                or not np.isfinite(mean).all()
                or not np.isfinite(var).all()
                or (var < 0).any()
            ):
                raise ValueError("Invalid normalization checkpoint")
            rms.mean, rms.var, rms.count = mean, var, value["rms"][key]["count"]
        env.clip_obs, env.epsilon = value["clip_obs"], value["epsilon"]


@contextmanager
def preserve_rng():
    import torch

    state = random.getstate(), np.random.get_state(), torch.get_rng_state()
    try:
        yield
    finally:
        random.setstate(state[0])
        np.random.set_state(state[1])
        torch.set_rng_state(state[2])


def evaluate_model(model, request, definition, env_normalization=None):
    from robogogogo.workbench.online_environment import OnlineEnvironment
    from robogogogo.workbench.physics import PhysicsSummary
    from robogogogo.workbench.sac_policy import normalize

    rows = []
    with preserve_rng():
        env = OnlineEnvironment(request["environment"])
        try:
            for seed in request["eval_seeds"]:
                obs, reset_info = env.reset(seed=seed)
                if hasattr(model, "reset_episode"):
                    model.reset_episode(seed)
                physical = PhysicsSummary(env.config.control_hz)
                physical.observe(reset_info.get("physics"))
                initial = obs["observation"] if isinstance(obs, dict) else obs
                row = {
                    "seed": seed,
                    "steps": 0,
                    "return": 0.0,
                    "success": None,
                    "status": "completed",
                    "initial_state_sha256": __import__("hashlib")
                    .sha256(initial.tobytes())
                    .hexdigest(),
                }
                for _ in range(env.config.max_steps):
                    value = normalize(obs, env_normalization or {"enabled": False})
                    action, _ = model.predict(value, deterministic=True)
                    obs, reward, terminated, truncated, info = env.step(action)
                    physical.observe(info.get("diagnostics", {}).get("physics"))
                    row["steps"] += 1
                    row["return"] += float(reward)
                    row["success"] = info["native_success"]
                    if terminated or truncated:
                        break
                if physical.value:
                    row["physics"] = physical.to_dict()
                rows.append(row)
        finally:
            env.close()
    return {
        "schema": "robopolicy-native-evaluation-v1",
        "status": "completed",
        "step_cap": definition["task_config"]["max_steps"],
        "requested_seeds": request["eval_seeds"],
        "runtime_versions": definition["runtime_versions"],
        "successes": sum(r["success"] is True for r in rows),
        "trials": rows,
        "mean_return": float(np.mean([r["return"] for r in rows])),
        "scope": (
            "Recorded car simulation backend with RGB-derived target features. No physical-car result."
            if definition["task_config"]["backend"] == "car"
            else "Native simulated task success and return, with privileged simulator state. No real-robot, vision or language-generalization claim."
        ),
    }


def checkpoint_folder(artifact):
    root = Path(artifact).expanduser().resolve()
    if (root / "latest.json").is_file():
        receipt = read_json(root / "latest.json")
        folder = relative_file(root, receipt["checkpoint"])
        if sha256(folder / "checkpoint.json") != receipt["sha256"]:
            raise ValueError("Latest checkpoint receipt changed")
        return folder
    return root


def verify_checkpoint(folder):
    folder = checkpoint_folder(folder)
    value = read_json(folder / "checkpoint.json")
    if value.get("schema") != "robopolicy-online-checkpoint-v1":
        raise ValueError("Expected a resumable online SAC checkpoint")
    required = {
        "model.safetensors",
        "policy.safetensors",
        "optimizers.pt",
        "replay.npz",
        "request.json",
        "environment.json",
        "normalization.json",
        "actor.json",
        "state.json",
        "rng.safetensors",
    }
    if set(value.get("files", {})) != required:
        raise ValueError("Incomplete online checkpoint inventory")
    for name, expected in value["files"].items():
        if sha256(relative_file(folder, name)) != expected:
            raise ValueError(f"Online checkpoint file changed: {name}")
    return folder, value


def save_checkpoint(root, model, env, request, definition):
    import torch
    from safetensors.torch import save_file

    destination = (
        root / "checkpoints" / f"step-{model.num_timesteps:09d}-update-{model._n_updates:09d}"
    )
    destination.parent.mkdir(exist_ok=True)
    if destination.exists():
        return destination
    with tempfile.TemporaryDirectory(prefix=".pending-", dir=destination.parent) as pending:
        pending = Path(pending)
        save_file(
            {k: v.detach().cpu().contiguous().clone() for k, v in model.actor.state_dict().items()},
            str(pending / "model.safetensors"),
        )
        save_file(
            {
                k: v.detach().cpu().contiguous().clone()
                for k, v in model.policy.state_dict().items()
            },
            str(pending / "policy.safetensors"),
        )
        optimizers = {
            "actor": model.actor.optimizer.state_dict(),
            "critic": model.critic.optimizer.state_dict(),
        }
        if model.ent_coef_optimizer is not None:
            optimizers["entropy"] = model.ent_coef_optimizer.state_dict()
        torch.save(optimizers, pending / "optimizers.pt")
        tensors = {"torch_rng": torch.get_rng_state()}
        if model.log_ent_coef is not None:
            tensors["log_ent_coef"] = model.log_ent_coef.detach().cpu().clone()
        save_file(tensors, str(pending / "rng.safetensors"))
        buffer = model.replay_buffer
        used = buffer.buffer_size if buffer.full else buffer.pos
        arrays = {}
        for label in (
            "observations",
            "next_observations",
            "actions",
            "rewards",
            "dones",
            "timeouts",
            "ep_start",
            "ep_length",
        ):
            if not hasattr(buffer, label):
                continue
            values = getattr(buffer, label)
            if isinstance(values, dict):
                for key, array in values.items():
                    arrays[label + "/" + key] = array[:used]
            else:
                arrays[label] = values[:used]
        if hasattr(buffer, "_current_ep_start"):
            arrays["current_ep_start"] = buffer._current_ep_start
        np.savez(pending / "replay.npz", **arrays)
        rng = np.random.get_state()
        state = {
            "steps": model.num_timesteps,
            "updates": model._n_updates,
            "buffer_pos": buffer.pos,
            "buffer_full": buffer.full,
            "buffer_size": buffer.buffer_size,
            "numpy_rng": [rng[0], rng[1].tolist(), rng[2], rng[3], rng[4]],
            "python_rng": random.getstate(),
            "environment_resume": "Workers restart episodes; learner, replay, normalization and RNG state are restored.",
        }
        write_json(pending / "state.json", state)
        write_json(pending / "request.json", request)
        write_json(pending / "environment.json", definition)
        write_json(pending / "normalization.json", normalization(env))
        write_json(
            pending / "actor.json",
            {
                "algorithm": "sac",
                "net_arch": request["net_arch"],
                "activation": "relu",
                "use_sde": False,
            },
        )
        receipt = {
            "schema": "robopolicy-online-checkpoint-v1",
            "steps": model.num_timesteps,
            "resume_contract": resume_contract(request),
            "files": {p.name: sha256(p) for p in sorted(pending.iterdir())},
        }
        write_json(pending / "checkpoint.json", receipt)
        pending.rename(destination)
    write_json(
        root / "latest.json",
        {
            "checkpoint": destination.relative_to(root).as_posix(),
            "sha256": sha256(destination / "checkpoint.json"),
        },
    )
    return destination


def load_checkpoint(folder, model, env, request, *, definition=None):
    import torch
    from safetensors.torch import load_file

    folder, receipt = verify_checkpoint(folder)
    if receipt["resume_contract"] != resume_contract(request):
        raise ValueError(
            "Resume must preserve environment, algorithm, workers, seed and hyperparameters"
        )
    saved_definition = read_json(folder / "environment.json")
    if definition is not None and any(
        saved_definition.get(key) != definition.get(key)
        for key in ("contract_sha256", "observation_kind", "goal_shapes", "runtime_versions")
    ):
        raise ValueError("Native environment contract changed since the resume checkpoint")
    state = read_json(folder / "state.json")
    if request["steps"] <= state["steps"]:
        raise ValueError("Resume target must exceed saved interaction steps")
    model.policy.load_state_dict(
        load_file(str(folder / "policy.safetensors"), device=str(model.device)), strict=True
    )
    optimizers = torch.load(folder / "optimizers.pt", map_location=model.device, weights_only=True)
    model.actor.optimizer.load_state_dict(optimizers["actor"])
    model.critic.optimizer.load_state_dict(optimizers["critic"])
    if model.ent_coef_optimizer is not None:
        model.ent_coef_optimizer.load_state_dict(optimizers["entropy"])
    tensors = load_file(str(folder / "rng.safetensors"))
    if model.log_ent_coef is not None:
        model.log_ent_coef.data.copy_(tensors["log_ent_coef"].to(model.device))
    restore_normalization(env, read_json(folder / "normalization.json"))
    buffer = model.replay_buffer
    if buffer.buffer_size != state["buffer_size"]:
        raise ValueError("Replay capacity changed")
    with np.load(folder / "replay.npz", allow_pickle=False) as arrays:
        for label, array in arrays.items():
            if label == "current_ep_start":
                buffer._current_ep_start[:] = array
                continue
            if "/" in label:
                field, key = label.split("/", 1)
                target = getattr(buffer, field)[key]
            else:
                target = getattr(buffer, label)
            if (
                target.shape[1:] != array.shape[1:]
                or target.dtype != array.dtype
                or len(array) > len(target)
            ):
                raise ValueError("Replay checkpoint dimensions changed")
            target[: len(array)] = array
    buffer.pos, buffer.full = state["buffer_pos"], state["buffer_full"]
    if request["her"]:
        buffer.truncate_last_trajectory()
    model.num_timesteps, model._n_updates = state["steps"], state["updates"]
    rng = state["numpy_rng"]
    np.random.set_state((rng[0], np.asarray(rng[1], np.uint32), *rng[2:]))

    def tuples(value):
        return tuple(tuples(v) for v in value) if isinstance(value, list) else value

    random.setstate(tuples(state["python_rng"]))
    torch.set_rng_state(tensors["torch_rng"])
    return receipt


def train(request, output, *, resume=None):
    from functools import partial

    import torch
    from robogogogo.workbench.online_environment import OnlineEnvironment
    from stable_baselines3 import SAC, HerReplayBuffer
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

    validate_request(request)
    check_runtime(request["environment"])
    root = Path(output).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=False)
    write_json(root / "request.json", request)
    if request["device"] == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable in this runtime")
    torch.set_num_threads(request["threads"])
    source_identity = code_identity()
    write_json(root / "training-source.json", source_identity)
    started = time.time()
    cancelled = False
    env = None

    def stop(signum, frame):
        nonlocal cancelled
        cancelled = True

    previous_signals = {s: signal.signal(s, stop) for s in (signal.SIGTERM, signal.SIGINT)}
    state = {
        "schema": "robopolicy-online-run-v1",
        "status": "starting",
        "steps": 0,
        "target_steps": request["steps"],
        "started_at": started,
    }
    write_json(root / "run.json", state)
    try:
        with preserve_rng():
            probe = OnlineEnvironment(request["environment"])
            try:
                definition = probe.definition()
                if request["her"] and not probe.goal:
                    raise ValueError("Selected task has no native goal reward recomputation")
            finally:
                probe.close()
        write_json(root / "environment.json", definition)
        makers = [partial(worker, request["environment"]) for _ in range(request["workers"])]
        env = (
            SubprocVecEnv(makers, start_method="spawn") if len(makers) > 1 else DummyVecEnv(makers)
        )
        env.seed(request["seed"])
        if request["normalize"]:
            env = VecNormalize(env, norm_obs=True, norm_reward=False)
        model = SAC(
            "MultiInputPolicy" if definition["observation_kind"] == "goal" else "MlpPolicy",
            env,
            learning_rate=request["learning_rate"],
            buffer_size=request["buffer_size"],
            learning_starts=request["learning_starts"],
            batch_size=request["batch_size"],
            tau=request["tau"],
            gamma=request["gamma"],
            train_freq=1,
            gradient_steps=request["gradient_steps"],
            policy_kwargs={"net_arch": request["net_arch"]},
            replay_buffer_class=HerReplayBuffer if request["her"] else None,
            replay_buffer_kwargs={"n_sampled_goal": 4, "goal_selection_strategy": "future"}
            if request["her"]
            else None,
            seed=request["seed"],
            device=request["device"],
            verbose=0,
        )
        if resume:
            parent = load_checkpoint(resume, model, env, request, definition=definition)
            state["resumed_from_sha256"] = sha256(checkpoint_folder(resume) / "checkpoint.json")
            state["resumed_steps"] = parent["steps"]
            env.seed((request["seed"] + model.num_timesteps) % (100001 - request["workers"]))
        initial = evaluate_model(model, request, definition, normalization(env))
        write_json(root / "baseline.json", initial)
        state.update(status="running", steps=model.num_timesteps)
        write_json(root / "run.json", state)
        print(
            f"[online] SAC {request['environment']['task']}: {request['workers']} workers, target {request['steps']} transitions; baseline {initial['successes']}/{len(initial['trials'])} successes",
            flush=True,
        )
        last_eval = model.num_timesteps
        last_save = model.num_timesteps
        last_progress = -100

        class StopLearning(Exception):
            """Exit only after the current transition is in the replay buffer."""

        class Progress(BaseCallback):
            def _on_step(self):
                nonlocal last_eval, last_save, last_progress
                steps = self.num_timesteps
                for native_info in self.locals.get("infos", []):
                    if native_info.get("physical_episode"):
                        with (root / "episodes.jsonl").open("a") as stream:
                            stream.write(
                                json.dumps(
                                    {"steps": steps, **native_info["physical_episode"]},
                                    allow_nan=False,
                                )
                                + "\n"
                            )
                if steps - last_progress >= 100 or cancelled:
                    state.update(steps=steps, elapsed_seconds=time.time() - started)
                    write_json(root / "run.json", state)
                    last_progress = steps
                    metrics = {
                        "steps": steps,
                        "elapsed_seconds": state["elapsed_seconds"],
                        "transitions_per_second": steps / max(state["elapsed_seconds"], 1),
                        "updates": model._n_updates,
                    }
                    metrics["physics/active_grasps"] = sum(
                        info.get("diagnostics", {}).get("physics", {}).get("active_grasps", 0)
                        for info in self.locals.get("infos", [])
                    )
                    metrics["physics/objects_placed"] = sum(
                        info.get("diagnostics", {}).get("physics", {}).get("objects_placed", 0)
                        for info in self.locals.get("infos", [])
                    )
                    metrics.update(
                        {
                            k: float(v)
                            for k, v in model.logger.name_to_value.items()
                            if k.startswith("train/")
                            and isinstance(v, (int, float, np.number))
                            and np.isfinite(v)
                        }
                    )
                    with (root / "metrics.jsonl").open("a") as stream:
                        stream.write(json.dumps(metrics, allow_nan=False) + "\n")
                if not cancelled and steps - last_eval >= request["eval_every"]:
                    evaluation = evaluate_model(model, request, definition, normalization(env))
                    evaluation["interaction_steps"] = steps
                    write_json(root / f"evaluation-{steps:09d}.json", evaluation)
                    state["evaluation"] = {
                        "steps": steps,
                        "successes": evaluation["successes"],
                        "trials": len(evaluation["trials"]),
                        "mean_return": evaluation["mean_return"],
                    }
                    print(
                        f"[online] {steps} transitions: {evaluation['successes']}/{len(evaluation['trials'])} native successes; mean return {evaluation['mean_return']:.4f}",
                        flush=True,
                    )
                    last_eval = steps
                return True

            def _on_rollout_end(self):
                nonlocal last_save
                if self.num_timesteps - last_save >= request["checkpoint_every"] or cancelled:
                    save_checkpoint(root, model, env, request, definition)
                    last_save = self.num_timesteps
                if cancelled:
                    raise StopLearning

        try:
            model.learn(
                total_timesteps=request["steps"] - model.num_timesteps,
                reset_num_timesteps=not bool(resume),
                callback=Progress(),
            )
        except StopLearning:
            pass
        if code_identity() != source_identity:
            raise ValueError("Online learning source changed while the worker was running")
        checkpoint = save_checkpoint(root, model, env, request, definition)
        if cancelled:
            state.update(status="cancelled", steps=model.num_timesteps)
            write_json(root / "run.json", state)
            return state
        evaluation = evaluate_model(model, request, definition, normalization(env))
        evaluation.update(
            checkpoint_sha256=sha256(checkpoint / "model.safetensors"),
            environment_sha256=sha256(checkpoint / "environment.json"),
        )
        write_json(root / "evaluation.json", evaluation)
        write_json(
            root / "external-checkpoint.json",
            {
                "format": "sb3-sac-training",
                "backend": "stable-baselines3",
                "backend_version": RUNTIME["stable-baselines3"],
                "checkpoint": checkpoint.relative_to(root).as_posix(),
                "checkpoint_sha256": evaluation["checkpoint_sha256"],
                "environment_sha256": evaluation["environment_sha256"],
                "training_seed": request["seed"],
                "training_steps": model.num_timesteps,
                "request_sha256": sha256(root / "request.json"),
            },
        )
        state.update(
            status="completed",
            steps=model.num_timesteps,
            finished_at=time.time(),
            checkpoint=checkpoint.relative_to(root).as_posix(),
            evaluation={
                "successes": evaluation["successes"],
                "trials": len(evaluation["trials"]),
                "mean_return": evaluation["mean_return"],
            },
        )
        write_json(root / "run.json", state)
        write_json(root / "result.json", state)
        return state
    except BaseException as error:
        state.update(
            status="failed", error=f"{type(error).__name__}: {error}", finished_at=time.time()
        )
        write_json(root / "run.json", state)
        raise
    finally:
        if env is not None:
            env.close()
        for s, handler in previous_signals.items():
            signal.signal(s, handler)


def evaluate(artifact, output, *, seeds=None):
    from robogogogo.workbench.sac_policy import SACActor

    folder, _ = verify_checkpoint(artifact)
    request = read_json(folder / "request.json")
    if seeds is not None:
        request["eval_seeds"] = seeds
    validate_request(request)
    actor = SACActor(folder)
    report = evaluate_model(actor.actor, request, actor.definition, actor.normalization)
    report.update(
        checkpoint_sha256=sha256(folder / "model.safetensors"),
        environment_sha256=sha256(folder / "environment.json"),
    )
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "evaluation.json", report)
    return report


def prepare(artifact, output):
    """Called by the common release packager; training/replay files stay private."""
    root = Path(artifact)
    source = read_json(root / "external-checkpoint.json")
    folder, receipt = verify_checkpoint(relative_file(root, source["checkpoint"]))
    if read_json(root / "run.json")["status"] != "completed":
        raise ValueError("Release requires completed online training")
    for name in ("model.safetensors", "environment.json", "actor.json", "normalization.json"):
        shutil.copy2(folder / name, output / name)
    identity = sha256(output / "model.safetensors")
    environment_sha = sha256(output / "environment.json")
    if identity != source["checkpoint_sha256"] or environment_sha != source["environment_sha256"]:
        raise ValueError("Online source identity changed")
    request = read_json(folder / "request.json")
    definition = read_json(folder / "environment.json")
    write_json(output / "training-recipe.json", request)
    descriptor = {
        "format": "sb3-sac-safetensors",
        "backend": "stable-baselines3",
        "policy_type": "sac",
        "checkpoint": "model.safetensors",
        "checkpoint_sha256": identity,
        "environment": "environment.json",
        "environment_sha256": environment_sha,
        "profile": definition["profile"],
    }
    write_json(output / "external-checkpoint.json", descriptor)
    provenance = {
        "backend": "stable-baselines3",
        "backend_version": RUNTIME["stable-baselines3"],
        "policy_type": "sac",
        "learning_method": "online-rl",
        "source": {"kind": "native simulator interaction", "reward": definition["reward"]},
        "training_seed": request["seed"],
        "training_steps": source["training_steps"],
        "language_conditioned": False,
        "privileged_state": definition.get("uses_privileged_simulator_state", True),
        "request_sha256": source["request_sha256"],
        "checkpoint_receipt_sha256": sha256(folder / "checkpoint.json"),
        "environment_resume": "Resumed workers start new episodes; replay, optimizer, normalization and learner RNG are restored.",
    }
    from robogogogo_sdk.online import fingerprint

    state = read_json(root / "run.json")
    if state.get("resumed_from_sha256"):
        provenance["resumed_from_checkpoint_sha256"] = state["resumed_from_sha256"]
        provenance["resumed_steps"] = state["resumed_steps"]
    code = read_json(root / "training-source.json")
    provenance["training_code"] = {"source_sha256": fingerprint(code), "files": code}
    provenance["scope"] = (
        "Native online SAC learned from simulator interaction using privileged robot/object state. Native task success is measured independently; no real-robot, RGB or language-generalization claim."
    )
    if definition["task_config"]["backend"] == "car":
        native_car = "camera-rover" in definition["environment_spec"]["backend_version"]
        provenance["scope"] = (
            (
                "SAC learned from interaction with a native wheel-contact car simulation. "
                if native_car
                else "SAC learned from interaction with a planar car simulation. "
            )
            + "The actor observes red-marker bearing and distance measured from rendered RGB. "
            "Physical-car performance and general object recognition are not established."
        )
    binding = {
        "status": "supported",
        "adapter": "sb3-online",
        "profile": definition["profile"],
        "minimum_robogogogo": "0.23.0"
        if "physics" in definition["task_config"].get("kwargs", {})
        else "0.22.0",
        "environment": "environment.json",
        "environment_sha256": environment_sha,
        "runtime_versions": definition["runtime_versions"],
        "task": request["environment"]["task"],
        "robots": request["environment"]["robots"],
    }
    return identity, provenance, binding


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--resume")
    args = parser.parse_args()
    print(json.dumps(train(read_json(args.request), args.output, resume=args.resume), indent=2))


if __name__ == "__main__":
    main()
