"""Model-bound evidence: offline objectives and physical outcomes stay distinct."""

import math
from statistics import NormalDist

from .artifacts import read_json, sha256


def wilson_interval(successes, trials):
    if trials < 1:
        return None
    z = NormalDist().inv_cdf(0.975)
    proportion = successes / trials
    centre = (proportion + z * z / (2 * trials)) / (1 + z * z / trials)
    half = (
        z
        * math.sqrt(proportion * (1 - proportion) / trials + z * z / (4 * trials * trials))
        / (1 + z * z / trials)
    )
    return [max(0.0, centre - half), min(1.0, centre + half)]


def normalize_evidence(path, *, source_checkpoint_sha256, environment_sha256=None):
    raw = read_json(path)
    result = {
        "schema": "robopolicy-results-v1",
        "source_evidence_sha256": sha256(path),
        "source_checkpoint_sha256": source_checkpoint_sha256,
        "scope": raw.get("scope", "Scope not supplied"),
    }
    if raw.get("schema") == "robopolicy-native-evaluation-v1":
        if raw.get("checkpoint_sha256") != source_checkpoint_sha256:
            raise ValueError("Evaluation belongs to a different checkpoint")
        recorded_environment = raw.get("environment_sha256")
        if (
            recorded_environment is not None
            and environment_sha256 is not None
            and recorded_environment != environment_sha256
        ):
            raise ValueError("Evaluation belongs to a different environment")
        rows, cap = raw.get("trials"), raw.get("step_cap")
        if not isinstance(rows, list) or not rows or type(cap) is not int or cap < 1:
            raise ValueError("Physical evidence needs trials and a positive step cap")
        if raw.get("status") not in (None, "completed", "completed_with_errors"):
            raise ValueError("Physical evaluation is incomplete")
        seeds = [row["seed"] for row in rows]
        if raw.get("requested_seeds", seeds) != seeds:
            raise ValueError("Physical evaluation is missing requested trials")
        if len(seeds) != len(set(seeds)) or any(type(s) is not int or s < 0 for s in seeds):
            raise ValueError("Physical trial seeds must be distinct nonnegative integers")
        if any(
            (row["success"] is not None and type(row["success"]) is not bool)
            or type(row["steps"]) is not int
            or not (0 if row.get("status") == "error" else 1) <= row["steps"] <= cap
            or row.get("status") not in (None, "completed", "error")
            or (row.get("error") is not None and row.get("status") != "error")
            or (
                row.get("status") == "error"
                and (row["success"] is not None or not isinstance(row.get("error"), str))
            )
            or ("return" in row and not math.isfinite(row["return"]))
            for row in rows
        ):
            raise ValueError("Invalid physical outcomes or step counts")
        known = sum(row["success"] is not None for row in rows)
        successes = sum(row["success"] is True for row in rows)
        if raw.get("successes") != successes:
            raise ValueError("Reported aggregate does not match the trial outcomes")
        result.update(
            evidence_kind="simulation",
            environment_sha256=recorded_environment or environment_sha256,
            protocol={
                "seeds": seeds,
                "step_cap": cap,
                "runtime_versions": raw.get("runtime_versions", {}),
                "evaluation_unit": "One native task rollout per reset seed, for one checkpoint",
            },
            metrics={
                "successes": successes,
                "trials": len(rows),
                "known_outcomes": known,
                "unknown_outcomes": len(rows) - known,
                "errors": sum(row.get("status") == "error" for row in rows),
                "success_rate": successes / len(rows),
                "known_outcome_success_rate": successes / known if known else None,
                "wilson_95_interval": wilson_interval(successes, len(rows)),
                "known_outcome_wilson_95_interval": wilson_interval(successes, known),
            },
            trials=[
                {
                    k: row[k]
                    for k in (
                        "seed",
                        "steps",
                        "success",
                        "return",
                        "initial_state_sha256",
                        "physics",
                        "status",
                        "error",
                    )
                    if k in row
                }
                for row in rows
            ],
        )
    elif raw.get("schema") == "robopolicy-public-data-validation-v1":
        if raw.get("model_sha256") != source_checkpoint_sha256:
            raise ValueError("Offline evidence belongs to a different checkpoint")
        train, validation = raw["train_episodes"], raw["validation_episodes"]
        if not train or not validation or set(train) & set(validation):
            raise ValueError("Offline train/validation episodes must be disjoint")
        rows = raw.get("validation", [])
        if not rows or any(not math.isfinite(row["native_eval_loss"]) for row in rows):
            raise ValueError("Offline evidence needs finite native validation objectives")
        result.update(
            evidence_kind="offline",
            protocol={
                "train_episodes": train,
                "validation_episodes": validation,
                "dataset": raw["dataset"],
                "revision": raw["revision"],
                "training_steps": raw["steps"],
                "normalization": raw.get("normalization"),
                "evaluation_unit": raw.get(
                    "evaluation_unit", "Capped held-out frame sample set; native policy objective"
                ),
            },
            metrics={
                "final_native_eval_loss": rows[-1]["native_eval_loss"],
                "physical_success_rate": None,
            },
            validation_history=rows,
        )
    else:
        raise ValueError(
            "Unsupported evidence schema; supply a native physical or public-data validation report"
        )
    return result
