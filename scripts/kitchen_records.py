"""Read archived kitchen runs for the original RoboPolicy experiments.

The record checks are adapted from RoboScenario at
5e9c6c1affbb900d56334113fe600147b562e9d0 (Apache-2.0). They apply to
workbench episode archives only. Current scene recordings use robopolicy.sensor_data.
"""

import hashlib
import json
import re
from pathlib import Path

from robopolicy.artifacts import sha256

PLAN = "roboscenario-kitchen-plan-v1"
STAGE = re.compile(r"[a-z][a-z0-9_-]{0,63}")


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def verify_stages(payload, *, task, archive_sha256, steps):
    if (
        payload.get("schema") != "roboscenario-teacher-stages-v1"
        or payload.get("task") != task
        or payload.get("archive_sha256") != archive_sha256
        or payload.get("action_steps") != steps
    ):
        raise ValueError("Teacher stages do not match the recorded episode")
    segments = payload["segments"]
    cursor, previous = 0, None
    for segment in segments:
        label, first, stop = (segment[key] for key in ("stage", "first_action", "stop_action"))
        if (
            not isinstance(label, str)
            or not STAGE.fullmatch(label)
            or label == previous
            or type(first) is not int
            or type(stop) is not int
            or not cursor == first < stop <= steps
        ):
            raise ValueError("Teacher stages must form an ordered partition of actions")
        cursor, previous = stop, label
    if not steps or cursor != steps:
        raise ValueError("Teacher stages must cover exactly the recorded actions")
    return segments


def checkpoint_identity(path):
    model = json.loads((path / "checkpoint.json").read_text())
    if model["schema"] != "robopolicy-kitchen-bc-v1":
        raise ValueError("Expected a kitchen behavior-cloning checkpoint")
    checksum = sha256(path / "model.safetensors")
    if checksum != model["weights_sha256"]:
        raise ValueError("Checkpoint weights changed")
    sources = model["provenance"]["kept"]
    declared = {row["sha256"] for row in sources}
    fit = set(model["split"]["train"])
    validation = set(model["split"]["offline_layout_holdout"])
    if (
        not fit
        or not validation
        or len(sources) != len(declared)
        or (fit & validation)
        or (fit | validation) != declared
    ):
        raise ValueError("Checkpoint fit, validation and provenance disagree")
    fit_layouts = {row["layout"] for row in sources if row["sha256"] in fit}
    validation_layouts = {row["layout"] for row in sources if row["sha256"] in validation}
    if fit_layouts & validation_layouts or validation_layouts != set(model["validation_layouts"]):
        raise ValueError("Checkpoint fit and validation do not hold out entire floor plans")
    inherited = model.get("initialized_from", {})
    return {
        "weights_sha256": checksum,
        "seen_layouts": fit_layouts | validation_layouts | set(inherited.get("source_layouts", ())),
        "source_seeds": {row["seed"] for row in sources} | set(inherited.get("source_seeds", ())),
        "seen_styles": {row["style"] for row in sources} | set(inherited.get("source_styles", ())),
    }


def collect_training(directories, *, combine_locked_suites=False):
    from robogogogo.workbench.contracts import TaskConfig
    from robogogogo.workbench.episodes import Episode
    from robogogogo.workbench.lerobot_export import dataset_contract

    planned, kept, all_cases = set(), [], set()
    omitted = {"failed_or_incomplete": 0, "evaluation": 0}
    contract = None
    selected = []
    sources = []
    global_layouts = {"training": set(), "evaluation": set()}
    for directory in directories:
        root = Path(directory).resolve()
        plan = json.loads((root / "plan.json").read_text())
        summary = json.loads((root / "summary.json").read_text())
        plan_hash = digest(plan)
        if plan.get("schema") != PLAN or summary.get("plan_sha256") != plan_hash:
            raise ValueError(f"Unrecognized or altered generation plan in {root}")
        if planned and plan_hash not in planned and not combine_locked_suites:
            raise ValueError("Dataset sources must share one frozen suite and layout split")
        planned.add(plan_hash)
        groups = {g["id"]: g for g in plan["groups"]}
        layouts = {
            split: {r["layout"] for r in plan["suite"][f"{split}_rooms"]}
            for split in ("training", "evaluation")
        }
        if layouts["training"] & layouts["evaluation"]:
            raise ValueError("The planned holdout contains a training floor plan")
        for split in layouts:
            global_layouts[split].update(layouts[split])
        overlap = global_layouts["training"] & global_layouts["evaluation"]
        if overlap:
            raise ValueError(
                f"Floor plans cross suite training and evaluation splits: {sorted(overlap)}"
            )
        sources.append((root, plan, summary, groups, layouts, plan_hash))
    for root, plan, summary, groups, layouts, plan_hash in sources:
        if len(summary["episodes"]) == 0 or summary["successes"] != sum(
            r["success"] is True and r["error"] is None for r in summary["episodes"]
        ):
            raise ValueError(f"Generation counts disagree with episode ledger {root}")
        seeds = set(plan["suite"]["seeds"])
        for row in summary["episodes"]:
            group = groups[row["group"]]
            case = (row["group"], row["seed"])
            split = group["split"]
            if (
                case in all_cases
                or row["seed"] not in seeds
                or row["split"] != split
                or row["room"] != group["room"]
            ):
                raise ValueError(f"Duplicate or changed episode identity {case}")
            all_cases.add(case)
            if split != "training":
                omitted["evaluation"] += 1
                continue
            if row["error"] is not None or row["success"] is not True or not row["archive"]:
                omitted["failed_or_incomplete"] += 1
                continue
            archive = (root / row["archive"]).resolve()
            if not archive.is_relative_to(root) or sha256(archive) != row["archive_sha256"]:
                raise ValueError(f"Episode archive does not match its recorded bytes for {case}")
            episode = Episode(archive)
            stages = None
            if row.get("stages") is not None:
                declared = row["stages"]
                sidecar = (root / declared["file"]).resolve()
                if not sidecar.is_relative_to(root) or sha256(sidecar) != declared["sha256"]:
                    raise ValueError(f"Teacher stage sidecar changed for {case}")
                stages = verify_stages(
                    json.loads(sidecar.read_text()),
                    task=episode.spec.config.task,
                    archive_sha256=row["archive_sha256"],
                    steps=episode.steps,
                )
            if row.get("student_prefix") is not None:
                prefix = (root / row["student_prefix"]).resolve()
                if (
                    not prefix.is_relative_to(root)
                    or sha256(prefix) != row["student_prefix_sha256"]
                    or episode.manifest["policy"]["runtime"].get("student_prefix_sha256")
                    != row["student_prefix_sha256"]
                ):
                    raise ValueError(f"Recovery prefix receipt changed for {case}")
            config = episode.spec.config.to_dict()
            reference = group["config"]
            reference_contract = TaskConfig.from_dict(reference).to_dict()
            layout, style = reference["kwargs"]["layout_and_style_ids"][0]
            metadata = episode.spec.task_metadata
            if (
                any(
                    config[key] != reference_contract[key] for key in config if key != "instruction"
                )
                or episode.summary()["success"] is not True
                or episode.steps != row["steps"]
                or episode.manifest["seed"] != row["seed"]
                or layout not in layouts["training"]
                or metadata.get("layout_id") != layout
                or metadata.get("style_id") != style
                or metadata.get("privileged_state")
                or not episode.spec.camera_shapes
            ):
                raise ValueError(
                    f"Episode diverges from its planned public training contract for {case}"
                )
            current = dataset_contract(episode.spec)
            if contract is not None and current != contract:
                raise ValueError(
                    "Export distinct bodies and public observation contracts separately"
                )
            contract = current
            kept.append(archive)
            selected.append(
                {
                    "group": row["group"],
                    "seed": row["seed"],
                    "layout": layout,
                    "style": style,
                    "steps": episode.steps,
                    "sha256": row["archive_sha256"],
                    **(
                        {"stage_sha256": row["stages"]["sha256"], "stage_count": len(stages)}
                        if stages is not None
                        else {}
                    ),
                    **(
                        {"student_prefix_sha256": row["student_prefix_sha256"]}
                        if row.get("student_prefix") is not None
                        else {}
                    ),
                    **({"plan_sha256": plan_hash} if combine_locked_suites else {}),
                }
            )
    if not kept:
        raise ValueError("No verified successful training episodes")
    provenance = {
        "plan_sha256": next(iter(planned)) if len(planned) == 1 else None,
        "scheduled_source_cases": len(all_cases),
        "kept": selected,
        "omitted": omitted,
    }
    if combine_locked_suites:
        provenance["plan_sha256s"] = sorted(planned)
        provenance["layout_roles"] = {split: sorted(ids) for split, ids in global_layouts.items()}
    return kept, provenance
