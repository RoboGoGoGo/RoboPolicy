"""Local policy learning, public data, model releases and reproducible evaluation."""

import argparse
import json
import os
import sys

from . import __version__


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "panda":
        from .panda_transfer import main as panda_main

        return panda_main(argv[1:])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", action="version", version=f"robopolicy {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("panda", help="Collect, replay, train and compare Panda transfer policies")
    sub.add_parser("formats", help="Show shared data formats, storage locations and import routes")
    sub.add_parser("policies", help="List policy families, training recipes and their scope")
    o = sub.add_parser("online", help="Learn robot policies directly from simulator interaction")
    operations = o.add_subparsers(dest="operation", required=True)
    t = operations.add_parser("train")
    choice = t.add_mutually_exclusive_group()
    choice.add_argument("--config", help="TaskConfig or versioned online request JSON")
    choice.add_argument("--preset", help="Native RoboGoGoGo manipulation scene ID")
    t.add_argument("--resume", help="Verified previous run or native online checkpoint")
    t.add_argument("--output", required=True)
    t.add_argument("--algorithm", choices=["sac", "tdmpc2"])
    t.add_argument("--steps", type=int)
    t.add_argument("--workers", type=int)
    t.add_argument("--seed", type=int)
    t.add_argument("--device", choices=["cpu", "cuda", "auto"])
    t.add_argument("--eval-seeds", type=int, nargs="+")
    t.add_argument("--dry-run", action="store_true")
    e = operations.add_parser("evaluate")
    e.add_argument("--artifact", required=True)
    e.add_argument("--output", required=True)
    e.add_argument("--seeds", type=int, nargs="+")
    p = sub.add_parser("assets", help="Inspect/download pinned simulator meshes and textures")
    assets = p.add_subparsers(dest="operation", required=True)
    for operation in ("inspect", "download"):
        a = assets.add_parser(operation)
        a.add_argument("--benchmark", choices=["libero"], default="libero")
        if operation == "download":
            a.add_argument("--output", required=True)
            a.add_argument("--max-gb", type=float, default=0.6)
    p = sub.add_parser(
        "reproduce", help="Re-evaluate a public checkpoint against its published protocol"
    )
    p.add_argument("--benchmark", choices=["diffusion-pusht", "smolvla-libero"], required=True)
    p.add_argument(
        "--suite", choices=["libero_spatial", "libero_object", "libero_goal", "libero_10"]
    )
    p.add_argument("--task-ids", type=int, nargs="+")
    p.add_argument("--model-assets")
    p.add_argument("--sim-assets")
    p.add_argument(
        "--tf32",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable TF32 (matches the historical PushT evaluator); --no-tf32 disables it",
    )
    p.add_argument("--model", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--python")
    p.add_argument("--episodes", type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--dry-run", action="store_true")
    p = sub.add_parser("model", help="Inspect/download pinned public native weights and assets")
    models = p.add_subparsers(dest="operation", required=True)
    m = models.add_parser(
        "pi05-tokenizer",
        help="Download pinned public OpenPI tokenizer and build portable native assets",
    )
    m.add_argument("--output", required=True)
    for operation in ("inspect", "download"):
        m = models.add_parser(operation)
        m.add_argument("--repo-id", required=True)
        m.add_argument("--revision")
        m.add_argument("--assets-only", action="store_true")
        if operation == "download":
            m.add_argument("--output", required=True)
            m.add_argument("--max-gb", type=float, default=2)
    p = sub.add_parser(
        "release", help="Prepare portable model releases and connect them to simulation"
    )
    rel = p.add_subparsers(dest="operation", required=True)
    p = rel.add_parser("prepare")
    p.add_argument("--artifact", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--evidence", required=True)
    p.add_argument("--model-id", required=True)
    p.add_argument("--version", required=True)
    p.add_argument("--license", required=True)
    p = rel.add_parser("verify")
    p.add_argument("--release", required=True)
    p = rel.add_parser("workflow")
    p.add_argument("--release", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--python")
    p.add_argument("--evaluation", action="store_true")
    p = rel.add_parser(
        "package", help="Export a portable workbench package with the independent SDK"
    )
    p.add_argument("--release", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--id", dest="identity", required=True)
    p.add_argument("--version", dest="package_version", default="0.1.0")
    p.add_argument("--kind", choices=["workflow", "environment", "policy"], default="workflow")
    p.add_argument(
        "--archive", action="store_true", help="Write a portable ZIP instead of a directory"
    )
    p.add_argument("--evaluation", action="store_true")
    p = rel.add_parser("publish")
    p.add_argument("--release", required=True)
    p.add_argument("--repo-id", required=True)
    p.add_argument("--private", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p = rel.add_parser("fetch")
    p.add_argument("--repo-id", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--revision", default="main")
    p.add_argument("--max-gb", type=float, default=2.0)
    p.add_argument("--cache-dir")
    p = sub.add_parser("results", help="Build a scoped model/evidence catalog")
    p.add_argument("--root", required=True)
    p.add_argument("--output", required=True)
    p = sub.add_parser("upstream", help="Train using an established external framework")
    up = p.add_subparsers(dest="operation", required=True)
    up.add_parser("recipes")
    e = up.add_parser(
        "import-checkpoint", help="Import an external native robomimic checkpoint safely"
    )
    e.add_argument("--checkpoint", required=True)
    e.add_argument("--output", required=True)
    e = up.add_parser("evaluate")
    e.add_argument("--artifact", required=True)
    e.add_argument("--output", required=True)
    e.add_argument("--python")
    e.add_argument("--steps", type=int, default=400)
    e.add_argument("--seeds", type=int, nargs="+", default=list(range(200000, 200020)))
    e.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    e = up.add_parser("export-workflow")
    e.add_argument("--artifact", required=True)
    e.add_argument("--output", required=True)
    e.add_argument("--python")
    e.add_argument("--seeds", type=int, nargs="+")
    e.add_argument("--steps", type=int)
    e.add_argument(
        "--evaluation", help="Native evaluation JSON; preserve its exact seeds and step cap"
    )
    u = up.add_parser("train")
    u.add_argument("--recipe", required=True)
    u.add_argument("--dataset", required=True)
    u.add_argument("--output", required=True)
    u.add_argument("--python")
    u.add_argument("--steps", type=int)
    u.add_argument("--batch-size", type=int)
    u.add_argument("--seed", type=int)
    u.add_argument("--device", choices=["auto", "cpu", "cuda"])
    u.add_argument("--dry-run", action="store_true")
    u.add_argument("--pretrained", help="Verified public native model download directory")
    u.add_argument("--model-assets", help="Verified tokenizer/VLM configuration asset download")
    u.add_argument(
        "--init-release", help="Verified downloaded release to fine-tune (new optimizer)"
    )
    p = sub.add_parser(
        "dataset", help="Inspect/download public LeRobot datasets; no simulator required"
    )
    ds = p.add_subparsers(dest="operation", required=True)
    d = ds.add_parser(
        "inspect-local",
        help="Verify generated native episodes, outcomes, splits and training inputs",
    )
    d.add_argument("directory")
    d = ds.add_parser("download-file", help="Download a public native robomimic HDF5 dataset")
    d.add_argument("--repo-id", required=True)
    d.add_argument("--filename", required=True)
    d.add_argument("--output", required=True)
    d.add_argument("--revision")
    d.add_argument("--cache-dir")
    d.add_argument("--max-gb", type=float, default=2.0)
    for operation in ("inspect", "download"):
        d = ds.add_parser(operation)
        d.add_argument("--repo-id", required=True)
        d.add_argument("--revision")
        d.add_argument("--cache-dir")
        if operation == "download":
            d.add_argument("--output", required=True)
            d.add_argument("--max-gb", type=float, default=2.0)
            d.add_argument("--metadata-only", action="store_true")
    p = sub.add_parser("doctor")
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("experiment")
    p.add_argument("--output", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--train-layouts", type=int, default=256)
    p.add_argument("--validation-layouts", type=int, default=32)
    p.add_argument("--layouts", type=int, default=32)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p = sub.add_parser("collect")
    p.add_argument("--output", required=True)
    p.add_argument("--train-layouts", type=int, default=256)
    p.add_argument("--validation-layouts", type=int, default=32)
    p.add_argument("--size", type=int, default=64)
    p = sub.add_parser("train", help="Train a native recipe or the GoalBC reference example")
    p.add_argument("--recipe", help="Built-in recipe or JSON; defaults to goalbc-color-reach")
    p.add_argument("--python", help="Python executable in the chosen native backend environment")
    p.add_argument("--init-release", help="Verified release for weight initialization")
    p.add_argument("--pretrained", help="Verified public native model download directory")
    p.add_argument("--model-assets", help="Verified tokenizer/VLM configuration asset download")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--dataset", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--steps", type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--learning-rate", type=float)
    p.add_argument("--seed", type=int)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"])
    p.add_argument("--checkpoint-every", type=int)
    p.add_argument("--resume")
    p = sub.add_parser("evaluate")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--layouts", type=int, default=32)
    p.add_argument("--seed-start", type=int, default=200000)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument(
        "--modes",
        nargs="+",
        choices=["goal", "fixed-red", "swapped"],
        default=["goal", "fixed-red", "swapped"],
    )
    p.add_argument("--allow-seen-seeds", action="store_true")
    p = sub.add_parser("evaluate-native", help="Evaluate GoalBC on its exact generated native task")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--layouts", type=int, default=3)
    p.add_argument("--seed-start", type=int, default=200000)
    p.add_argument("--max-steps", type=int, default=400)
    p.add_argument("--instruction")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--allow-seen-seeds", action="store_true")
    p = sub.add_parser("serve")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p = sub.add_parser("export-workflow")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--color", choices=["red", "blue"], default="red")
    p.add_argument(
        "--dataset", help="Exact generated dataset; binds its native task instead of ColorReach"
    )
    p.add_argument("--instruction")
    p.add_argument("--max-steps", type=int, default=400)
    p.add_argument("--python")
    args = vars(parser.parse_args(argv))
    command = args.pop("command")
    if sys.platform.startswith("linux"):
        os.environ.setdefault("MUJOCO_GL", "egl")
    try:
        if command == "assets":
            from .libero import download_simulator_assets, inspect_simulator_assets

            operation = args.pop("operation")
            print(
                json.dumps(
                    {"inspect": inspect_simulator_assets, "download": download_simulator_assets}[
                        operation
                    ](**args),
                    indent=2,
                )
            )
        elif command == "reproduce":
            from .reproduction import reproduce_benchmark

            print(json.dumps(reproduce_benchmark(**args), indent=2))
        elif command == "online":
            from .online_cli import run

            print(json.dumps(run(**args), indent=2))
        elif command == "model":
            from .pretrained import download_pretrained, inspect_pretrained

            operation = args.pop("operation")
            if operation == "pi05-tokenizer":
                from .pi05_tokenizer import download_tokenizer

                result = download_tokenizer(**args)
            else:
                result = {"inspect": inspect_pretrained, "download": download_pretrained}[
                    operation
                ](**args)
            print(json.dumps(result, indent=2))
        elif command == "policies":
            from .training import policy_catalog

            print(json.dumps(policy_catalog(), indent=2))
        elif command == "formats":
            from .packages import format_reference

            print(json.dumps(format_reference(), indent=2))
        elif command == "release":
            from .packages import release_package
            from .release_hub import fetch_release, publish_release
            from .releases import prepare_release, release_workflow, verify_release

            operation = args.pop("operation")
            if operation == "verify":
                result = verify_release(args["release"])
            else:
                result = {
                    "prepare": prepare_release,
                    "workflow": release_workflow,
                    "publish": publish_release,
                    "fetch": fetch_release,
                    "package": release_package,
                }[operation](**args)
            print(json.dumps(result, indent=2))
        elif command == "results":
            from .catalog import catalog_results

            print(json.dumps(catalog_results(**args), indent=2))
        elif command == "upstream":
            from .upstream import evaluate_upstream, recipes, train_upstream

            operation = args.pop("operation")
            if operation == "import-checkpoint":
                from .robomimic_backend import import_checkpoint

                result = import_checkpoint(**args)
            elif operation == "export-workflow":
                from .interop import export_native_workflow

                result = export_native_workflow(**args)
            else:
                function = {
                    "recipes": recipes,
                    "train": train_upstream,
                    "evaluate": evaluate_upstream,
                }[operation]
                result = function(**args)
            print(json.dumps(result, indent=2))
        elif command == "dataset":
            from .hub import download_dataset, download_file, inspect_dataset

            operation = args.pop("operation")
            if operation == "inspect-local":
                from robogogogo.workbench.datasets import inspect_dataset as inspect_local

                function = inspect_local
            else:
                function = {
                    "inspect": inspect_dataset,
                    "download": download_dataset,
                    "download-file": download_file,
                }[operation]
            result = function(**args)
            print(json.dumps(result, indent=2))
        elif command == "doctor":
            import importlib.util

            import torch

            report = {
                "robopolicy": __version__,
                "torch": str(torch.__version__),
                "cuda_available": torch.cuda.is_available(),
                "simulation_installed": all(
                    importlib.util.find_spec(name) is not None
                    for name in ("robogogogo", "mujoco", "gymnasium")
                ),
                "scope": "Package availability only. Collect a small dataset to check actual rendering/physics.",
            }
            print(
                json.dumps(report, indent=2)
                if args["json"]
                else "\n".join(f"{k}: {v}" for k, v in report.items())
            )
        elif command == "experiment":
            from .experiment import experiment

            experiment(**args)
        elif command == "collect":
            from .benchmark import collect

            result = collect(**args)
            print(
                f"[collect] Complete: {len(result['episodes'])} episodes; teacher success {result['teacher_success_rate']:.3f}"
            )
        elif command == "train":
            from .training import train_policy

            print(json.dumps(train_policy(**args), indent=2, default=str))
        elif command == "evaluate-native":
            from .native_evaluate import evaluate_native

            result = evaluate_native(**args)
            print(json.dumps(result, indent=2))
            if result["errors"]:
                return 1
        elif command == "evaluate":
            from .evaluate import evaluate

            evaluate(**args)
        elif command == "serve":
            from .bridge import serve

            serve(**args)
        elif command == "export-workflow":
            from .bridge import export_workflow

            export_workflow(**args)
            print(f"Workflow written to {args['output']}")
    except (ValueError, OSError, RuntimeError, ImportError, FloatingPointError) as error:
        print(f"robopolicy: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
