import pytest
import torch

from robopolicy.artifacts import read_json, write_json
from robopolicy.releases import prepare_release, release_workflow, verify_release
from robopolicy.results import normalize_evidence, wilson_interval
from robopolicy.robomimic_backend import load_native_checkpoint, verified_checkpoint


def prepare(source, output):
    return prepare_release(
        source[0],
        output,
        evidence=source[1],
        model_id="test-model",
        version="0.1.0",
        license="apache-2.0",
    )


def test_portable_release_keeps_only_inference_weights(release_source, tmp_path):
    output = tmp_path / "release"
    prepare(release_source, output)
    release = verify_release(output)
    assert not list(output.rglob("*.pth"))
    assert release["workbench_status"] == "supported"
    native = load_native_checkpoint(verified_checkpoint(output)[2])
    assert set(native["model"]) == {"nets"}
    torch.testing.assert_close(native["model"]["nets"]["policy.w"], torch.tensor([1.0, 2.0]))
    assert "/training-host" not in (output / "native-metadata.json").read_text()
    assert (
        read_json(output / "results/evaluation.json")["metrics"]["known_outcome_success_rate"]
        == 0.5
    )
    assert "model-index:" in (output / "README.md").read_text()


def test_mismatched_evidence_cannot_be_attached_to_model(release_source, tmp_path):
    report = read_json(release_source[1])
    report["checkpoint_sha256"] = "b" * 64
    write_json(release_source[1], report)
    output = tmp_path / "release"
    with pytest.raises(ValueError, match="different checkpoint"):
        prepare(release_source, output)
    assert not output.exists()
    assert not list(tmp_path.glob(".pending-*"))


def test_release_tampering_and_unlisted_files_are_rejected(release_source, tmp_path):
    output = tmp_path / "release"
    prepare(release_source, output)
    (output / "private.log").write_text("must not upload this")
    with pytest.raises(ValueError, match="Unlisted"):
        verify_release(output)
    (output / "private.log").unlink()
    with (output / "model.safetensors").open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="changed"):
        verify_release(output)


def test_moved_release_generates_local_workflow_without_changing_bundle(release_source, tmp_path):
    old = tmp_path / "release"
    prepare(release_source, old)
    moved = tmp_path / "moved"
    old.rename(moved)
    graph = release_workflow(
        moved, tmp_path / "workflow.json", python="/some/venv/bin/python", evaluation=True
    )
    assert graph["nodes"][0]["parameters"]["config"]["kwargs"]["definition"] == str(
        moved / "environment.json"
    )
    assert graph["nodes"][3]["parameters"]["seeds"] == [0, 1]
    verify_release(moved)
    with pytest.raises(ValueError, match="outside"):
        release_workflow(moved, moved / "workflow.json")


def test_unknown_physical_outcomes_remain_unknown(release_source):
    report = read_json(release_source[1])
    report["trials"][1]["success"] = None
    write_json(release_source[1], report)
    normalized = normalize_evidence(
        release_source[1], source_checkpoint_sha256=report["checkpoint_sha256"]
    )
    assert normalized["metrics"]["unknown_outcomes"] == 1
    assert normalized["metrics"]["known_outcomes"] == 1
    assert normalized["metrics"]["success_rate"] == 0.5
    assert normalized["metrics"]["known_outcome_success_rate"] == 1
    assert normalized["metrics"]["wilson_95_interval"] == pytest.approx(wilson_interval(1, 2))
    assert normalized["metrics"]["known_outcome_wilson_95_interval"] == pytest.approx(
        wilson_interval(1, 1)
    )
    assert wilson_interval(0, 0) is None
    lo, hi = wilson_interval(19, 20)
    assert 0.76 < lo < 0.77 and 0.99 < hi < 1


def test_iql_export_preserves_code_provenance_and_learning_method(release_source, tmp_path):
    from robopolicy.artifacts import sha256

    root, evidence_path = release_source
    native = load_native_checkpoint(root / "model.pth")
    native["algo_name"] = "iql"
    torch.save(native, root / "model.pth")
    metadata = read_json(root / "external-checkpoint.json")
    metadata.update(
        checkpoint_sha256=sha256(root / "model.pth"),
        training_code={"source_sha256": "c" * 64, "git_revision": "d" * 40, "git_dirty": False},
        training_seed=7,
        training_device="cpu",
        recipe_sha256="e" * 64,
    )
    write_json(root / "external-checkpoint.json", metadata)
    evidence = read_json(evidence_path)
    evidence["checkpoint_sha256"] = metadata["checkpoint_sha256"]
    write_json(evidence_path, evidence)
    output = tmp_path / "release"
    prepare(release_source, output)
    provenance = read_json(output / "provenance.json")
    assert provenance["learning_method"] == "offline-rl"
    assert provenance["training_code"] == metadata["training_code"]
    assert provenance["training_seed"] == 7
    assert provenance["recipe_sha256"] == "e" * 64
    card = (output / "README.md").read_text()
    assert "tags: [robotics, offline-rl, robopolicy]" in card
    assert "original training-code Git revision was not captured" not in card


@pytest.mark.parametrize("policy_type", ["diffusion", "smolvla"])
def test_lerobot_release_keeps_native_files_and_offline_evidence(tmp_path, policy_type):
    from safetensors.torch import save_file

    from robopolicy.artifacts import sha256

    root = tmp_path / "diffusion"
    checkpoint = root / "pretrained"
    checkpoint.mkdir(parents=True)
    save_file({"test.weight": torch.ones(2)}, checkpoint / "model.safetensors")
    write_json(checkpoint / "config.json", {"type": policy_type, "device": "cpu"})
    write_json(checkpoint / "policy_preprocessor.json", {"steps": []})
    write_json(checkpoint / "train_config.json", {"steps": 2, "policy": {"type": policy_type}})
    write_json(
        root / "external-checkpoint.json",
        {
            "format": "lerobot-pretrained",
            "checkpoint": "pretrained",
            "policy_type": policy_type,
            "backend_version": "0.7.0",
            "language_conditioned": policy_type == "smolvla",
            "dataset": {"repo_id": "example/data", "revision": "a" * 40, "license": "apache-2.0"},
            "files": {p.name: sha256(p) for p in checkpoint.iterdir()},
        },
    )
    if policy_type == "smolvla":
        assets = root / "model-assets"
        assets.mkdir()
        write_json(assets / "config.json", {"model_type": "smolvlm"})
        metadata = read_json(root / "external-checkpoint.json")
        metadata["model_assets"] = {
            "path": "model-assets",
            "source": {"downloaded_files": {"config.json": sha256(assets / "config.json")}},
        }
        write_json(root / "external-checkpoint.json", metadata)
        (checkpoint / "tokenizer").mkdir()
        write_json(checkpoint / "tokenizer/tokenizer.json", {"vocab": []})
        metadata["files"]["tokenizer/tokenizer.json"] = sha256(
            checkpoint / "tokenizer/tokenizer.json"
        )
        write_json(root / "external-checkpoint.json", metadata)
    evidence = tmp_path / "evidence.json"
    write_json(
        evidence,
        {
            "schema": "robopolicy-public-data-validation-v1",
            "model_sha256": sha256(checkpoint / "model.safetensors"),
            "train_episodes": [0],
            "validation_episodes": [1],
            "dataset": "example/data",
            "revision": "a" * 40,
            "steps": 2,
            "validation": [{"step": 2, "native_eval_loss": 1.1}],
            "evaluation_unit": "Held-out diffusion denoising objective",
        },
    )
    output = tmp_path / "release"
    prepare((root, evidence), output)
    assert verify_release(output)["workbench_status"] == "unpaired"
    report = read_json(output / "results/evaluation.json")
    assert report["metrics"]["physical_success_rate"] is None
    assert report["protocol"]["evaluation_unit"] == "Held-out diffusion denoising objective"
    assert policy_type in read_json(output / "provenance.json")["scope"]
    assert not (output / "train_config.json").exists()

    if policy_type == "smolvla":
        assert (output / "tokenizer/tokenizer.json").is_file()
        assert (output / "assets/vlm/config.json").is_file()
        assert read_json(output / "config.json")["vlm_model_name"] == "assets/vlm"
        assert "load_lerobot_policy" in (output / "README.md").read_text()


def test_release_workflow_preserves_nondefault_evaluation_budget(release_source, tmp_path):
    report = read_json(release_source[1])
    report["step_cap"] = 73
    report["trials"][1]["steps"] = 73
    write_json(release_source[1], report)
    release = tmp_path / "release"
    prepare(release_source, release)
    graph = release_workflow(release, tmp_path / "workflow.json", evaluation=True)
    assert graph["nodes"][3]["parameters"] == {"steps": 73, "seeds": [0, 1]}
    assert graph["nodes"][0]["parameters"]["config"]["max_steps"] == 73


def test_release_rejects_evidence_for_another_environment(release_source, tmp_path):
    report = read_json(release_source[1])
    report["environment_sha256"] = "f" * 64
    write_json(release_source[1], report)
    with pytest.raises(ValueError, match="different environment"):
        prepare(release_source, tmp_path / "release")
    assert not (tmp_path / "release").exists()


def test_all_unknown_outcomes_keep_the_requested_trial_interval(release_source):
    report = read_json(release_source[1])
    report["successes"] = 0
    for row in report["trials"]:
        row["success"] = None
    write_json(release_source[1], report)
    metrics = normalize_evidence(
        release_source[1], source_checkpoint_sha256=report["checkpoint_sha256"]
    )["metrics"]
    assert metrics["success_rate"] == 0
    assert metrics["known_outcome_success_rate"] is None
    assert metrics["wilson_95_interval"] == pytest.approx(wilson_interval(0, 2))
    assert metrics["known_outcome_wilson_95_interval"] is None


def test_errored_trial_cannot_count_as_success(tmp_path):
    evidence = tmp_path / "evidence.json"
    write_json(
        evidence,
        dict(
            schema="robopolicy-native-evaluation-v1",
            checkpoint_sha256="a" * 64,
            step_cap=10,
            successes=1,
            trials=[dict(seed=12, steps=1, success=True, error="timeout")],
        ),
    )
    with pytest.raises(ValueError, match="Invalid physical outcomes"):
        normalize_evidence(evidence, source_checkpoint_sha256="a" * 64)
