"""Exercise real car learning, portable export and independent CPU inference."""

import json

import numpy as np
import pytest

pytest.importorskip("stable_baselines3")
pytest.importorskip("robogogogo")


def test_car_train_export_and_reject_changed_checkpoint(tmp_path):
    from robogogogo.workbench.car import task_config
    from robogogogo.workbench.car_policy import CarPolicy
    from robogogogo_sdk.online import training_request

    from robopolicy.car import export
    from robopolicy.online import checkpoint_folder, train

    request = training_request(
        task_config().to_dict(),
        steps=100,
        workers=1,
        seed=11,
        batch_size=16,
        buffer_size=200,
        learning_starts=20,
        net_arch=[16, 16],
        normalize=False,
        eval_every=100,
        checkpoint_every=100,
        eval_seeds=[200000],
    )
    root = tmp_path / "learning"
    train(request, root)
    output = tmp_path / "export" / "car-policy.json"
    result = export(root, output)
    assert result["parity_probes"] == 100
    policy = CarPolicy.load(output)
    assert policy.value["checkpoint_sha256"] == result["checkpoint_sha256"]
    assert np.isfinite(policy.predict([1, 0.2, 1.5])).all()
    assert policy.config.kwargs["stop_distance_m"] == 0.45
    assert "camera-rover" in policy.value["training_backend_version"]
    assert "MuJoCo" in policy.value["training_task_metadata"]["simulation"]
    sources = json.loads((root / "training-source.json").read_text())
    assert sources["robogogogo.car_physics"] and sources["robogogogo.car_model"]
    with pytest.raises(ValueError, match="fresh"):
        export(root, output)
    value = json.loads(output.read_text())
    value["stop_distance_m"] = 0.6
    with pytest.raises(ValueError, match="identity"):
        CarPolicy(value)
    folder = checkpoint_folder(root)
    (folder / "model.safetensors").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        export(root, tmp_path / "bad-policy.json")
