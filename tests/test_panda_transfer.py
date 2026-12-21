import json

import numpy as np
import pytest

from robopolicy.panda_transfer import Policy, features


def test_verify_needs_both_controllers_on_every_test_start():
    from robopolicy.panda_verify import _schedule

    cases = [{"id": split, "layout": {}, "split": split} for split in ("train", "test")]
    doc = {
        "config": {"cases": cases, "goals": {"still": "Keep still."}},
        "episodes": {"test-still": {"start": "abc"}},
    }
    rows = [
        {"case": "test", "goal": "still", "policy": name, "start": "abc"}
        for name in ("rgb", "mean")
    ]
    assert _schedule(doc, {"trials": rows}) == {"test": {}}
    for bad in (rows[:1], rows * 2, [rows[0], dict(rows[1], case="train")]):
        with pytest.raises(ValueError, match="trials"):
            _schedule(doc, {"trials": bad})
    with pytest.raises(ValueError, match="start"):
        _schedule(doc, {"trials": [rows[0], dict(rows[1], start="def")]})


def test_review_verifies_archives_before_loading(tmp_path):
    from robopolicy.panda_review import _trace

    recording = tmp_path / "stale.npz"
    recording.write_bytes(b"changed")
    with pytest.raises(ValueError, match="digest"):
        _trace(recording, {"sha256": "0" * 64})


@pytest.mark.parametrize("multi", [False, True])
def test_verify_finds_transient_rotation_and_load_on_any_package(multi):
    from robopolicy.panda_verify import _differences

    shape = (3, 2) if multi else (3,)
    pos, rot, force = (
        ("body_position", "body_rotation", "body_forces")
        if multi
        else ("object", "rotation", "forces")
    )
    original = {
        pos: np.zeros((*shape, 3)),
        rot: np.tile(np.eye(3), (*shape, 1, 1)),
        force: np.zeros((*shape, 4)),
    }
    fine = {k: v.copy() for k, v in original.items()}
    index = (1, 1) if multi else 1
    fine[pos][index] = [0.003, 0.004, 0]
    fine[rot][index] = np.diag([-1.0, -1.0, 1.0])
    fine[force][index] = [2, 3, 100, 100]
    assert _differences(original, fine) == pytest.approx(
        {
            "max_position_difference_m": 0.005,
            "final_position_difference_m": 0.0,
            "max_rotation_difference_rad": np.pi,
            "max_pad_load_difference_N": 3.0,
        }
    )


def test_requested_color_tracks_side_swaps():
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    image[14:18, 14:18] = [255, 70, 90]
    image[10:16, 1:7] = [25, 119, 255]
    image[10:16, 25:31] = [255, 125, 17]
    mirrored = image[:, ::-1]
    assert features(image, "blue")[2] < features(image, "orange")[2]
    assert features(mirrored, "blue")[2] > features(mirrored, "orange")[2]


def test_visual_inputs_change_with_target_and_object():
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    image[45:50, 45:50] = [255, 70, 90]
    image[30:40, 5:20] = [25, 119, 255]
    image[32:42, 82:94] = [255, 125, 17]
    a, b = features(image, "blue"), features(image, "orange")
    np.testing.assert_array_equal(a[:2], b[:2])
    assert a[2] < b[2]
    image[45:50, 45:50] = 0
    with pytest.raises(ValueError, match="missing"):
        features(image, "blue")


def test_selects_both_requested_regions_and_rejects_missing_package():
    image = np.zeros((40, 40, 3), dtype=np.uint8)
    image[4:9, 15:20] = [255, 70, 90]
    image[24:29, 14:19] = [30, 205, 65]
    image[10:16, 1:7] = [25, 119, 255]
    image[10:16, 31:37] = [255, 125, 17]
    red = features(image, "red-blue")
    green = features(image, "green-blue")
    orange = features(image, "green-orange")
    np.testing.assert_array_equal(red[2:], green[2:])
    np.testing.assert_array_equal(green[:2], orange[:2])
    assert red[1] < green[1] and green[2] < orange[2]
    image[24:29, 14:19] = 0
    with pytest.raises(ValueError, match="missing"):
        features(image, "green-blue")


def test_policy_rejects_unsupported_text_and_uses_still_without_detection(tmp_path):
    path = tmp_path / "policy.json"
    path.write_text(
        json.dumps(
            {
                "schema": "robopolicy.panda-transfer.v1",
                "instructions": {"still": "Keep still."},
                "means": {"still": [[0.3, 0, 0.5, 0]]},
            }
        )
    )
    policy = Policy(path)
    assert policy.predict(None, "Keep still.").shape == (1, 4)
    with pytest.raises(ValueError, match="vocabulary"):
        policy.predict(None, "Move the box")


def test_transfer_checks_recordings_without_scenario(tmp_path, monkeypatch):
    import sys

    pytest.importorskip("robophysics")
    from robopolicy.panda_transfer import evaluate, train
    from robopolicy.panda_verify import verify

    monkeypatch.setitem(sys.modules, "roboscenario", None)
    (tmp_path / "manifest.json").write_text('{"config":{"schema":"unknown"},"episodes":{}}')
    checkpoint = tmp_path / "policy.json"
    with pytest.raises(ValueError, match="Unsupported episode contract"):
        train(tmp_path, checkpoint)
    with pytest.raises(ValueError, match="Unsupported episode contract"):
        evaluate(tmp_path, checkpoint, tmp_path / "evaluation")
    with pytest.raises(ValueError, match="refinement"):
        verify(tmp_path, factor=3)
    assert not checkpoint.exists()
