import json

import numpy as np
import pytest

from robopolicy.panda_transfer import Policy, features


def test_review_verifies_archives_before_loading(tmp_path):
    from robopolicy.panda_review import _trace

    recording = tmp_path / "stale.npz"
    recording.write_bytes(b"changed")
    with pytest.raises(ValueError, match="digest"):
        _trace(recording, {"sha256": "0" * 64})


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
