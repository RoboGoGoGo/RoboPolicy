import pytest
import torch

from robopolicy.kitchen_landmarks import KitchenLandmarks


def test_multiview_contact_predictions_include_unit_directions():
    model = KitchenLandmarks(36, 3)
    images = torch.randn(2, 3, 3, 48, 48)
    proprio = torch.randn(2, 36)
    position, front = model(images, proprio)
    assert position.shape == front.shape == (2, 3)
    torch.testing.assert_close(front.norm(dim=1), torch.ones(2))
    assert not torch.equal(position, model(images.roll(1, dims=0), proprio)[0])
    with pytest.raises(ValueError, match="declared native view set"):
        model(images[:, :2], proprio)


def test_proprioception_control_does_not_read_images():
    model = KitchenLandmarks(12, 3, vision=False)
    state = torch.randn(3, 12)
    first, _ = model(None, state)
    second, _ = model(torch.zeros(3, 3, 3, 24, 24), state)
    torch.testing.assert_close(first, second)
