import torch

from robopolicy.kitchen_attention import AttentiveKitchenBC


def test_attentive_kitchen_backbone_backpropagates_from_all_public_inputs():
    torch.manual_seed(7)
    model = AttentiveKitchenBC(68, 12, 3, chunk=5, intents=5)
    pictures = torch.rand(2, 3, 3, 96, 96, requires_grad=True)
    proprio = torch.rand(2, 68, requires_grad=True)
    instructions = torch.tensor([3, 4])
    output = model(pictures, proprio, instructions)
    assert output.shape == (2, 5, 12)
    assert torch.isfinite(output).all()
    output.square().mean().backward()
    assert pictures.grad.abs().sum() > 0
    assert proprio.grad.abs().sum() > 0
    assert model.goal.weight.grad[[3, 4]].abs().sum() > 0
    assert sum(weight.numel() for weight in model.parameters()) < 400_000
