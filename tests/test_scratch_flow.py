import pytest
import torch

from robopolicy.robot_text import build_vocabulary, encode
from robopolicy.scratch_flow import MOTION, SWITCH, TRAJECTORY_OFFSETS, ScratchFlow


def test_flow_training_and_native_shape():
    torch.set_num_threads(2)
    model = ScratchFlow(width=64, encoder_layers=1, decoder_layers=1)
    images = torch.zeros((2, 2, 3, 64, 64, 3), dtype=torch.uint8)
    proprio = torch.zeros((2, 2, 16))
    text = torch.ones((2, 128))
    actions = torch.zeros((2, 16, 12))
    actions[:, :, 4] = 1.0
    loss, motion, switch = model.loss(images, proprio, text, actions, torch.ones(2))
    assert all(torch.isfinite(x) for x in (loss, motion, switch))
    loss.backward()
    assert model.velocity.weight.grad is not None
    assert model.vision[0].weight.grad is not None
    model.eval()
    pred = model.sample(images, proprio, text, steps=2, generator=torch.Generator().manual_seed(7))
    assert pred.shape == (2, 16, 12)
    assert (pred[..., MOTION].abs() <= 1.0).all()
    assert ((pred[..., SWITCH] == 1.0) | (pred[..., SWITCH] == 0.0)).all()


def test_resnet_initialization_does_not_change_the_actor():
    torchvision = pytest.importorskip("torchvision")
    model = ScratchFlow(width=64, encoder_layers=1, decoder_layers=1, vision_kind="resnet18")
    weights = torchvision.models.resnet18(weights=None).state_dict()
    actor = {k: v.clone() for k, v in model.state_dict().items() if not k.startswith("vision.")}
    model.load_vision_weights(weights)
    torch.testing.assert_close(model.vision[0].weight, weights["conv1.weight"])
    for key, value in actor.items():
        torch.testing.assert_close(model.state_dict()[key], value, rtol=0, atol=0)


def test_ordered_language_keeps_verbs_in_order_and_masks_padding():
    vocab = {v: i for i, v in enumerate(build_vocabulary(["open then close", "close then open"]))}
    ids = torch.tensor([encode("open then close", vocab), encode("close then open", vocab)])
    model = ScratchFlow(
        width=64,
        encoder_layers=1,
        decoder_layers=1,
        vocabulary_size=len(vocab),
    )
    images = torch.zeros((2, 2, 3, 64, 64, 3), dtype=torch.uint8)
    states = torch.zeros((2, 2, 16))
    memory, padding = model.encode(images, states, ids)
    assert not torch.equal(memory[0], memory[1])
    assert padding[:, 5:32].all() and not padding[:, 32:].any()
    assert model.sample(images, states, ids, steps=1).shape == (2, 16, 12)


def test_direct_head_can_reuse_actor_shapes_and_runs_without_sampling():
    flow = ScratchFlow(width=64, encoder_layers=1, decoder_layers=1)
    direct = ScratchFlow(width=64, encoder_layers=1, decoder_layers=1, action_mode="regression")
    direct.load_state_dict(flow.state_dict(), strict=True)
    images = torch.zeros((2, 2, 3, 64, 64, 3), dtype=torch.uint8)
    states = torch.zeros((2, 2, 16))
    text = torch.ones((2, 128))
    actions = torch.zeros((2, 16, 12))
    direct.loss(images, states, text, actions, torch.ones(2))[0].backward()
    assert direct.velocity.weight.grad is not None
    direct.eval()
    seed_a, seed_b = (torch.Generator().manual_seed(i) for i in (8, 11))
    actual = direct.sample(images, states, text, steps=1, generator=seed_a)
    other = direct.sample(images, states, text, steps=8, generator=seed_b)
    torch.testing.assert_close(actual, other, rtol=0, atol=0)


def test_fine_wrist_preserves_external_views_and_action_contract():
    model = ScratchFlow(width=64, encoder_layers=1, decoder_layers=1, wrist_grid=8, image_size=96)
    images = torch.zeros((1, 2, 3, 96, 96, 3), dtype=torch.uint8)
    states = torch.zeros((1, 2, 16))
    text = torch.ones((1, 128))
    memory, padding = model.encode(images, states, text)
    assert memory.shape == (1, 1 + 2 + 2 * (2 * 16 + 64), 64)
    assert padding is None
    model.loss(images, states, text, torch.zeros((1, 16, 12)), torch.ones(2))[0].backward()
    assert model.wrist_spatial.grad is not None
    assert model.sample(images, states, text, steps=1).shape == (1, 16, 12)


def test_action_effect_head_masks_missing_future_observations():
    model = ScratchFlow(width=64, encoder_layers=1, decoder_layers=1, effect_head=True,
                        action_mode="regression")
    images = torch.zeros((1, 2, 3, 64, 64, 3), dtype=torch.uint8)
    states = torch.zeros((1, 2, 16))
    text = torch.ones((1, 128))
    args = (images, states, text, torch.zeros((1, 16, 12)), torch.ones(2))
    valid = torch.tensor([[True, False]])
    first = torch.zeros((1, 2, 3))
    second = first.clone()
    second[:, 1, :] = 100.
    lhs = model.loss(*args, effects=(first, valid), effect_weight=.3)[0]
    rhs = model.loss(*args, effects=(second, valid), effect_weight=.3)[0]
    torch.testing.assert_close(lhs, rhs, rtol=0, atol=0)
    lhs.backward()
    assert model.effect.weight.grad.abs().sum() > 0
    actions, effects = model.sample(images, states, text, with_effects=True)
    assert actions.shape == (1, 16, 12) and effects.shape == (1, 2, 3)


def test_rebasing_regression_scales_preserves_unclamped_physical_policy():
    model = ScratchFlow(width=64, encoder_layers=1, decoder_layers=1, action_mode="regression")
    model.eval()
    images = torch.zeros((2, 2, 3, 64, 64, 3), dtype=torch.uint8)
    states = torch.linspace(-0.6, 0.6, 2*2*16).reshape(2, 2, 16)
    text = torch.ones((2, 128))
    original = model.sample(images, states, text)
    model.rebase_regression_normalizers(torch.linspace(-.2,.2,16),torch.linspace(.5,1.5,16),
                                       torch.linspace(-.1,.1,10),torch.linspace(.8,1.2,10))
    torch.testing.assert_close(model.sample(images, states, text), original, atol=2e-6, rtol=1e-5)


def test_predicted_contact_token_conditions_actions_without_future_inputs():
    model = ScratchFlow(width=64, encoder_layers=1, decoder_layers=1, action_mode="regression",
                        vocabulary_size=12, contact_head=True, effect_head=True)
    images = torch.zeros((2, 2, 3, 64, 64, 3), dtype=torch.uint8)
    states = torch.zeros((2, 2, 16))
    text = torch.zeros((2, 32), dtype=torch.long)
    text[:, :2] = torch.tensor([2, 3])
    contact = (torch.tensor([1, 2]), torch.tensor([[.1, 0., 0.], [0., .1, 0.]]),
               torch.tensor([True, False]), torch.ones(3))
    result = model.loss(images, states, text, torch.zeros((2, 16, 12)), torch.ones(2),
                        contact=contact, contact_weight=.2)
    result[0].backward()
    assert model.contact_query.grad.abs().sum() > 0
    assert model.contact_memory.weight.grad.abs().sum() > 0
    assert model.contact_delta.weight.grad.abs().sum() > 0
    actions, effects, contact = model.sample(images, states, text, with_effects=True, with_contact=True)
    assert actions.shape == (2, 16, 12) and effects.shape == (2, 2, 3)
    assert contact[0].shape == contact[1].shape == (2, 3)


def test_resolution_rehearsal_reuses_the_same_actor_weights():
    model = ScratchFlow(width=64, encoder_layers=1, decoder_layers=1, image_size=96,
                        flexible_sizes=True, action_mode="regression")
    ordinary = ScratchFlow(width=64, encoder_layers=1, decoder_layers=1, image_size=96,
                           action_mode="regression")
    assert sum(p.numel() for p in ordinary.parameters()) == sum(p.numel() for p in model.parameters())
    model.load_state_dict(ordinary.state_dict(), strict=True)
    state = torch.zeros((1, 2, 16))
    text = torch.ones((1, 128))
    for side in (64, 96):
        images = torch.zeros((1, 2, 3, side, side, 3), dtype=torch.uint8)
        assert model.sample(images, state, text).shape == (1, 16, 12)


def test_trajectory_tokens_use_egocentric_motion_without_absolute_kitchen_position():
    model = ScratchFlow(width=64, encoder_layers=1, decoder_layers=1, long_history=True)
    history = torch.zeros((1, len(TRAJECTORY_OFFSETS), 16))
    history[..., 6] = 1.
    history[:, 1:, 0] = 1.
    reference = model.relative_base_history(history)
    moved = history.clone()
    moved[..., 0] = 4.
    moved[..., 1] = torch.tensor([0.] + [1.] * (len(TRAJECTORY_OFFSETS) - 1)) - 2.
    moved[..., 5:7] = 2 ** -.5
    torch.testing.assert_close(model.relative_base_history(moved), reference, atol=1e-6, rtol=0.)
    rgb = torch.zeros((1, 2, 3, 64, 64, 3), dtype=torch.uint8)
    proprio = history[:, :2]
    prompt = torch.ones((1, 128))
    actions = torch.zeros((1, 16, 12))
    model.loss(rgb, proprio, prompt, actions, torch.ones(2), trajectory=history)[0].backward()
    assert model.trajectory_proj.weight.grad.abs().sum() > 0
    assert model.sample(rgb, proprio, prompt, steps=1, trajectory=history).shape == (1, 16, 12)
