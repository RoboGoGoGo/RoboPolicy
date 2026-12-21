"""Compact vision-language-action flow policy with no pretrained dependencies."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .robot_text import MAX_TOKENS

ACTION_HORIZON = 16
ACTION_DIM = 12
STATE_DIM = 16
LANGUAGE_DIM = 128
VIEW_COUNT = 3
HISTORY = 2
TRAJECTORY_OFFSETS = (0, 8, 16, 32, 64, 128, 256)
IMAGE_SIZE = 64
SWITCH = (4, 11)
MOTION = tuple(i for i in range(ACTION_DIM) if i not in SWITCH)
SCHEMA = "robopolicy-scratch-flow-v1"


class ScratchFlow(nn.Module):
    """Shared visual stem, observation transformer and action-flow decoder."""

    def __init__(
        self,
        width=256,
        encoder_layers=4,
        decoder_layers=5,
        vision_kind="cnn",
        vocabulary_size=0,
        image_size=IMAGE_SIZE,
        action_mode="flow",
        wrist_grid=4,
        effect_head=False,
        contact_head=False,
        flexible_sizes=False,
        long_history=False,
    ):
        super().__init__()
        if width < 64 or width % 64 or min(encoder_layers, decoder_layers) < 1:
            raise ValueError("Width must be a positive multiple of 64 and both stacks nonempty")
        self.architecture = {
            "width": width,
            "encoder_layers": encoder_layers,
            "decoder_layers": decoder_layers,
            "vision_kind": vision_kind,
        }
        self.vision_kind = vision_kind
        if wrist_grid not in (4, 8):
            raise ValueError("Choose a four- or eight-cell wrist grid per axis")
        self.wrist_grid = wrist_grid
        if wrist_grid != 4:
            self.architecture["wrist_grid"] = wrist_grid
        if action_mode not in ("flow", "regression"):
            raise ValueError("Choose flow or regression for the action head")
        self.action_mode = action_mode
        if action_mode != "flow":
            self.architecture["action_mode"] = action_mode
        if image_size not in (64, 96, 128):
            raise ValueError("Choose a native cache size of 64, 96 or 128 pixels")
        self.image_size = image_size
        if image_size != IMAGE_SIZE:
            self.architecture["image_size"] = image_size
        self.flexible_sizes = bool(flexible_sizes)
        if self.flexible_sizes:
            self.architecture["flexible_sizes"] = True
        self.vocabulary_size = vocabulary_size
        if vocabulary_size:
            if vocabulary_size < 4:
                raise ValueError("Need at least four special vocabulary entries")
            self.architecture["vocabulary_size"] = vocabulary_size
        if vision_kind == "cnn":
            self.vision = nn.Sequential(
                nn.Conv2d(3, 32, 5, 2, 2),
                nn.GroupNorm(8, 32),
                nn.SiLU(),
                nn.Conv2d(32, 64, 3, 2, 1),
                nn.GroupNorm(8, 64),
                nn.SiLU(),
                nn.Conv2d(64, 96, 3, 2, 1),
                nn.GroupNorm(8, 96),
                nn.SiLU(),
                nn.AdaptiveAvgPool2d((4, 4)),
            )
            channels = 96
        elif vision_kind == "resnet18":
            self.vision = self.resnet_stem()
            channels = 256
        else:
            raise ValueError("Choose cnn or resnet18")
        self.image_proj = nn.Linear(channels, width)
        self.state_proj = nn.Linear(STATE_DIM, width)
        self.long_history = bool(long_history)
        if self.long_history:
            self.architecture["long_history"] = True
            self.trajectory_proj = nn.Linear(STATE_DIM + 5, width)
            self.trajectory_time = nn.Parameter(torch.randn(1, len(TRAJECTORY_OFFSETS), width) * 0.02)
        self.has_contact_head = bool(contact_head)
        if self.has_contact_head:
            self.architecture["contact_head"] = True
            self.contact_query = nn.Parameter(torch.zeros(1, 1, width))
            self.contact_event = nn.Linear(width, 3)
            self.contact_delta = nn.Linear(width, 3)
            self.contact_memory = nn.Linear(6, width)
            nn.init.normal_(self.contact_memory.weight, std=0.01)
            nn.init.zeros_(self.contact_memory.bias)
        if vocabulary_size:
            self.text_embeddings = nn.Embedding(vocabulary_size, width, padding_idx=0)
            self.text_positions = nn.Parameter(torch.randn(1, MAX_TOKENS, width) * 0.02)
        else:
            self.language_proj = nn.Sequential(
                nn.Linear(LANGUAGE_DIM, width), nn.SiLU(), nn.Linear(width, width)
            )
        self.spatial = nn.Parameter(torch.randn(1, 1, 1, 16, width) * 0.02)
        if wrist_grid != 4:
            self.wrist_spatial = nn.Parameter(torch.zeros(1, 1, wrist_grid**2, width))
        self.view = nn.Parameter(torch.randn(1, 1, VIEW_COUNT, 1, width) * 0.02)
        self.history = nn.Parameter(torch.randn(1, HISTORY, width) * 0.02)
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                width,
                width // 64,
                width * 4,
                dropout=0.0,
                batch_first=True,
                norm_first=True,
                activation="gelu",
            ),
            num_layers=encoder_layers,
            norm=nn.LayerNorm(width),
            enable_nested_tensor=False,
        )
        self.action_proj = nn.Linear(len(MOTION), width)
        self.action_position = nn.Parameter(torch.randn(1, ACTION_HORIZON, width) * 0.02)
        self.time = nn.Sequential(nn.Linear(16, width), nn.SiLU(), nn.Linear(width, width))
        self.decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(
                width,
                width // 64,
                width * 4,
                dropout=0.0,
                batch_first=True,
                norm_first=True,
                activation="gelu",
            ),
            num_layers=decoder_layers,
            norm=nn.LayerNorm(width),
        )
        self.velocity = nn.Linear(width, len(MOTION))
        self.switches = nn.Linear(width, len(SWITCH))
        self.effect = nn.Linear(width, 3) if effect_head else None
        if effect_head:
            self.architecture["effect_head"] = True
        self.register_buffer("state_mean", torch.zeros(STATE_DIM))
        self.register_buffer("state_std", torch.ones(STATE_DIM))
        self.register_buffer("action_mean", torch.zeros(len(MOTION)))
        self.register_buffer("action_std", torch.ones(len(MOTION)))
        mask = torch.ones(STATE_DIM)
        mask[[0, 1, 3, 4, 5, 6]] = 0.0  # no global planar location or orientation
        self.register_buffer("body_mask", mask)
        self.register_buffer("frequency", torch.arange(1, 9) * torch.pi)
        self.register_buffer("rgb_mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer("rgb_std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])
        for stack in (self.encoder, self.decoder):
            for parameter in stack.parameters():
                if parameter.ndim > 1:
                    nn.init.xavier_uniform_(parameter)

    @staticmethod
    def resnet_stem(resnet=None):
        if resnet is None:
            from torchvision.models import resnet18

            resnet = resnet18(weights=None)
        # Keep layer3 spatial resolution. Skip early maxpool on 64px input.
        return nn.Sequential(
            resnet.conv1,
            resnet.bn1,
            resnet.relu,
            resnet.layer1,
            resnet.layer2,
            resnet.layer3,
            nn.AdaptiveAvgPool2d((4, 4)),
        )

    def load_vision_weights(self, weights):
        """Replace only the visual trunk using an explicitly received state dict."""
        if self.vision_kind != "resnet18":
            raise ValueError("ImageNet weights require the ResNet-18 option")
        from torchvision.models import resnet18

        trunk = resnet18(weights=None)
        trunk.load_state_dict(weights, strict=True)
        self.vision.load_state_dict(self.resnet_stem(trunk).state_dict(), strict=True)

    @torch.no_grad()
    def rebase_regression_normalizers(self, state_mean, state_std, action_mean, action_std):
        """Change data scales without moving the inherited policy's physical commands.

        Equivalence holds where neither state standardization clamps. This
        permits adapting to a broader dataset without restarting the actor.
        """
        if self.action_mode != "regression":
            raise ValueError("Normalizer rebasing is defined for deterministic regression")
        new = []
        for value, old in zip(
            (state_mean, state_std, action_mean, action_std),
            (self.state_mean, self.state_std, self.action_mean, self.action_std),
        ):
            candidate = torch.as_tensor(value, dtype=old.dtype, device=old.device)
            if candidate.shape != old.shape or not torch.isfinite(candidate).all():
                raise ValueError("Unexpected or nonfinite normalizer")
            new.append(candidate)
        sm, ss, am, std = new
        if (ss <= 0).any() or (std <= 0).any():
            raise ValueError("Normalizer scales must be positive")
        state_shift = (sm - self.state_mean) / self.state_std * self.body_mask
        self.state_proj.bias.add_(self.state_proj.weight @ state_shift)
        self.state_proj.weight.mul_(ss / self.state_std)
        action_ratio = self.action_std / std
        self.velocity.weight.mul_(action_ratio[:, None])
        self.velocity.bias.mul_(action_ratio).add_((self.action_mean - am) / std)
        self.state_mean.copy_(sm)
        self.state_std.copy_(ss)
        self.action_mean.copy_(am)
        self.action_std.copy_(std)

    @staticmethod
    def relative_base_history(trajectory):
        """Express older base poses in the latest robot's horizontal coordinates."""
        xyzw = trajectory[..., 3:7]
        x, y, z, w = xyzw.unbind(-1)
        yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y.square() + z.square()))
        current = yaw[:, :1]
        d = trajectory[..., :3] - trajectory[:, :1, :3]
        cx, sy = current.cos(), current.sin()
        heading = yaw - current
        return torch.stack((cx * d[..., 0] + sy * d[..., 1],
                            -sy * d[..., 0] + cx * d[..., 1],d[..., 2],
                            heading.sin(), heading.cos() - 1),dim=-1)

    def encode(self, images, state, text, *, with_contact=False, trajectory=None):
        b = images.shape[0]
        side = images.shape[3] if self.flexible_sizes and images.ndim == 6 else self.image_size
        if (
            side not in (64, 96, 128)
            or images.shape[1:] != (HISTORY, VIEW_COUNT, side, side, 3)
            or state.shape != (b, HISTORY, STATE_DIM)
            or text.shape != (b, MAX_TOKENS if self.vocabulary_size else LANGUAGE_DIM)
        ):
            raise ValueError("Unexpected three-view RGB, proprioception or language shape")
        pixels = images.reshape(-1, side, side, 3).permute(0, 3, 1, 2)
        pixels = pixels.float()
        if self.vision_kind == "resnet18":
            pixels = (pixels / 255.0 - self.rgb_mean) / self.rgb_std
        else:
            pixels = pixels / 127.5 - 1.0
        if self.wrist_grid == 4:
            feature = self.vision(pixels)
        else:
            fine = self.vision[:-1](pixels)
            feature = self.vision[-1](fine)
            wrist = fine.reshape(b, HISTORY, VIEW_COUNT, *fine.shape[1:])[:, :, -1].flatten(0, 1)
            wrist = F.adaptive_avg_pool2d(wrist, (self.wrist_grid, self.wrist_grid))
            wrist = self.image_proj(wrist.flatten(2).transpose(1, 2)).reshape(
                b, HISTORY, self.wrist_grid**2, -1
            )
            lifted = F.interpolate(
                self.spatial[0, 0, 0].T.reshape(1, -1, 4, 4),
                (self.wrist_grid, self.wrist_grid), mode="bilinear", align_corners=False,
            ).flatten(2).transpose(1, 2)[:, None]
            wrist = (wrist + lifted.to(wrist.dtype) + self.wrist_spatial.to(wrist.dtype)
                     + self.view[:, 0, -1].to(wrist.dtype) + self.history[:, :, None].to(wrist.dtype))
        feature = feature.flatten(2).transpose(1, 2)
        tokens = self.image_proj(feature).reshape(b, HISTORY, VIEW_COUNT, 16, -1)
        # Avoid promoting all visual tokens to float32 under autocast.
        tokens = (
            tokens
            + self.spatial.to(tokens.dtype)
            + self.view.to(tokens.dtype)
            + self.history[:, :, None, None, :].to(tokens.dtype)
        )
        proprio = ((state - self.state_mean) / self.state_std).clamp(-8, 8) * self.body_mask
        proprio = self.state_proj(proprio) + self.history.to(tokens.dtype)
        if self.long_history:
            if trajectory is None or trajectory.shape != (b, len(TRAJECTORY_OFFSETS), STATE_DIM):
                raise ValueError("Long-history policy requires nonfuture robot-state samples")
            h = ((trajectory - self.state_mean) / self.state_std).clamp(-8, 8) * self.body_mask
            base = self.relative_base_history(trajectory)
            memory = self.trajectory_proj(torch.cat((h,base),dim=-1)) + self.trajectory_time.to(tokens.dtype)
            proprio = torch.cat((proprio,memory),dim=1)
        if self.wrist_grid == 4:
            vision = tokens.flatten(1, 3)
        else:
            vision = torch.cat((tokens[:, :, :-1].flatten(2, 3), wrist), dim=2).flatten(1, 2)
        if self.vocabulary_size:
            language = (self.text_embeddings(text.long()) + self.text_positions).to(tokens.dtype)
            physical = torch.zeros(
                (b, proprio.shape[1] + vision.shape[1]), dtype=torch.bool, device=text.device
            )
            padding = torch.cat((text == 0, physical), dim=1)
        else:
            language = self.language_proj(text)[:, None, :]
            padding = None
        tokens = torch.cat((language, proprio, vision), dim=1)
        if self.has_contact_head:
            tokens = torch.cat((self.contact_query.expand(b, -1, -1).to(tokens.dtype), tokens), dim=1)
            if padding is not None:
                padding = F.pad(padding, (1, 0), value=False)
        memory = self.encoder(tokens, src_key_padding_mask=padding)
        if self.has_contact_head:
            active = memory[:, 0]
            event = self.contact_event(active).float()
            delta = self.contact_delta(active).float()
            probabilities = event.softmax(dim=-1)
            anticipatory_token = self.contact_memory(torch.cat(
                (probabilities, delta.clamp(-5, 5) * (1 - probabilities[:, :1])), dim=-1,
            ))
            memory = torch.cat((anticipatory_token.to(memory.dtype)[:, None], memory[:, 1:]), dim=1)
            if with_contact:
                return (memory, padding), (event, delta * 0.15)
        elif with_contact:
            raise ValueError("Contact anticipation needs a fitted contact head")
        return memory, padding

    def decode_actions(self, tokens, point, time):
        memory, padding = tokens
        phase = time[:, None] * self.frequency[None, :]
        clock = self.time(torch.cat((phase.sin(), phase.cos()), dim=-1))
        x = self.action_proj(point)
        x = x + clock[:, None, :] + self.action_position.to(x.dtype)
        return self.decoder(x, memory, memory_key_padding_mask=padding)

    def flow_field(self, tokens, point, time):
        h = self.decode_actions(tokens, point, time)
        return self.velocity(h), self.switches(h)

    def loss(self, images, state, text, actions, pos_weight, *, generator=None,
             effects=None, effect_weight=0., contact=None, contact_weight=0., trajectory=None):
        observed = (actions[..., MOTION] - self.action_mean) / self.action_std
        measure_contact = self.has_contact_head and contact_weight > 0.
        memory = self.encode(images, state, text, with_contact=measure_contact, trajectory=trajectory)
        if measure_contact:
            if contact is None:
                raise ValueError("Contact anticipation needs demonstration motion and gripper targets")
            memory, (event, target_pose) = memory
        if self.action_mode == "regression":
            h = self.decode_actions(memory, torch.zeros_like(observed),
                                    torch.zeros(len(actions), device=actions.device))
            motion = F.smooth_l1_loss(self.velocity(h).float(), observed, beta=0.25)
        else:
            t = torch.rand((len(actions),), device=actions.device, generator=generator)
            noise = torch.randn(observed.shape, device=actions.device, generator=generator)
            point = torch.lerp(noise, observed, t[:, None, None])
            h = self.decode_actions(memory, point, t)
            motion = F.mse_loss(self.velocity(h).float(), observed - noise)
        switch = F.binary_cross_entropy_with_logits(
            self.switches(h).float(),
            (actions[..., SWITCH] > 0.5).float(),
            pos_weight=pos_weight,
        )
        loss = motion + 0.35 * switch
        if measure_contact:
            target_event, target_delta, valid, event_weights = contact
            event_loss = F.cross_entropy(event, target_event.long(), weight=event_weights)
            position_error = (target_pose - target_delta) / 0.15
            position_loss = F.smooth_l1_loss(
                position_error, torch.zeros_like(position_error), reduction="none",
            ).mean(-1)
            loss = loss + contact_weight * (
                event_loss + (position_loss * valid).sum() / valid.sum().clamp_min(1)
            )
        if self.effect is not None and effect_weight:
            if effects is None:
                raise ValueError("An action-effect objective requires observed future positions")
            delta, valid = effects
            forecast = self.effect(h[:, (7, 15)]).float()
            residual = F.smooth_l1_loss(forecast, (delta / .08).clamp(-5, 5), reduction="none").mean(-1)
            loss = loss + effect_weight * (residual * valid).sum() / valid.sum().clamp_min(1)
        return loss, motion, switch

    @torch.inference_mode()
    def sample(self, images, state, text, *, steps=8, generator=None, with_effects=False,
               with_contact=False, trajectory=None):
        if steps < 1:
            raise ValueError("Use at least one integration step")
        if with_effects and self.effect is None:
            raise ValueError("Action effect predictions need a fitted effect head")
        tokens = self.encode(images,state,text,with_contact=with_contact,trajectory=trajectory)
        if with_contact:
            tokens, contact = tokens
        n = len(images)
        shape = (n, ACTION_HORIZON, len(MOTION))
        if self.action_mode == "regression":
            h = self.decode_actions(tokens, torch.zeros(shape, device=images.device),
                                    torch.zeros(n, device=images.device))
            x = self.velocity(h)
        else:
            x = torch.randn(shape, device=images.device, generator=generator)
            for i in range(steps):
                t = torch.full((n,), i / steps, device=x.device)
                v, _ = self.flow_field(tokens, x, t)
                x = x + v.float() / steps
            h = self.decode_actions(tokens, x, torch.ones((n,), device=x.device))
        switch = self.switches(h)
        result = torch.zeros((n, ACTION_HORIZON, ACTION_DIM), device=x.device)
        result[..., MOTION] = (x.float() * self.action_std + self.action_mean).clamp(-1.0, 1.0)
        result[..., SWITCH] = (switch > 0.0).float()
        auxiliary = []
        if with_effects:
            auxiliary.append(self.effect(h[:, (7, 15)]).float() * .08)
        if with_contact:
            auxiliary.append(contact)
        return (result, *auxiliary) if auxiliary else result
