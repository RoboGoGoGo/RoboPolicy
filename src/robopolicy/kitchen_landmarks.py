"""Predict a contact target in the robot's control frame from public observations."""

import torch
from torch import nn


class KitchenLandmarks(nn.Module):
    def __init__(self, state_dim, views, *, vision=True):
        super().__init__()
        self.views = views
        self.with_vision = vision
        hidden = 72
        self.state = nn.Sequential(nn.Linear(state_dim, hidden), nn.LayerNorm(hidden), nn.SiLU())
        if vision:
            self.features = nn.Sequential(
                *(layer for inputs, outputs in ((3, 24), (24, 32), (32, 48)) for layer in (
                    nn.Conv2d(inputs, outputs, 3, stride=2, padding=1), nn.GroupNorm(8, outputs), nn.SiLU(),
                )),
                nn.AdaptiveAvgPool2d((10, 10)),
            )
            self.point_weights = nn.Conv2d(48, 8, 1)
            axis = torch.linspace(-1., 1., 10)
            yy, xx = torch.meshgrid(axis, axis, indexing="ij")
            self.register_buffer("grid", torch.stack((xx.flatten(), yy.flatten()), dim=1))
            self.visual_features = nn.Sequential(nn.Linear(64, 48), nn.LayerNorm(48), nn.SiLU())
        self.head = nn.Sequential(nn.Linear(hidden + (views*48 if vision else 0), 128), nn.LayerNorm(128),
                                  nn.SiLU(), nn.Linear(128, 96), nn.SiLU(), nn.Linear(96, 6))

    def forward(self, images, state):
        inputs = self.state(state)
        if self.with_vision:
            if images is None or images.shape[1] != self.views:
                raise ValueError("Contact targets require the declared native view set")
            features = self.features(images.flatten(0, 1))
            weights = self.point_weights(features).flatten(2).softmax(dim=2)
            location = (weights @ self.grid).flatten(1)
            content = features.mean(dim=(2, 3))
            region = self.visual_features(torch.cat((content, location), dim=1))
            inputs = torch.cat((inputs, region.reshape(len(inputs), -1)), dim=1)
        out = self.head(inputs)
        return out[:, :3], nn.functional.normalize(out[:, 3:], dim=1, eps=1e-6)
