"""Small multi-view action backbone for RoboScenario kitchen pilots."""

import torch
from torch import nn


class AttentiveKitchenBC(nn.Module):
    """Attend to local image regions using the current body state and task."""

    def __init__(self, state, controls, views, chunk=8, *, intents=4):
        super().__init__()
        self.chunk, self.controls = chunk, controls
        channels = ((3, 24), (24, 40), (40, 64))
        self.vision = nn.Sequential(
            *(layer for source, target in channels for layer in (
                nn.Conv2d(source, target, 3, stride=2, padding=1),
                nn.GroupNorm(8, target),
                nn.SiLU(),
            )),
            nn.AdaptiveAvgPool2d((6, 6)),
        )
        self.proprio = nn.Sequential(nn.Linear(state, 96), nn.LayerNorm(96), nn.SiLU())
        self.goal = nn.Embedding(intents, 24)
        self.locations = nn.Parameter(torch.randn(36, 64) * 0.01)
        self.view_index = nn.Parameter(torch.randn(views, 64) * 0.01)
        self.query = nn.Linear(120, 128)
        self.attend = nn.MultiheadAttention(64, 4, batch_first=True)
        self.normal = nn.LayerNorm(64)
        self.head = nn.Sequential(
            nn.Linear(128 * views + 120, 192), nn.LayerNorm(192), nn.SiLU(),
            nn.Linear(192, 192), nn.SiLU(),
            nn.Linear(192, controls * chunk),
        )

    def forward(self, images, state, goal):
        batch, views = images.shape[:2]
        conditioning = torch.cat((self.proprio(state), self.goal(goal)), dim=-1)
        query = self.query(conditioning).reshape(batch, 1, 2, 64) + self.view_index[None, :, None]
        tokens = self.vision(images.flatten(0, 1)).flatten(2).transpose(1, 2)
        tokens = tokens + self.locations[None]
        localized, _ = self.attend(query.flatten(0, 1), tokens, tokens, need_weights=False)
        features = self.normal(localized).reshape(batch, -1)
        action = self.head(torch.cat((features, conditioning), dim=-1))
        return action.reshape(batch, self.chunk, self.controls)
