"""Actor-critic MLP for discrete-action Gymnasium envs (CartPole, LunarLander).

Two separate 2x64 tanh trunks, not a shared one: on low-dimensional state the
value loss and the policy loss fight over shared features, and the
`vf_coef` weighting becomes one more thing to tune. (The Atari stage shares a
CNN trunk because pixels are expensive to encode twice.)

Orthogonal init with gain sqrt(2) for hidden layers, 0.01 for the policy head
and 1.0 for the value head. The tiny policy gain makes the initial policy
almost uniform, so early entropy is near log(num_actions) and exploration is
not decided by the random seed. "37 details" item 2.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical


def layer_init(layer: nn.Linear, std: float = np.sqrt(2), bias: float = 0.0) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias)
    return layer


class Agent(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 64):
        super().__init__()
        self.critic = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden)), nn.Tanh(),
            layer_init(nn.Linear(hidden, hidden)), nn.Tanh(),
            layer_init(nn.Linear(hidden, 1), std=1.0),
        )
        self.actor = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden)), nn.Tanh(),
            layer_init(nn.Linear(hidden, hidden)), nn.Tanh(),
            layer_init(nn.Linear(hidden, n_actions), std=0.01),
        )

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs).squeeze(-1)

    def get_action_and_value(self, obs: torch.Tensor, action: torch.Tensor | None = None):
        """Returns (action, log_prob(action), entropy, value). Pass `action` to re-score it."""
        dist = Categorical(logits=self.actor(obs))
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action), dist.entropy(), self.get_value(obs)
