"""Typed wrapper around the real SuperMimic Dynamics instance."""

from typing import NamedTuple

import torch
from torch import nn


class PhysicalState(NamedTuple):
    rep: torch.Tensor
    aux: torch.Tensor


class SingleAgentWorldModel(nn.Module):
    def __init__(self, dynamics, context_dim):
        super().__init__()
        self.dynamics = dynamics
        self.context_dim = context_dim

    def forward(self, state, action, context):
        aux, rep = self.dynamics(state.rep, action, state.aux, context)
        return PhysicalState(rep=rep, aux=aux)
