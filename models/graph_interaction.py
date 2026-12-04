"""Soft, permutation-equivariant relations for task features and reward."""

from typing import NamedTuple

import torch
from torch import nn
from supermimic.representations import decompose_maxcoord_rep_state
from mjlab.utils.lab_api.math import quat_apply


class Relations(NamedTuple):
    edge: torch.Tensor
    weight: torch.Tensor
    message: torch.Tensor


def relative(values):
    return values.unsqueeze(-3) - values.unsqueeze(-2)


class GraphInteractionModel(nn.Module):
    def __init__(self, body_count, sigma):
        super().__init__()
        if sigma <= 0:
            raise ValueError("sigma must be positive")
        self.body_count = body_count
        self.sigma = sigma

    def root_velocity(self, state):
        local = decompose_maxcoord_rep_state(state.rep, self.body_count)[2][..., 0, :]
        return quat_apply(state.aux[..., 3:7], local)

    def forward(self, state, agent_mask=None, reference=None):
        b, n = state.aux.shape[:2]
        valid = torch.ones((b, n), dtype=torch.bool, device=state.aux.device) if agent_mask is None else agent_mask
        if valid.shape != (b, n) or valid.dtype != torch.bool:
            raise ValueError("agent_mask must be bool [B,N]")
        pos = state.aux[..., :3]
        vel = self.root_velocity(state)
        w, x, y, z = state.aux[..., 3:7].unbind(-1)
        # Cosine/sine of relative heading via horizontal body x projections.
        hx = 1 - 2*(y.square() + z.square())
        hy = 2*(w*z + x*y)
        heading = torch.stack((hx, hy), dim=-1)
        heading = heading / heading.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        hi, hj = heading.unsqueeze(-2), heading.unsqueeze(-3)
        cos = (hi * hj).sum(-1)
        sin = hi[..., 0]*hj[..., 1] - hi[..., 1]*hj[..., 0]
        pos_diff = relative(pos)
        pair = valid.unsqueeze(-1) & valid.unsqueeze(-2)
        pair = pair & ~torch.eye(n, dtype=torch.bool, device=pos.device)
        edge = torch.cat((pos_diff, relative(vel), cos.unsqueeze(-1), sin.unsqueeze(-1)), dim=-1)
        if reference is not None:
            if reference.shape != (b, n, 6):
                raise ValueError("reference must carry root position and velocity [B,N,6]")
            edge = torch.cat((edge, relative(reference)), dim=-1)
        edge = torch.where(pair.unsqueeze(-1), edge, 0)
        weight = torch.exp(-pos_diff.square().sum(-1)/self.sigma**2) * pair
        message = (weight.unsqueeze(-1)*edge).sum(-2) / weight.sum(-1, keepdim=True).clamp_min(1e-12)
        return Relations(edge, weight, message)
