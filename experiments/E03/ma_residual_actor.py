"""CTDE Closed-Loop Residual Collaborative Actor & feature extraction for E03."""

import torch
from torch import nn


def build_agent_features(graph, state, base_action, reference, target_speed: float):
    """Extract compact, differentiable per-agent observation + neighbor graph features.

    state: PhysicalState with rep [B, N, 214], aux [B, N, 7] (in common team world frame)
    base_action: [B, N, 29] frozen SuperMimic actor action
    reference: [B, N, 6] target formation root pos (3) & ref vel (3)
    Returns:
      actor_feats: [B, N, 59] (local proprio + base_action + target speed + graph message + form err)
      critic_feats: [B, N, 214 + 59] (full physical rep + actor_feats for centralized critic)
    """
    vel = graph.root_velocity(state)  # [B, N, 3]
    root_z = state.aux[..., 2:3]  # [B, N, 1]
    quat = state.aux[..., 3:7]  # [B, N, 4] wxyz
    # Body-frame projected gravity z and horizontal heading
    grav_z = (2.0 * (quat[..., 1:3].square().sum(-1, keepdim=True)) - 1.0)  # [B, N, 1]
    w, x, y, z = quat.unbind(-1)
    hx = (1.0 - 2.0 * (y.square() + z.square())).unsqueeze(-1)
    hy = (2.0 * (w * z + x * y)).unsqueeze(-1)

    target_vel_xy = vel.new_tensor((target_speed, 0.0)).view(1, 1, 2).expand_as(vel[..., :2])
    speed_err = vel[..., :2] - target_vel_xy  # [B, N, 2]

    # Neighbor graph relations (reference-topology weighted message)
    rel = graph(state, reference=reference)
    ref_pos = reference[..., :3]
    ref_diff = ref_pos.unsqueeze(-3) - ref_pos.unsqueeze(-2)
    n = ref_pos.shape[-2]
    off_diag = ~torch.eye(n, dtype=torch.bool, device=ref_pos.device)
    w_ref = (torch.exp(-ref_diff.square().sum(-1) / (graph.sigma**2)) * off_diag).detach()
    w_norm = w_ref / w_ref.sum(-1, keepdim=True).clamp_min(1e-12)

    # Weighted neighbor message [B, N, 14]
    msg = (w_norm.unsqueeze(-1) * rel.edge).sum(-2)
    # Explicit mean relative formation offset error [B, N, 3] and velocity consensus error [B, N, 3]
    offset_err = (w_norm.unsqueeze(-1) * (rel.edge[..., :3] - rel.edge[..., 8:11])).sum(-2)
    vel_diff = (w_norm.unsqueeze(-1) * rel.edge[..., 3:6]).sum(-2)

    # Actor features: 1 + 1 + 2 + 3 + 2 + 29 + 14 + 3 + 3 = 58 dims
    actor_feats = torch.cat(
        (root_z, grav_z, hx, hy, vel, speed_err, base_action, msg, offset_err, vel_diff), dim=-1
    )
    critic_feats = torch.cat((state.rep, actor_feats), dim=-1)
    return actor_feats, critic_feats


class ResidualTeamActor(nn.Module):
    """Decentralized closed-loop residual policy: a_t^i = pi_base(o_t^i) + delta_psi(f_t^i)."""

    def __init__(self, in_dim: int, action_dim: int = 29, hidden_dim: int = 256, trust_inf: float = 0.15):
        super().__init__()
        self.trust_inf = trust_inf
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, action_dim),
        )
        # Near-zero init so policy starts cleanly at the safe SuperMimic baseline
        nn.init.uniform_(self.net[-1].weight, -1e-3, 1e-3)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        return self.trust_inf * torch.tanh(self.net(feats))
