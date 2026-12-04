"""Lightweight DreamerV3 Categorical Residual RSSM alongside frozen SuperMimic Dynamics.

Design:
- SuperMimic Dynamics remains the deterministic rigid-body physics prior.
- ResidualRSSM maintains per-agent temporal belief (h_t, z_t) using:
  * GRU deterministic state h_t (dim=64)
  * DreamerV3 discrete categorical stochastic latent z_t (8 categoricals x 8 classes,
    1% unimix smoothing, straight-through gradients)
  * Posterior q(z_t | h_t, obs_feat_t) vs Prior p(z_t | h_t)
  * Free-bits KL balancing (beta_dyn=0.5, beta_rep=0.1, free_bits=1.0)
  * Auxiliary symlog velocity-residual decoder predicting real-vs-prior velocity error
"""

import torch
from torch import nn
import torch.nn.functional as F

from dreamerv3_core import symlog


def unimix_probs(logits: torch.Tensor, unimix: float = 0.01) -> torch.Tensor:
    """DreamerV3 1% uniform mixture to prevent categorical collapse / infinite KL."""
    probs = F.softmax(logits, dim=-1)
    n_classes = logits.shape[-1]
    return (1.0 - unimix) * probs + (unimix / n_classes)


def sample_straight_through(logits: torch.Tensor, unimix: float = 0.01, deterministic: bool = False) -> torch.Tensor:
    """Sample one-hot categorical with straight-through gradients."""
    probs = unimix_probs(logits, unimix=unimix)
    if deterministic:
        idx = probs.argmax(dim=-1)
    else:
        flat = probs.reshape(-1, probs.shape[-1])
        idx = torch.multinomial(flat, 1).reshape(probs.shape[:-1])
    one_hot = F.one_hot(idx, num_classes=probs.shape[-1]).to(probs.dtype)
    # Straight-through estimator: forward uses one_hot, backward uses probs
    return one_hot + (probs - probs.detach())


def kl_categorical(q_logits: torch.Tensor, p_logits: torch.Tensor, unimix: float = 0.01) -> torch.Tensor:
    """Sum of KL divergences across the C categorical distributions."""
    q = unimix_probs(q_logits, unimix=unimix).clamp_min(1e-8)
    p = unimix_probs(p_logits, unimix=unimix).clamp_min(1e-8)
    return (q * (q.log() - p.log())).sum(dim=(-2, -1))


class ResidualRSSM(nn.Module):
    """Per-agent lightweight DreamerV3 Residual RSSM."""

    def __init__(
        self,
        obs_dim: int = 19,
        cmd_dim: int = 3,
        deter_dim: int = 64,
        num_cats: int = 8,
        num_classes: int = 8,
        unimix: float = 0.01,
    ):
        super().__init__()
        self.deter_dim = deter_dim
        self.num_cats = num_cats
        self.num_classes = num_classes
        self.stoch_dim = num_cats * num_classes
        self.feat_dim = deter_dim + self.stoch_dim
        self.unimix = unimix

        self.in_proj = nn.Sequential(
            nn.Linear(self.stoch_dim + cmd_dim, deter_dim),
            nn.LayerNorm(deter_dim),
            nn.SiLU(),
        )
        self.gru = nn.GRUCell(deter_dim, deter_dim)

        self.prior_net = nn.Sequential(
            nn.Linear(deter_dim, deter_dim),
            nn.LayerNorm(deter_dim),
            nn.SiLU(),
            nn.Linear(deter_dim, self.stoch_dim),
        )
        self.post_net = nn.Sequential(
            nn.Linear(deter_dim + obs_dim, deter_dim),
            nn.LayerNorm(deter_dim),
            nn.SiLU(),
            nn.Linear(deter_dim, self.stoch_dim),
        )
        # Predicts symlog of [obs_form_err(3), obs_vel_diff(3)] to ground latent belief
        self.obs_decoder = nn.Sequential(
            nn.Linear(self.feat_dim, deter_dim),
            nn.LayerNorm(deter_dim),
            nn.SiLU(),
            nn.Linear(deter_dim, 6),
        )

    def init_state(self, batch_shape, device, dtype=torch.float32):
        h = torch.zeros(*batch_shape, self.deter_dim, device=device, dtype=dtype)
        z = torch.zeros(*batch_shape, self.stoch_dim, device=device, dtype=dtype)
        return h, z

    def prior_step(self, prev_h, prev_z, prev_cmd, deterministic: bool = False):
        """Advance belief purely in imagination (no new real observation)."""
        shape = prev_h.shape[:-1]
        x = self.in_proj(torch.cat((prev_z, prev_cmd), dim=-1))
        h = self.gru(x.reshape(-1, self.deter_dim), prev_h.reshape(-1, self.deter_dim)).reshape(
            *shape, self.deter_dim
        )
        prior_logits = self.prior_net(h).reshape(*shape, self.num_cats, self.num_classes)
        z = sample_straight_through(prior_logits, self.unimix, deterministic=deterministic).reshape(
            *shape, self.stoch_dim
        )
        return h, z, prior_logits

    def observe_step(self, prev_h, prev_z, prev_cmd, obs_feat, deterministic: bool = False):
        """Update belief with a (possibly noisy / comm-dropped) observation."""
        shape = prev_h.shape[:-1]
        x = self.in_proj(torch.cat((prev_z, prev_cmd), dim=-1))
        h = self.gru(x.reshape(-1, self.deter_dim), prev_h.reshape(-1, self.deter_dim)).reshape(
            *shape, self.deter_dim
        )
        prior_logits = self.prior_net(h).reshape(*shape, self.num_cats, self.num_classes)
        post_logits = self.post_net(torch.cat((h, obs_feat), dim=-1)).reshape(
            *shape, self.num_cats, self.num_classes
        )
        z = sample_straight_through(post_logits, self.unimix, deterministic=deterministic).reshape(
            *shape, self.stoch_dim
        )
        return h, z, prior_logits, post_logits

    def loss(self, h, z, prior_logits, post_logits, target_team_obs, free_bits: float = 1.0):
        """DreamerV3 free-bits KL-balanced loss + symlog team-belief reconstruction loss."""
        kl_dyn = kl_categorical(post_logits.detach(), prior_logits, self.unimix)
        kl_rep = kl_categorical(post_logits, prior_logits.detach(), self.unimix)
        loss_dyn = torch.clamp(kl_dyn, min=free_bits).mean()
        loss_rep = torch.clamp(kl_rep, min=free_bits).mean()

        pred_symlog = self.obs_decoder(torch.cat((h, z), dim=-1))
        rec_loss = F.mse_loss(pred_symlog, symlog(target_team_obs.detach()))
        total = rec_loss + 0.5 * loss_dyn + 0.1 * loss_rep
        return total, {
            "rec_loss": float(rec_loss.item()),
            "kl_dyn": float(kl_dyn.mean().item()),
        }
