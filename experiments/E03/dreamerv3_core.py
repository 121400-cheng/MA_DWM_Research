"""DreamerV3 core primitives in PyTorch for SuperMimic x DreamerV3 hybrid control.

Implements:
- symlog / symexp magnitude-invariant transforms
- TwoHotSymlogCritic with permutation-equivariant centralized graph aggregation (CTDE)
- ReturnEMA (DreamerV3 5th-95th percentile return normalizer)
- DreamerV3 lambda-return with differentiable pathwise bootstrap
"""

import torch
from torch import nn
import torch.nn.functional as F


def symlog(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(torch.abs(x))


def symexp(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.expm1(torch.abs(x))


class ReturnEMA(nn.Module):
    """DreamerV3 percentile return normalizer (5th to 95th percentile EMA)."""

    def __init__(self, decay: float = 0.99, min_scale: float = 1.0):
        super().__init__()
        self.decay = decay
        self.min_scale = min_scale
        self.register_buffer("low", torch.tensor(0.0))
        self.register_buffer("high", torch.tensor(1.0))
        self.register_buffer("initialized", torch.tensor(False))

    @torch.no_grad()
    def update(self, returns: torch.Tensor) -> torch.Tensor:
        flat = returns.detach().reshape(-1).float()
        lo = torch.quantile(flat, 0.05)
        hi = torch.quantile(flat, 0.95)
        if not self.initialized:
            self.low.copy_(lo)
            self.high.copy_(hi)
            self.initialized.fill_(True)
        else:
            self.low.mul_(self.decay).add_(lo * (1.0 - self.decay))
            self.high.mul_(self.decay).add_(hi * (1.0 - self.decay))
        return torch.clamp(self.high - self.low, min=self.min_scale)

    def scale(self) -> torch.Tensor:
        return torch.clamp(self.high - self.low, min=self.min_scale)


class TwoHotSymlogDist:
    """DreamerV3 255-bin two-hot categorical distribution in symlog space."""

    def __init__(self, logits: torch.Tensor, low: float = -20.0, high: float = 20.0):
        self.logits = logits
        self.bins = torch.linspace(
            low, high, logits.shape[-1], device=logits.device, dtype=logits.dtype
        )

    def mean(self) -> torch.Tensor:
        probs = F.softmax(self.logits, dim=-1)
        return symexp((probs * self.bins).sum(dim=-1))

    def loss(self, target: torch.Tensor) -> torch.Tensor:
        """Two-hot cross-entropy loss on symlog(target)."""
        y = symlog(target.detach()).clamp(self.bins[0], self.bins[-1])
        # Locate adjacent bins
        below = (self.bins <= y.unsqueeze(-1)).sum(dim=-1) - 1
        below = below.clamp(0, len(self.bins) - 2)
        above = below + 1
        b_lo = self.bins[below]
        b_hi = self.bins[above]
        w_hi = ((y - b_lo) / (b_hi - b_lo).clamp_min(1e-8)).clamp(0.0, 1.0)
        w_lo = 1.0 - w_hi

        log_probs = F.log_softmax(self.logits, dim=-1)
        lp_lo = log_probs.gather(-1, below.unsqueeze(-1)).squeeze(-1)
        lp_hi = log_probs.gather(-1, above.unsqueeze(-1)).squeeze(-1)
        return -(w_lo * lp_lo + w_hi * lp_hi)


class CentralizedGraphCritic(nn.Module):
    """DreamerV3 two-hot symlog centralized Critic with permutation-invariant team pooling."""

    def __init__(self, node_dim: int, hidden_dim: int = 256, num_bins: int = 255):
        super().__init__()
        self.node_encoder = nn.Sequential(
            nn.Linear(node_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        # Pool mean + max across active agents -> team value head
        self.value_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, num_bins),
        )
        # Zero-init final layer (DreamerV3 convention) so initial value prediction is 0
        nn.init.zeros_(self.value_head[-1].weight)
        nn.init.zeros_(self.value_head[-1].bias)

    def forward(self, node_feats: torch.Tensor, agent_mask: torch.Tensor | None = None) -> TwoHotSymlogDist:
        """node_feats: [..., N, node_dim] -> TwoHotSymlogDist over [...] team return."""
        h = self.node_encoder(node_feats)
        if agent_mask is not None:
            m = agent_mask.unsqueeze(-1).to(h.dtype)
            mean_h = (h * m).sum(dim=-2) / m.sum(dim=-2).clamp_min(1.0)
            max_h = h.masked_fill(~agent_mask.unsqueeze(-1), -1e9).max(dim=-2).values
        else:
            mean_h = h.mean(dim=-2)
            max_h = h.max(dim=-2).values
        pooled = torch.cat((mean_h, max_h), dim=-1)
        logits = self.value_head(pooled)
        return TwoHotSymlogDist(logits)


def compute_lambda_returns(
    rewards: torch.Tensor,
    values: torch.Tensor,
    continues: torch.Tensor,
    gamma: float = 0.99,
    lam: float = 0.95,
) -> torch.Tensor:
    """Differentiable DreamerV3 lambda-returns over time-major [H, B] tensors.

    rewards:   [H, B] step rewards r_0..r_{H-1}
    values:    [H, B] bootstrap values V(s_1)..V(s_H)
    continues: [H, B] soft continuation probabilities c_0..c_{H-1} in [0, 1]
    Returns:   [H, B] lambda-returns R_0..R_{H-1}
    """
    h = rewards.shape[0]
    returns = [None] * h
    nxt = values[-1]
    for t in reversed(range(h)):
        bootstrap = (1.0 - lam) * values[t] + lam * nxt
        nxt = rewards[t] + gamma * continues[t] * bootstrap
        returns[t] = nxt
    return torch.stack(returns, dim=0)
