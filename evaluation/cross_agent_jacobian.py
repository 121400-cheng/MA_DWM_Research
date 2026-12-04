"""Full 221-by-29 dynamics Jacobian blocks for all ordered agent pairs."""

import torch
from evaluation.multi_agent_consistency import scenario


def evaluate(multi, fixture, cfg):
    rows = []
    for n in cfg["counts"]:
        state, actions, context, _ = scenario(fixture, n, b=1)
        base = actions[0]
        for source in range(n):
            def substitute(action):
                state_next = multi.step(state, torch.cat(
                    (base[:, :source], action[None, None], base[:, source+1:]), dim=1), context)
                return torch.cat((state_next.rep[0], state_next.aux[0]), dim=-1)

            j = torch.autograd.functional.jacobian(
                substitute, base[0, source], vectorize=True, strategy="forward-mode")
            for target, block in enumerate(j):
                max_abs = block.abs().max().item()
                rows.append({"agents": n, "batch": 0, "target": target, "source": source,
                             "state_dim": block.shape[0], "action_dim": block.shape[1],
                             "max_abs": max_abs, "frobenius": block.norm().item(),
                             "passed": bool(torch.isfinite(block).all()) and
                             (max_abs > 0 if source == target else max_abs <= cfg["precision"]["jacobian_offdiag_max"])})
    return rows
