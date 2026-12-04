"""Compare independent native dynamics with the shared wrapped model."""

import torch
from evaluation.single_agent_equivalence import difference
from models.single_agent_world_model import PhysicalState


def scenario(fixture, n, b=2):
    available = len(fixture["context"])
    ids = (torch.arange(n, device=fixture["context"].device)[None, :] +
           torch.arange(b, device=fixture["context"].device)[:, None]) % available
    state = PhysicalState(fixture["sim_rep"][0][ids], fixture["sim_aux"][0][ids])
    return state, fixture["actions"][:, ids], fixture["context"][ids], ids


def serial_rollout(single, state, actions, context):
    b, n = state.rep.shape[:2]
    trajectory = []
    for env in range(b):
        agents = []
        for j in range(n):
            s = PhysicalState(state.rep[env:env+1, j], state.aux[env:env+1, j])
            outputs = [s]
            for a in actions[:, env:env+1, j].unbind(0):
                s = single(s, a, context[env:env+1, j])
                outputs.append(s)
            agents.append(PhysicalState(*(torch.stack(field).squeeze(1) for field in zip(*outputs))))
        trajectory.append(PhysicalState(*(torch.stack(field, dim=1) for field in zip(*agents))))
    return PhysicalState(*(torch.stack(field, dim=1) for field in zip(*trajectory)))


@torch.no_grad()
def evaluate(multi, fixture, cfg):
    rows = []
    expected_params = sum(p.numel() for p in multi.single.parameters())
    limit = cfg["precision"]["vectorized_fp64"]
    for n in cfg["counts"]:
        state, actions, context, ids = scenario(fixture, n)
        horizon = 20
        expected = serial_rollout(multi.single, state, actions[:horizon], context)
        actual = multi.imagine(state, actions[:horizon], context)
        params = sum(p.numel() for p in multi.parameters())
        for h in (1, 8, horizon):
            for name in ("rep", "aux"):
                left, right = getattr(expected, name)[h], getattr(actual, name)[h]
                rows.append({"agents": n, "batches": len(ids), "horizon": h, "quantity": name,
                             "parameters": params, **difference(left, right), **limit,
                             "passed": params == expected_params and torch.allclose(left, right, **limit)})
        modified_aux = state.aux.clone()
        modified_aux[0, 0, 0] += 0.2
        modified_action = actions[0].clone()
        modified_action[0, 0, 0] += 0.2
        for label, new_state, new_action in (
            ("other_agent_state_isolation", PhysicalState(state.rep, modified_aux), actions[0]),
            ("other_agent_action_isolation", state, modified_action),
        ):
            next_state = multi.step(new_state, new_action, context)
            unaffected = torch.ones(state.rep.shape[:2], dtype=torch.bool)
            unaffected[0, 0] = False
            # Compare single-step state under identical batched input layout.
            base_step = multi.step(state, actions[0], context)
            a = torch.cat([arr[unaffected].flatten() for arr in base_step])
            b = torch.cat([arr[unaffected].flatten() for arr in next_state])
            rows.append({"agents": n, "batches": len(ids), "horizon": 1, "quantity": label,
                         "parameters": params, **difference(a, b), "atol": 0, "rtol": 0,
                         "passed": torch.equal(a, b)})
    return rows
