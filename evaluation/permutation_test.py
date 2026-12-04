"""Check dynamics and graph permutation, padding, and reference semantics."""

import torch
from evaluation.multi_agent_consistency import scenario
from evaluation.single_agent_equivalence import difference
from models.single_agent_world_model import PhysicalState


def evaluate(multi, fixture, cfg):
    rows = []
    limit = cfg["precision"]["vectorized_fp64"]
    for n in cfg["counts"]:
        state, actions, context, ids = scenario(fixture, n)
        perm = torch.arange(n - 1, -1, -1)
        mask = torch.ones_like(ids, dtype=torch.bool)
        if n > 1:
            mask[0, -1] = False
        reference = torch.cat((fixture["reference_body_position"][0, :, 0][ids],
                               fixture["reference_body_linear_velocity"][0, :, 0][ids]), dim=-1)
        expected = multi.step(state, actions[0], context, mask)
        rotated = PhysicalState(state.rep[:, perm], state.aux[:, perm])
        actual = multi.step(rotated, actions[0][:, perm], context[:, perm], mask[:, perm])
        graph = multi.encode_relations(state, mask, reference)
        rotated_graph = multi.encode_relations(rotated, mask[:, perm], reference[:, perm])
        relative_ref = reference.unsqueeze(-3) - reference.unsqueeze(-2)
        for name, left, right, criteria in (
            ("rep", expected.rep[:, perm], actual.rep, limit),
            ("aux", expected.aux[:, perm], actual.aux, limit),
            ("message", graph.message[:, perm], rotated_graph.message, limit),
            ("edge", graph.edge[:, perm][:, :, perm], rotated_graph.edge, limit),
            ("weight", graph.weight[:, perm][:, :, perm], rotated_graph.weight, limit),
            ("reference_features", graph.edge[..., 8:][graph.weight > 0],
             relative_ref[graph.weight > 0], limit),
            ("inactive_rep", state.rep[~mask], expected.rep[~mask], {"atol": 0, "rtol": 0}),
            ("inactive_aux", state.aux[~mask], expected.aux[~mask], {"atol": 0, "rtol": 0}),
        ):
            if left.numel() == 0:
                continue
            rows.append({"agents": n, "check": name, **difference(left, right),
                         "passed": torch.allclose(left, right, **criteria)})
        if n == 1:
            zero = torch.zeros_like(graph.message)
            rows.append({"agents": n, "check": "N1_zero_message", **difference(graph.message, zero),
                         "passed": torch.equal(graph.message, zero)})
        if n > 1:
            aa = actions[0].clone().requires_grad_()
            masked = multi.step(state, aa, context, mask)
            grad, = torch.autograd.grad(masked.rep.square().sum() + masked.aux.square().sum(), aa)
            zero = torch.zeros_like(grad[~mask])
            rows.append({"agents": n, "check": "inactive_action_gradient", **difference(grad[~mask], zero),
                         "passed": torch.equal(grad[~mask], zero)})
    return rows
