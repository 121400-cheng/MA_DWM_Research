"""Numeric validation of team gradients in a declared joint-action subspace."""

import torch
from evaluation.multi_agent_consistency import scenario
from models.multi_agent_world_model import MultiAgentWorldModel
from models.single_agent_world_model import PhysicalState
from models.task_reward import rollout_value


def evaluate(multi, fixture, cfg):
    state, actions, context, ids = scenario(fixture, 3, b=1)
    # A common coordinate frame for virtual, independent G1s. Translate the
    # individual root poses and their task references horizontally together.
    formation = state.aux.new_tensor([[[0., 0., 0.], [0., 0.8, 0.], [0., 1.6, 0.]]])
    world_aux = torch.cat((state.aux[..., :3] + formation, state.aux[..., 3:]), dim=-1)
    state = PhysicalState(state.rep, world_aux)
    ref = torch.cat((world_aux[..., :3], fixture["reference_body_linear_velocity"][0, :, 0][ids]), dim=-1)
    previous = fixture["initial_prev_action"][ids]
    # Three predeclared action coordinates per agent, offset identically at
    # every timestep. G2 is central difference for every one of these controls.
    coordinates = torch.tensor([0, 3, 7])
    basis = torch.nn.functional.one_hot(coordinates, num_classes=actions.shape[-1]).to(actions)
    origin = torch.zeros(3, 3, dtype=actions.dtype)
    controls = torch.eye(origin.numel(), dtype=actions.dtype).reshape(-1, *origin.shape)
    rows = []
    summaries = []
    tolerances = cfg["precision"]["gradient"]
    graph = multi.relations
    independent = MultiAgentWorldModel(multi.single)
    for h in cfg["horizons"]:
        base = actions[:h]

        def score(control, team):
            batch = control.shape[0]
            aa = base.expand(-1, batch, -1, -1) + (control @ basis).unsqueeze(0)
            states = PhysicalState(state.rep.expand(batch, -1, -1), state.aux.expand(batch, -1, -1))
            trajectory = multi.imagine(states, aa, context.expand(batch, -1, -1))
            return rollout_value(graph, trajectory, aa, previous.expand(batch,-1,-1),
                                 ref.expand(batch,-1,-1), cfg["task"], team)

        control = origin.unsqueeze(0).clone().requires_grad_()
        individual, = torch.autograd.grad(score(control, False).sum(), control)
        analytic, = torch.autograd.grad(score(control, True).sum(), control)
        analytic = analytic[0]
        full_actions = base.clone().requires_grad_()
        physical_b2 = independent.imagine(state, full_actions, context)
        # Attaching/using relations only at the task layer must preserve transitions.
        physical_b3 = multi.imagine(state, full_actions, context)
        full_grad, = torch.autograd.grad(rollout_value(graph, physical_b3, full_actions, previous,
                                                       ref, cfg["task"], True).sum(), full_actions)
        assert torch.equal(physical_b2.rep, physical_b3.rep) and torch.equal(physical_b2.aux, physical_b3.aux)
        individual = individual[0]
        summaries.append({"horizon": h, "team_minus_individual_gradient_norm": (analytic-individual).norm().item(),
                          "full_agent_gradient_norms": full_grad.norm(dim=-1).square().sum((0,1)).sqrt().tolist(),
                          "b2_b3_prediction_max_abs": (physical_b2.rep-physical_b3.rep).abs().max().item()})
        if not torch.isfinite(full_grad).all() or min(summaries[-1]["full_agent_gradient_norms"]) <= 0:
            raise RuntimeError(f"Team objective lacks a finite nonzero gradient for an agent at H={h}")
        for epsilon in cfg["epsilons"]:
            with torch.no_grad():
                values = score(torch.cat((epsilon*controls, -epsilon*controls)), True)
                numeric = ((values[:len(controls)] - values[len(controls):])/(2*epsilon)).reshape_as(analytic)
            norm_g = analytic.norm().item()
            norm_f = numeric.norm().item()
            relative = (numeric-analytic).norm().item() / max(norm_g, tolerances["near_zero"])
            cosine = torch.nn.functional.cosine_similarity(analytic.flatten(), numeric.flatten(), dim=0).item()
            active = (analytic.abs() > tolerances["near_zero"]) | (numeric.abs() > tolerances["near_zero"])
            sign_agreement = (analytic[active].sign() == numeric[active].sign()).double().mean().item()
            norm_ratio = norm_f / max(norm_g, tolerances["near_zero"])
            formal = h <= 5
            passed = (cosine >= tolerances["min_cosine"] and relative <= tolerances["max_rel_error"]
                      and sign_agreement >= tolerances["min_sign_agreement"]
                      and tolerances["min_norm_ratio"] <= norm_ratio <= tolerances["max_norm_ratio"])
            rows.append({"horizon": h, "epsilon": epsilon, "space": "all_9_predeclared_control_coordinates",
                         "formal": formal, "cosine": cosine, "relative_error": relative,
                         "sign_agreement": sign_agreement, "norm_ratio": norm_ratio,
                         "active_coordinates": active.sum().item(), "analytic_norm": norm_g,
                         "analytic_gradient": analytic.flatten().tolist(), "finite_difference": numeric.flatten().tolist(),
                         "passed": passed})
    return rows, summaries
