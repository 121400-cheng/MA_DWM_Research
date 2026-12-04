"""Strict B0 vs B2(N=1) using the same weights, layout and precision."""

import torch
from evaluation.original_probe import actor_probe
from models.single_agent_world_model import PhysicalState


def difference(a, b):
    a = a.detach().double().flatten()
    b = b.detach().double().flatten()
    delta = (a - b).abs()
    an, bn = a.norm().item(), b.norm().item()
    cosine = (torch.dot(a, b).item() / (an * bn) if an and bn else float(an == bn))
    return {"max_abs": delta.max().item(), "mean_abs": delta.mean().item(),
            "relative_l2": delta.norm().item() / max(an, 1e-15),
            "cosine": min(1.0, max(-1.0, cosine))}


def evaluate(env, runner, wm, actor, critic, learner, multi, fixture, cfg, seed):
    def bridge(rep, action, aux, context):
        result = multi.step(PhysicalState(rep[:, None], aux[:, None]), action[:, None], context[:, None])
        return result.aux[:, 0], result.rep[:, 0]

    rows = []
    def compare(name, left, right, native=False):
        limit = cfg["native_reference_replay"] if native else cfg["n1"]
        ok = bool(torch.isfinite(left).all() and torch.isfinite(right).all() and
                  torch.allclose(left, right, **limit))
        rows.append({"quantity": name, **difference(left, right), **limit, "passed": ok})

    with torch.no_grad():
        state = PhysicalState(fixture["sim_rep"][0, :1], fixture["sim_aux"][0, :1])
        action = fixture["actions"][:, :1].contiguous()
        context = fixture["context"][:1]
        old_aux, old_rep = wm.dynamics(state.rep, action[0], state.aux, context)
        predicted = multi.imagine(PhysicalState(state.rep[:, None], state.aux[:, None]),
                                  action[:, :, None], context[:, None])
        compare("one_step_rep", old_rep, predicted.rep[1, :, 0])
        compare("one_step_aux", old_aux, predicted.aux[1, :, 0])
        # Original learner rolls over one fewer action than the input window.
        native_rep, native_aux = learner._rollout(state.rep, action.transpose(0, 1), state.aux, context)
        compare("32_step_rep_first_31", native_rep, predicted.rep[1:-1, :, 0].transpose(0, 1))
        compare("32_step_aux_first_31", native_aux, predicted.aux[1:-1, :, 0].transpose(0, 1))
        final_aux, final_rep = wm.dynamics(native_rep[:, -1], action[-1], native_aux[:, -1], context)
        compare("32_step_final_rep", final_rep, predicted.rep[-1, :, 0])
        compare("32_step_final_aux", final_aux, predicted.aux[-1, :, 0])
        h = runner.wm.horizon
        target = (fixture["sim_rep"][1:h, :1].transpose(0, 1),
                  fixture["sim_aux"][1:h, :1].transpose(0, 1))
        original_loss, groups = learner._compute_losses(native_rep[:, :h-1], native_aux[:, :h-1], *target)
        wrapped_loss, wrapped_groups = learner._compute_losses(
            predicted.rep[1:h, :, 0].transpose(0, 1), predicted.aux[1:h, :, 0].transpose(0, 1), *target)
        compare("world_model_loss", original_loss, wrapped_loss)
        compare("world_model_loss_groups", groups, wrapped_groups)
        compare("frozen_original_loss_replay", fixture["loss"], original_loss, native=True)
        compare("state_normalization", wm.dynamics.state_normalizer._std,
                fixture["state_normalization"]["_std"])
        compare("action_normalization", wm.dynamics.action_normalizer._std,
                fixture["action_normalization"]["_std"])

    def action_grad(dynamics):
        current = action[0].clone().requires_grad_()
        nxt_aux, nxt_rep = dynamics(state.rep, current, state.aux, context)
        return torch.autograd.grad(nxt_rep.square().mean() + nxt_aux.square().mean(), current)[0]

    native_action_grad = action_grad(wm.dynamics)
    compare("action_gradient", native_action_grad, action_grad(bridge))
    compare("frozen_original_action_gradient_replay", fixture["action_gradient"], native_action_grad, native=True)
    original = actor_probe(env, runner, wm, actor, critic, wm.dynamics, fixture, seed, 5)
    wrapped = actor_probe(env, runner, wm, actor, critic, bridge, fixture, seed, 5)
    for key in original:
        compare(f"actor_rollout_{key}", original[key], wrapped[key])
    compare("frozen_original_actor_gradient_replay", fixture["actor_probe"]["actor_grad"], original["actor_grad"], native=True)
    compare("dynamics_parameter_count",
            torch.tensor(sum(p.numel() for p in wm.dynamics.parameters())),
            torch.tensor(sum(p.numel() for p in multi.parameters())))
    return rows, predicted
