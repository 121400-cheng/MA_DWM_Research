"""R2: Verify revised team reward (detached weights + stability term) inside world model (G1 vs G2)."""

import csv
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from adapters.supermimic_adapter import load_original
from evaluation.full_validation import precision_copy
from evaluation.multi_agent_consistency import scenario
from models.graph_interaction import GraphInteractionModel
from models.multi_agent_world_model import MultiAgentWorldModel
from models.single_agent_world_model import PhysicalState
from revised_reward import rollout_value_revised


def check_weight_detach_gaming(graph, fixture, cfg):
    """Demonstrate why detaching w_ij eliminates the weight-dilution exploit."""
    state, _, _, ids = scenario(fixture, 3, b=1)
    # Place agent 2 far off formation (+1.5m in y) while agents 0 & 1 are near target
    base_form = state.aux.new_tensor([[[0.0, 0.0, 0.0], [0.0, 0.8, 0.0], [0.0, 1.6, 0.0]]])
    perturbed_pos = state.aux[..., :3] + base_form
    perturbed_pos[0, 2, 1] += 1.5  # large error on agent 2
    ref = torch.cat(
        (state.aux[..., :3] + base_form, fixture["reference_body_linear_velocity"][0, :, 0][ids]),
        dim=-1,
    )
    out = {}
    for detach in (False, True):
        pos = perturbed_pos.clone().detach().requires_grad_(True)
        aux = torch.cat((pos, state.aux[..., 3:]), dim=-1)
        st = PhysicalState(state.rep, aux)
        rel = graph(st, reference=ref)
        w = rel.weight.detach() if detach else rel.weight
        pair_mass = w.sum((-2, -1)).clamp_min(1e-12)
        offset_err = rel.edge[..., :3] - rel.edge[..., 8:11]
        form_cost = (w * offset_err.square().sum(-1)).sum((-2, -1)) / pair_mass
        (grad_pos,) = torch.autograd.grad(form_cost.sum(), pos)
        # Positive y error (+1.5m) SHOULD produce a positive d(cost)/dy (so -grad pulls agent 2 back in -y)
        out[f"detach_{detach}_agent2_dy_grad"] = float(grad_pos[0, 2, 1].item())
    return out


def main():
    t0 = time.perf_counter()
    cfg = json.loads((HERE / "protocol.json").read_text())
    e01_cfg = json.loads((ROOT / "configs/e01.json").read_text())
    tolerances = e01_cfg["precision"]["gradient"]

    e00_cfg = json.loads((ROOT / "configs/e00.json").read_text())
    e00_cfg["checkpoint"] = str(ROOT / "checkpoints")
    torch.set_num_threads(e01_cfg["cpu_threads"])
    env, _, wm, _, _, _ = load_original(e00_cfg)
    try:
        single = precision_copy(wm)
        body_count = wm.representation.num_bodies
    finally:
        env.close()

    raw_fixture = torch.load(ROOT / "experiments/E00/fixture.pt", map_location="cpu", weights_only=True)
    fixture = {
        k: v.cpu().double() if v.is_floating_point() else v.cpu()
        for k, v in raw_fixture.items()
        if isinstance(v, torch.Tensor)
    }
    graph = GraphInteractionModel(body_count, cfg["task"]["sigma_m"])
    multi = MultiAgentWorldModel(single, relations=graph)

    gaming_check = check_weight_detach_gaming(graph, fixture, cfg)
    print("Weight-detach exploit check:", json.dumps(gaming_check, indent=2), flush=True)

    state, actions, context, ids = scenario(fixture, 3, b=1)
    state = PhysicalState(state.rep.double(), state.aux.double())
    actions = actions.double()
    context = context.double()
    formation = state.aux.new_tensor([[[0.0, 0.0, 0.0], [0.0, 0.8, 0.0], [0.0, 1.6, 0.0]]])
    world_aux = torch.cat((state.aux[..., :3] + formation, state.aux[..., 3:]), dim=-1)
    state = PhysicalState(state.rep, world_aux)
    ref = torch.cat(
        (world_aux[..., :3], fixture["reference_body_linear_velocity"][0, :, 0][ids].double()),
        dim=-1,
    )
    previous = fixture["initial_prev_action"][ids].double()

    coordinates = torch.tensor([0, 3, 7])
    basis = torch.nn.functional.one_hot(coordinates, num_classes=actions.shape[-1]).to(actions)
    origin = torch.zeros(3, 3, dtype=actions.dtype)
    controls = torch.eye(origin.numel(), dtype=actions.dtype).reshape(-1, *origin.shape)

    rows = []
    for lam in cfg["r2_stability_lambdas"]:
        for h in cfg["r4_horizons"]:
            base = actions[:h]

            def score(control, team):
                batch = control.shape[0]
                aa = base.expand(-1, batch, -1, -1) + (control @ basis).unsqueeze(0)
                states = PhysicalState(
                    state.rep.expand(batch, -1, -1), state.aux.expand(batch, -1, -1)
                )
                traj = multi.imagine(states, aa, context.expand(batch, -1, -1))
                return rollout_value_revised(
                    graph,
                    traj,
                    aa,
                    previous.expand(batch, -1, -1),
                    ref.expand(batch, -1, -1),
                    cfg["task"],
                    team=team,
                    stability_lambda=lam,
                    weight_mode="reference",
                )

            control = origin.unsqueeze(0).clone().requires_grad_()
            (analytic,) = torch.autograd.grad(score(control, True).sum(), control)
            analytic = analytic[0]

            for eps in cfg["r2_epsilons"]:
                with torch.no_grad():
                    vals = score(torch.cat((eps * controls, -eps * controls)), True)
                    numeric = ((vals[: len(controls)] - vals[len(controls) :]) / (2 * eps)).reshape_as(
                        analytic
                    )
                norm_g = analytic.norm().item()
                norm_f = numeric.norm().item()
                rel = (numeric - analytic).norm().item() / max(norm_g, tolerances["near_zero"])
                cos = torch.nn.functional.cosine_similarity(
                    analytic.flatten(), numeric.flatten(), dim=0
                ).item()
                active = (analytic.abs() > tolerances["near_zero"]) | (
                    numeric.abs() > tolerances["near_zero"]
                )
                sign_agr = (analytic[active].sign() == numeric[active].sign()).double().mean().item()
                ratio = norm_f / max(norm_g, tolerances["near_zero"])
                passed = (
                    cos >= tolerances["min_cosine"]
                    and rel <= tolerances["max_rel_error"]
                    and sign_agr >= tolerances["min_sign_agreement"]
                    and tolerances["min_norm_ratio"] <= ratio <= tolerances["max_norm_ratio"]
                )
                rows.append(
                    {
                        "stability_lambda": lam,
                        "horizon": h,
                        "epsilon": eps,
                        "cosine": cos,
                        "relative_error": rel,
                        "sign_agreement": sign_agr,
                        "norm_ratio": ratio,
                        "analytic_norm": norm_g,
                        "passed": passed,
                    }
                )

    with (HERE / "r2_gradient_validation.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    summary = {
        "weight_detach_check": gaming_check,
        "total_checks": len(rows),
        "passed_checks": sum(r["passed"] for r in rows),
        "min_cosine": min(r["cosine"] for r in rows),
        "max_relative_error": max(r["relative_error"] for r in rows),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    (HERE / "r2_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
