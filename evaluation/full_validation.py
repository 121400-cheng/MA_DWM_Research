"""Continue E01 only after the original CUDA N=1 gate passes."""

import csv
import torch

from supermimic.models import Dynamics
from models.graph_interaction import GraphInteractionModel
from models.multi_agent_world_model import MultiAgentWorldModel
from models.single_agent_world_model import SingleAgentWorldModel
from evaluation import cross_agent_jacobian, gradient_validation, multi_agent_consistency, permutation_test, scalability_test
from evaluation.io import write_csv, write_json
from evaluation.plots import render


def precision_copy(wm):
    # This is the same model and checkpoint, lifted to FP64 on CPU for comparisons.
    # apply_prediction uses input tensors plus scalar dt, decimation and body count.
    hidden = tuple(m.out_features for m in wm.dynamics.mlp if isinstance(m, torch.nn.Linear))[:-1]
    native = Dynamics(wm.representation, wm.num_actions, wm.sim_context.output_dim,
                      wm.dynamics.action_scale.cpu(), wm.dynamics.action_offset.cpu(), hidden).double()
    native.load_state_dict(wm.dynamics.state_dict())
    return SingleAgentWorldModel(native.eval().requires_grad_(False), wm.sim_context.output_dim)


def require(rows, label):
    print(f"{label}: {sum(row['passed'] for row in rows)}/{len(rows)}", flush=True)
    if not rows or not all(row["passed"] for row in rows):
        raise RuntimeError(f"E01 gate failed: {label}")


def evaluate_remaining(root, cfg, wm, cuda_model, fixture, ns, status):
    reports = root / "reports"
    exp = root / "experiments/E01"
    cpu = {key: value.cpu().double() if value.is_floating_point() else value.cpu()
           for key, value in fixture.items() if isinstance(value, torch.Tensor)}
    graph = GraphInteractionModel(wm.representation.num_bodies, cfg["task"]["sigma_m"])
    model = MultiAgentWorldModel(precision_copy(wm), graph)
    status["stage"] = "B1 vs B2 independent dynamics"
    consistency = multi_agent_consistency.evaluate(model, cpu, cfg)
    write_csv(reports / "E01_multi_agent_consistency.csv", consistency)
    require(consistency, status["stage"])
    status["consistency_checks"] = len(consistency)

    status["stage"] = "permutation, masks and reference checks"
    permutation = permutation_test.evaluate(model, cpu, cfg)
    write_csv(reports / "E01_permutation.csv", permutation)
    require(permutation, status["stage"])
    status["permutation_checks"] = len(permutation)

    status["stage"] = "full cross-agent action Jacobian"
    jacobian = cross_agent_jacobian.evaluate(model, cpu, cfg)
    write_csv(reports / "E01_cross_agent_jacobian.csv", jacobian)
    require(jacobian, status["stage"])
    status["jacobian_blocks"] = len(jacobian)
    status["jacobian_offdiag_max"] = max(r["max_abs"] for r in jacobian if r["target"] != r["source"])

    status["stage"] = "team reward gradient"
    gradients, joint_stats = gradient_validation.evaluate(model, cpu, cfg)
    write_csv(reports / "E01_gradient_validation.csv", gradients)
    write_json(exp / "joint_task.json", joint_stats)
    formal = [r for r in gradients if r["formal"]]
    require(formal, status["stage"])
    status["gradient_formal_checks"] = len(formal)
    status["gradient_exploratory_checks"] = len(gradients) - len(formal)
    status["gradient_exploratory_passes"] = sum(r["passed"] for r in gradients if not r["formal"])
    status["gradient_formal_min_cosine"] = min(r["cosine"] for r in formal)
    status["gradient_formal_max_relative_error"] = max(r["relative_error"] for r in formal)

    status["stage"] = "CUDA profiling and plot rendering"
    profile = scalability_test.evaluate(cuda_model, fixture, cfg)
    write_csv(reports / "E01_scalability.csv", profile)
    n8 = {r["method"]: r["median_ms"] for r in profile if r["agents"] == 8}
    status["n8_serial_median_ms"] = n8["B0_B1_native_loop"]
    status["n8_batch_median_ms"] = n8["B2_shared_batch"]
    with (reports / "E01_single_agent_equivalence.csv").open(encoding="utf-8") as source:
        n1 = [dict(row, max_abs=float(row["max_abs"])) for row in csv.DictReader(source)]
    render(root, n1, consistency, gradients, jacobian, profile)
    status["stage"] = "all E01 checks and render complete"
