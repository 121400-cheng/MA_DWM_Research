"""R5: Closed-loop residual action optimization (Joint vs Individual + stability lambda sweep)."""

import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from r3_r4_closed_loop_gradient import ClosedLoopEvaluator, build_team_frames


def optimize_residual_wm(ev, horizon, team, stability_lambda, steps=15, lr=0.025, trust_inf=0.15):
    """Optimize closed-loop action residual delta [H, B, N, 29] inside the differentiable world model."""
    t0 = time.perf_counter()
    delta = torch.zeros(
        horizon, ev.num_teams, ev.num_agents, 29, device=ev.device, requires_grad=True
    )
    opt = torch.optim.Adam([delta], lr=lr)
    with torch.no_grad():
        j_wm_init = ev.wm_rollout_value(delta, team=True, stability_lambda=0.5).detach()

    for _ in range(steps):
        opt.zero_grad()
        val = ev.wm_rollout_value(delta, team=team, stability_lambda=stability_lambda)
        loss = -val.sum()
        loss.backward()
        opt.step()
        with torch.no_grad():
            delta.clamp_(-trust_inf, trust_inf)

    with torch.no_grad():
        j_wm_final_unified = ev.wm_rollout_value(delta, team=True, stability_lambda=0.5).detach()
    elapsed = time.perf_counter() - t0
    return delta.detach().cpu(), j_wm_init.cpu(), j_wm_final_unified.cpu(), elapsed


def main():
    t0 = time.perf_counter()
    cfg = json.loads((HERE / "protocol.json").read_text())
    num_teams = 12
    num_agents = 3
    horizons = [10, 20]
    frames = build_team_frames(cfg["formal_frames"], num_teams=num_teams, num_agents=num_agents)
    trust_inf = cfg["residual_max_inf"]

    methods = [
        ("baseline", None, None),
        ("individual_lam0.5", False, 0.5),
        ("joint_lam0.0", True, 0.0),
        ("joint_lam0.5", True, 0.5),
        ("joint_lam2.0", True, 2.0),
    ]

    ev = ClosedLoopEvaluator(cfg, frames, num_teams=num_teams, num_agents=num_agents, stability_lambda=0.5)
    try:
        rows = []
        summary_rows = []

        for h in horizons:
            print(f"=== R5 Horizon H={h} ===", flush=True)
            # Unified evaluation: always evaluate real sim with team=True, stability_lambda=0.5
            base_ret_d, base_comp_d, _, base_fall_d = ev.eval_real_sim(
                h, residual=None, horizons=[h], team=True, stability_lambda=0.5
            )
            base_ret = base_ret_d[h]

            for name, team_flag, stab_lam in methods:
                if name == "baseline":
                    delta = torch.zeros(h, num_teams, num_agents, 29)
                    pred_improv = torch.zeros(num_teams)
                    opt_time = 0.0
                    sim_ret = base_ret
                    comps = base_comp_d[h]
                    falls = base_fall_d[h]
                else:
                    delta, j_wm0, j_wm1, opt_time = optimize_residual_wm(
                        ev, h, team=team_flag, stability_lambda=stab_lam, steps=15, lr=0.025, trust_inf=trust_inf
                    )
                    pred_improv = j_wm1 - j_wm0
                    sim_ret_d, sim_comp_d, _, sim_fall_d = ev.eval_real_sim(
                        h, residual=delta, horizons=[h], team=True, stability_lambda=0.5
                    )
                    sim_ret = sim_ret_d[h]
                    comps = sim_comp_d[h]
                    falls = sim_fall_d[h]

                sim_improv = sim_ret - base_ret
                form_err = comps["formation"].mean(0)  # [B]
                sync_err = comps["consensus"].mean(0)  # [B]
                track_err = comps["track"].mean(0)     # [B]
                stab_err = comps["stability"].mean(0)  # [B]
                max_term = comps["term_prob"].amax(dim=(0, 2))  # [B]
                act_rms = delta.square().mean(dim=(0, 2, 3)).sqrt()
                act_linf = delta.abs().amax(dim=(0, 2, 3))

                for b in range(num_teams):
                    rows.append(
                        {
                            "horizon": h,
                            "method": name,
                            "team_id": b,
                            "predicted_team_improv": float(pred_improv[b]),
                            "simulated_team_improv": float(sim_improv[b]),
                            "improved": bool(sim_improv[b] > 0),
                            "formation_error": float(form_err[b]),
                            "velocity_sync_error": float(sync_err[b]),
                            "speed_track_error": float(track_err[b]),
                            "stability_cost": float(stab_err[b]),
                            "max_term_prob": float(max_term[b]),
                            "fell": bool(falls[b]),
                            "action_dev_rms": float(act_rms[b]),
                            "action_dev_linf": float(act_linf[b]),
                            "opt_runtime_s": opt_time,
                        }
                    )

                s = {
                    "horizon": h,
                    "method": name,
                    "mean_pred_improv": float(pred_improv.mean()),
                    "mean_sim_improv": float(sim_improv.mean()),
                    "true_improve_rate": float((sim_improv > 0).float().mean()),
                    "mean_formation_error": float(form_err.mean()),
                    "mean_velocity_sync_error": float(sync_err.mean()),
                    "mean_speed_track_error": float(track_err.mean()),
                    "mean_stability_cost": float(stab_err.mean()),
                    "mean_max_term_prob": float(max_term.mean()),
                    "fall_rate": float(falls.float().mean()),
                    "mean_action_dev_rms": float(act_rms.mean()),
                    "opt_runtime_s": opt_time,
                }
                summary_rows.append(s)
                print(json.dumps(s), flush=True)

        with (HERE / "r5_optimization_by_team.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        with (ROOT / "reports" / "E02R_optimization_summary.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            w.writeheader()
            w.writerows(summary_rows)

        out = {
            "protocol_sha256": hashlib.sha256((HERE / "protocol.json").read_bytes()).hexdigest(),
            "num_teams": num_teams,
            "num_agents": num_agents,
            "trust_inf": trust_inf,
            "summary": summary_rows,
            "elapsed_seconds": time.perf_counter() - t0,
        }
        (HERE / "r5_summary.json").write_text(json.dumps(out, indent=2))
        print("=== R5 COMPLETE ===", flush=True)
    finally:
        ev.close()


if __name__ == "__main__":
    main()
