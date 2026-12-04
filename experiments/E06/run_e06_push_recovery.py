"""E06 (Route 3): External Push Disturbance Team Recovery on Real MuJoCo Warp.

Tests whether our trained M4 (SuperMimic BPTT + DreamerV3 Critic + Residual RSSM) policy
zero-shot detects a sudden physical push on Robot 1 (center leader), slows down teammates
(Robots 0 & 2) to wait and avoid collision, and smoothly regroups into V-formation.
"""

import csv
import json
import sys
import time
from pathlib import Path

import torch
import warp as wp

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "E03"))
sys.path.insert(0, str(ROOT / "experiments" / "E04"))
sys.path.insert(0, str(ROOT / "experiments" / "E05"))
sys.path.insert(0, "/mnt/d/supermimic")

from models.graph_interaction import GraphInteractionModel
from models.single_agent_world_model import PhysicalState
from residual_rssm import ResidualRSSM
from run_e05_ablations import RSSMHighLevelActor
from rl_velocity import fall_termination
from supermimic.tasks.task_spec import build_actor_obs_td
from train_e04_hierarchical import (
    build_hi_features,
    load_velocity_sim_and_models,
    reset_upright_walking,
    step_hierarchical_reward,
    v_formation,
)


@torch.no_grad()
def run_push_experiment(
    env, wm, vel_actor, graph, actor, rssm, num_teams, num_agents, seed,
    steps=250, push_start=60, push_end=72, push_force_xy=(-130.0, 55.0),
    use_m4=True, cruise_vx=0.70, record_team0=False,
):
    device = env.device
    rep_mod = wm.representation
    base = env.unwrapped
    stream = wp.stream_from_torch(torch.cuda.current_stream())

    # Identify pelvis body index in MuJoCo model (body 1 is pelvis right after world body 0)
    pelvis_body_id = 1
    total_envs = num_teams * num_agents
    pushed_env_ids = torch.arange(1, total_envs, num_agents, device=device)  # Robot 1 in every team

    with wp.ScopedStream(stream):
        obs, history, _, ctx_flat = reset_upright_walking(
            env, wm, vel_actor, num_teams, num_agents, seed, cruise_vx=cruise_vx
        )
        ideal_off = v_formation(device, torch.float32, num_teams, num_agents)
        aux0_local = rep_mod.extract_aux_state(obs["full_state"]).reshape(num_teams, num_agents, 7)
        # Start cleanly IN ideal V-formation so the push disturbance & regrouping is crystal clear!
        world_off = torch.zeros_like(ideal_off)
        world_off[..., :2] = ideal_off[..., :2] - aux0_local[..., :2]

        cruise_vel_w = torch.tensor([cruise_vx, 0.0, 0.0], device=device).view(1, 1, 3).expand(num_teams, num_agents, 3)
        reference = torch.cat((ideal_off, cruise_vel_w), dim=-1)
        prev_cmd = cruise_vel_w.clone()
        h_rssm, z_rssm = rssm.init_state((num_teams, num_agents), device) if use_m4 else (None, None)

        forms, syncs, min_dists, rewards = [], [], [], []
        teammate_vx, leader_vx = [], []
        falls = torch.zeros(num_teams, dtype=torch.bool, device=device)

        demo = (
            {
                "qpos": [],
                "world_off": world_off[0].cpu(),
                "ideal_off": ideal_off[0].cpu(),
                "formation_err": [],
                "sync_err": [],
                "min_dist": [],
                "leader_vx": [],
                "wing_vx": [],
                "push_active": [],
                "push_force_xy": push_force_xy,
            }
            if record_team0
            else None
        )

        xfrc_torch = wp.to_torch(base.sim.wp_data.xfrc_applied)

        for t in range(steps):
            rep_t = rep_mod.represent(obs["full_state"]).reshape(num_teams, num_agents, -1)
            aux_local = rep_mod.extract_aux_state(obs["full_state"]).reshape(num_teams, num_agents, 7)
            aux_world = torch.cat((aux_local[..., :3] + world_off, aux_local[..., 3:]), dim=-1)
            state_w = PhysicalState(rep_t, aux_world)

            if record_team0:
                qpos_3 = wp.to_torch(base.sim.wp_data.qpos)[:num_agents].clone().cpu()
                demo["qpos"].append(qpos_3)

            af, _ = build_hi_features(graph, state_w, reference, cruise_vel_w)
            if use_m4:
                h_rssm, z_rssm, _, _ = rssm.observe_step(h_rssm, z_rssm, prev_cmd, af, deterministic=True)
                cmd = actor(af, h_rssm, z_rssm)
            else:
                cmd = cruise_vel_w.clone()

            # Apply physical external push force on Robot 1's pelvis during [push_start, push_end)
            push_on = push_start <= t < push_end
            xfrc_torch.zero_()
            if push_on:
                xfrc_torch[pushed_env_ids, pelvis_body_id, 0] = push_force_xy[0]
                xfrc_torch[pushed_env_ids, pelvis_body_id, 1] = push_force_xy[1]

            gt_rep = rep_mod.represent(obs["full_state"])
            sensor = rep_mod.compute_actor_sensor(gt_rep, ctx_flat, sim_actor_obs=obs["actor"])
            history = torch.cat((history[:, 1:], sensor.unsqueeze(1)), dim=1)
            act = vel_actor(build_actor_obs_td({"velocity": cmd.reshape(-1, 3)}, history))
            obs, _, _, _ = env.step(act)
            torch.cuda.synchronize()

            falls = falls | fall_termination(base).reshape(num_teams, num_agents).any(-1)

            rep_nxt = rep_mod.represent(obs["full_state"]).reshape(num_teams, num_agents, -1)
            aux_nxt_l = rep_mod.extract_aux_state(obs["full_state"]).reshape(num_teams, num_agents, 7)
            aux_nxt_w = torch.cat((aux_nxt_l[..., :3] + world_off, aux_nxt_l[..., 3:]), dim=-1)
            st_nxt = PhysicalState(rep_nxt, aux_nxt_w)
            r_t, _, comps = step_hierarchical_reward(graph, st_nxt, cmd, prev_cmd, reference, cruise_vel_w)
            prev_cmd = cmd.clone()

            vel_w = graph.root_velocity(st_nxt)  # [B, 3, 3]
            l_vx = vel_w[:, 1, 0].cpu()
            w_vx = 0.5 * (vel_w[:, 0, 0] + vel_w[:, 2, 0]).cpu()

            rewards.append(r_t.cpu())
            forms.append(comps["formation"].sqrt().cpu())
            syncs.append(comps["consensus"].sqrt().cpu())
            min_dists.append(comps["min_dist"].cpu())
            leader_vx.append(l_vx)
            teammate_vx.append(w_vx)

            if record_team0:
                demo["formation_err"].append(float(comps["formation"][0].sqrt().item()))
                demo["sync_err"].append(float(comps["consensus"][0].sqrt().item()))
                demo["min_dist"].append(float(comps["min_dist"][0].item()))
                demo["leader_vx"].append(float(l_vx[0].item()))
                demo["wing_vx"].append(float(w_vx[0].item()))
                demo["push_active"].append(bool(push_on))

        xfrc_torch.zero_()
        if record_team0:
            demo["qpos"] = torch.stack(demo["qpos"])

        forms_t = torch.stack(forms)  # [T, B]
        wing_vx_t = torch.stack(teammate_vx)  # [T, B]
        return {
            "total_return": float(torch.stack(rewards).sum(0).mean()),
            "pre_push_form_rmse_m": float(forms_t[40:push_start].mean()),
            "peak_post_push_form_rmse_m": float(forms_t[push_start : push_start + 50].amax(dim=0).mean()),
            "final_recovered_form_rmse_m": float(forms_t[-25:].mean()),
            "wing_min_vx_after_push_ms": float(wing_vx_t[push_start : push_start + 50].amin(dim=0).mean()),
            "min_dist_overall_m": float(torch.stack(min_dists).amin(dim=0).mean()),
            "final_min_dist_m": float(torch.stack(min_dists)[-25:].mean()),
            "fall_rate": float(falls.float().mean()),
        }, demo


def main():
    t0 = time.perf_counter()
    num_teams, num_agents, cruise_vx = 8, 3, 0.70
    device = "cuda:0"
    env, wm, vel_actor = load_velocity_sim_and_models(num_teams * num_agents, device=device)
    try:
        graph = GraphInteractionModel(wm.representation.num_bodies, sigma=2.0).to(device)
        rssm = ResidualRSSM(obs_dim=19, cmd_dim=3, deter_dim=64, num_cats=8, num_classes=8).to(device)
        actor = RSSMHighLevelActor(obs_dim=19, rssm_feat_dim=rssm.feat_dim, hidden_dim=128, cruise_vx=cruise_vx).to(device)
        ckpt = torch.load(ROOT / "experiments/E05/e05_full_rssm_ckpt.pt", map_location=device, weights_only=True)
        actor.load_state_dict(ckpt["actor"])
        rssm.load_state_dict(ckpt["rssm"])
        actor.eval()
        rssm.eval()

        print("=== E06 Baseline: External Push on Robot 1 (F = [-130N, +55N], 0.24s) ===", flush=True)
        base_m, base_demo = run_push_experiment(
            env, wm, vel_actor, graph, actor, rssm, num_teams, num_agents, seed=96001,
            use_m4=False, cruise_vx=cruise_vx, record_team0=True,
        )
        print("Baseline:", json.dumps(base_m, indent=2), flush=True)

        print("=== E06 M4 Full (SuperMimic x DreamerV3 + RSSM, ZERO-SHOT) ===", flush=True)
        m4_m, m4_demo = run_push_experiment(
            env, wm, vel_actor, graph, actor, rssm, num_teams, num_agents, seed=96001,
            use_m4=True, cruise_vx=cruise_vx, record_team0=True,
        )
        print("M4 Full:", json.dumps(m4_m, indent=2), flush=True)

        torch.save({"baseline": base_demo, "m4": m4_demo}, HERE / "e06_push_demo.pt")
        rows = [{"method": "baseline_cruise"} | base_m, {"method": "m4_supermimic_dreamerv3_rssm"} | m4_m]
        with (ROOT / "reports" / "E06_push_recovery_summary.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        summary = {
            "baseline": base_m,
            "m4_zero_shot": m4_m,
            "final_form_error_reduction_pct": 100.0
            * (base_m["final_recovered_form_rmse_m"] - m4_m["final_recovered_form_rmse_m"])
            / max(base_m["final_recovered_form_rmse_m"], 1e-8),
            "elapsed_seconds": time.perf_counter() - t0,
        }
        (HERE / "e06_summary.json").write_text(json.dumps(summary, indent=2))
        print("=== E06 COMPLETE ===", flush=True)
        print(json.dumps(summary, indent=2), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
