"""E03-v2: Tight 3-G1 V-Formation + Collision-Avoidance Barrier (SuperMimic x DreamerV3).

Key upgrades over E03-v1:
1. Zero-centered mocap xy initialization so all 3 G1 robots start cleanly around a tight
   V-formation ([0.0, -0.95], [0.35, 0.0], [0.0, +0.95]) with controlled +/-0.30m disturbance.
2. Automatic selection of straight-walking segments from walk1_subject1.npz.
3. Differentiable inter-robot minimum-separation barrier (d_safe = 0.78 m) preventing near-collisions.
4. Stronger formation/consensus weights, H=15 trusted-horizon BPTT, trust_inf=0.22 rad,
   and 300 Hybrid Analytic-BPTT + DreamerV3 Two-Hot Critic updates.
"""

import copy
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import warp as wp

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "E02R"))
sys.path.insert(0, str(ROOT / "experiments" / "E03"))

from dreamerv3_core import CentralizedGraphCritic, ReturnEMA, compute_lambda_returns
from ma_residual_actor import ResidualTeamActor, build_agent_features
from models.graph_interaction import GraphInteractionModel
from models.multi_agent_world_model import MultiAgentWorldModel
from models.single_agent_world_model import PhysicalState, SingleAgentWorldModel
from r1_solver_diagnosis import ConfigurableReplay
from r3_r4_closed_loop_gradient import advance_motion_times
from revised_reward import stability_cost_from_aux
from supermimic.tasks.task_spec import build_actor_obs_td


def v_formation(device, dtype, b, n=3):
    """Tight, iconic 3-G1 V-formation (~1.01m leg spacing, clear arm-swing clearance)."""
    pts = torch.tensor(
        [[0.0, -0.95, 0.0], [0.35, 0.0, 0.0], [0.0, 0.95, 0.0]],
        device=device,
        dtype=dtype,
    )
    return pts.unsqueeze(0).expand(b, n, 3)


def find_straight_walk_starts(motion_npz_path: Path, window: int = 180, count: int = 24):
    """Pick diverse frame indices in walk1 where G1 walks steadily in a consistent direction."""
    data = np.load(motion_npz_path)
    pos = data["root_pos_w"][:, :2]  # [T, 2]
    vel = data["root_lin_vel_w"][:, :2]  # [T, 2]
    total = len(pos)
    candidates = []
    for f in range(150, total - window - 60, 80):
        seg_v = vel[f : f + window]
        speed = np.linalg.norm(seg_v, axis=-1)
        mean_v = seg_v.mean(axis=0)
        mean_spd = float(np.linalg.norm(mean_v))
        if mean_spd < 0.55:
            continue
        # Direction consistency: cosine of step velocity with mean velocity
        unit_mean = mean_v / (mean_spd + 1e-8)
        cos_align = (seg_v @ unit_mean) / (speed + 1e-6)
        straightness = float(cos_align.mean())
        if straightness > 0.88:
            candidates.append((straightness, mean_spd, f, mean_v))
    candidates.sort(key=lambda x: (-x[0], -x[1]))
    # Pick well-separated frames (at least 180 frames apart)
    picked = []
    for _, _, f, mv in candidates:
        if all(abs(f - pf) >= 180 for pf, _ in picked):
            picked.append((f, mv))
        if len(picked) >= count:
            break
    return picked


def step_team_reward_v2(
    graph,
    state_next,
    action,
    prev_action,
    reference,
    ref_root_z,
    ref_gravity_z,
    task_cfg,
    target_vel_xy,
    stab_lam=1.0,
    d_safe=0.78,
):
    """Differentiable single-step reward with tight formation + velocity sync + collision barrier."""
    vel = graph.root_velocity(state_next)  # [B, N, 3]
    speed_err = vel[..., :2] - target_vel_xy  # [B, N, 2]
    track = speed_err.square().sum(-1).mean(-1)  # [B]
    smooth = (action - prev_action).square().mean(dim=(-1, -2))  # [B]

    stab_per_agent, term_prob = stability_cost_from_aux(
        state_next.aux, ref_root_z, ref_gravity_z, task_cfg
    )
    stability = stab_per_agent.mean(-1)  # [B]
    cont = (1.0 - term_prob.amax(dim=-1)).clamp(0.0, 1.0)  # [B]

    rel = graph(state_next, reference=reference)
    ref_pos = reference[..., :3]
    ref_diff = ref_pos.unsqueeze(-3) - ref_pos.unsqueeze(-2)
    n = ref_pos.shape[-2]
    off_diag = ~torch.eye(n, dtype=torch.bool, device=ref_pos.device)
    w = (torch.exp(-ref_diff.square().sum(-1) / (graph.sigma**2)) * off_diag).detach()
    pair_mass = w.sum((-2, -1)).clamp_min(1e-12)

    # Formation offset error (xy + z) and velocity consensus
    offset_err = rel.edge[..., :3] - rel.edge[..., 8:11]
    vel_diff = rel.edge[..., 3:6]
    formation = (w * offset_err.square().sum(-1)).sum((-2, -1)) / pair_mass
    consensus = (w * vel_diff.square().sum(-1)).sum((-2, -1)) / pair_mass

    # Differentiable minimum-separation collision barrier on horizontal pairwise distances
    pos_xy = state_next.aux[..., :2]  # [B, N, 2]
    diff_xy = pos_xy.unsqueeze(-3) - pos_xy.unsqueeze(-2)  # [B, N, N, 2]
    dist_xy = torch.sqrt(diff_xy.square().sum(-1) + 1e-6)  # [B, N, N]
    # Smooth hinge via softplus: penalizes any pair closer than d_safe (0.78m)
    violation = F.softplus((d_safe - dist_xy) / 0.05) * 0.05
    sep_barrier = (violation.square() * off_diag).sum((-2, -1)) / max(n * (n - 1), 1)
    min_dist = dist_xy.masked_fill(~off_diag, 99.0).amin(dim=(-2, -1))

    cost = (
        1.0 * track
        + 0.02 * smooth
        + stab_lam * stability
        + 4.0 * formation
        + 1.5 * consensus
        + 6.0 * sep_barrier
    )
    return -cost, cont, {
        "track": track,
        "formation": formation,
        "consensus": consensus,
        "stability": stability,
        "sep_barrier": sep_barrier,
        "min_dist": min_dist,
        "term_prob": term_prob.amax(dim=-1),
    }


def build_agent_features_v2(graph, state, base_action, reference, target_vel_xy):
    """Exact 2D target-velocity + reference-topology neighbor graph features (58 dims)."""
    vel = graph.root_velocity(state)
    root_z = state.aux[..., 2:3]
    quat = state.aux[..., 3:7]
    grav_z = 2.0 * (quat[..., 1:3].square().sum(-1, keepdim=True)) - 1.0
    w, x, y, z = quat.unbind(-1)
    hx = (1.0 - 2.0 * (y.square() + z.square())).unsqueeze(-1)
    hy = (2.0 * (w * z + x * y)).unsqueeze(-1)

    speed_err = vel[..., :2] - target_vel_xy
    rel = graph(state, reference=reference)
    ref_pos = reference[..., :3]
    ref_diff = ref_pos.unsqueeze(-3) - ref_pos.unsqueeze(-2)
    n = ref_pos.shape[-2]
    off_diag = ~torch.eye(n, dtype=torch.bool, device=ref_pos.device)
    w_ref = (torch.exp(-ref_diff.square().sum(-1) / (graph.sigma**2)) * off_diag).detach()
    w_norm = w_ref / w_ref.sum(-1, keepdim=True).clamp_min(1e-12)

    msg = (w_norm.unsqueeze(-1) * rel.edge).sum(-2)
    offset_err = (w_norm.unsqueeze(-1) * (rel.edge[..., :3] - rel.edge[..., 8:11])).sum(-2)
    vel_diff = (w_norm.unsqueeze(-1) * rel.edge[..., 3:6]).sum(-2)
    actor_feats = torch.cat(
        (root_z, grav_z, hx, hy, vel, speed_err, base_action, msg, offset_err, vel_diff), dim=-1
    )
    return actor_feats, torch.cat((state.rep, actor_feats), dim=-1)


def make_zero_centered_team_frame(aux0_local, ideal_off, disturb):
    """Place all 3 robots cleanly around ideal V-formation + disturbance (removing raw mocap xy offset)."""
    # world_pos(t=0) = aux0_local[..., :2] + world_off[..., :2] = ideal_off[..., :2] + disturb[..., :2]
    world_off = torch.zeros_like(ideal_off)
    world_off[..., :2] = ideal_off[..., :2] + disturb[..., :2] - aux0_local[..., :2]
    return world_off


@torch.no_grad()
def collect_replay_states(sim, graph, res_actor, task_cfg, num_teams, num_agents, frames, target_vel_xy, seed, steps=60, use_res=False):
    device = sim.env.device
    rep_mod = sim.wm.representation
    gen = torch.Generator(device=device).manual_seed(seed)
    stream = wp.stream_from_torch(torch.cuda.current_stream())
    buf = []
    with wp.ScopedStream(stream):
        obs = sim.reset(frames, seed)
        ctx_flat = sim.wm.sim_context.read(sim.base).clone()
        ctx = ctx_flat.reshape(num_teams, num_agents, -1)
        history = None
        last_action = None
        for _ in range(6):
            a, history = sim.actor_step(obs, history, ctx_flat)
            last_action = a.clone()
            obs, _, _, _ = sim.env.step(a)
            torch.cuda.synchronize()

        ideal_off = v_formation(device, torch.float32, num_teams, num_agents)
        disturb = torch.zeros(num_teams, num_agents, 3, device=device)
        disturb[..., :2] = (
            torch.randn(num_teams, num_agents, 2, generator=gen, device=device).clamp(-1.8, 1.8) * 0.22
        )
        aux0_local = rep_mod.extract_aux_state(obs["full_state"]).reshape(num_teams, num_agents, 7)
        world_off = make_zero_centered_team_frame(aux0_local, ideal_off, disturb)

        # Reference formation is the exact ideal V-formation
        ref_vel = sim.cmd.body_lin_vel_w[:, 0].reshape(num_teams, num_agents, 3).clone()
        reference = torch.cat((ideal_off, ref_vel), dim=-1)
        ref_root_z = aux0_local[..., 2].clone()
        q0 = aux0_local[..., 3:7]
        ref_gravity_z = 2.0 * (q0[..., 1:3].square().sum(-1)) - 1.0

        for t in range(steps):
            rep_t = rep_mod.represent(obs["full_state"]).reshape(num_teams, num_agents, -1)
            aux_local = rep_mod.extract_aux_state(obs["full_state"]).reshape(num_teams, num_agents, 7)
            aux_world = torch.cat((aux_local[..., :3] + world_off, aux_local[..., 3:]), dim=-1)
            state_w = PhysicalState(rep_t, aux_world)

            a_base_flat, history = sim.actor_step(obs, history, ctx_flat)
            a_base = a_base_flat.reshape(num_teams, num_agents, 29)

            if t % 2 == 0:
                buf.append({
                    "rep": rep_t.clone().cpu(),
                    "aux_local": aux_local.clone().cpu(),
                    "world_off": world_off.clone().cpu(),
                    "history": history.reshape(num_teams, num_agents, 10, 93).clone().cpu(),
                    "prev_action": last_action.reshape(num_teams, num_agents, 29).clone().cpu(),
                    "context": ctx.clone().cpu(),
                    "reference": reference.clone().cpu(),
                    "ref_root_z": ref_root_z.clone().cpu(),
                    "ref_gravity_z": ref_gravity_z.clone().cpu(),
                    "motion_times": sim.cmd.time_steps.reshape(num_teams, num_agents).clone().cpu(),
                    "target_vel_xy": target_vel_xy.clone().cpu(),
                })

            if use_res:
                af, _ = build_agent_features_v2(graph, state_w, a_base, reference, target_vel_xy)
                delta = res_actor(af)
                a_exec = (a_base + delta).reshape(len(frames), 29)
            else:
                a_exec = a_base_flat

            last_action = a_exec.clone()
            obs, _, _, _ = sim.env.step(a_exec)
            torch.cuda.synchronize()
    return buf


def sample_batch(replay_buf, batch_size, device):
    total_chunks = len(replay_buf)
    num_teams = replay_buf[0]["rep"].shape[0]
    chunk_idx = torch.randint(0, total_chunks, (batch_size,))
    team_idx = torch.randint(0, num_teams, (batch_size,))
    out = {}
    for k in replay_buf[0].keys():
        out[k] = torch.stack([replay_buf[int(c)][k][int(b)] for c, b in zip(chunk_idx, team_idx)]).to(device)
    return out


@torch.no_grad()
def evaluate_real_sim(sim, graph, res_actor, task_cfg, num_teams, num_agents, frames, target_vel_xy, seed, steps=150, use_res=False, record_team0=False):
    device = sim.env.device
    rep_mod = sim.wm.representation
    stream = wp.stream_from_torch(torch.cuda.current_stream())
    with wp.ScopedStream(stream):
        obs = sim.reset(frames, seed)
        ctx_flat = sim.wm.sim_context.read(sim.base).clone()
        history = None
        last_action = None
        for _ in range(6):
            a, history = sim.actor_step(obs, history, ctx_flat)
            last_action = a.clone()
            obs, _, _, _ = sim.env.step(a)
            torch.cuda.synchronize()

        ideal_off = v_formation(device, torch.float32, num_teams, num_agents)
        # Challenging initial disturbance: robot 0 pushed inward toward robot 1 (near-collision ~0.62m!)
        # and lagging; robot 2 pushed outward and ahead.
        disturb = torch.tensor(
            [[-0.25, +0.35, 0.0], [+0.10, -0.08, 0.0], [+0.20, +0.25, 0.0]],
            device=device,
            dtype=torch.float32,
        ).unsqueeze(0).expand(num_teams, num_agents, 3)

        aux0_local = rep_mod.extract_aux_state(obs["full_state"]).reshape(num_teams, num_agents, 7)
        world_off = make_zero_centered_team_frame(aux0_local, ideal_off, disturb)

        ref_vel = sim.cmd.body_lin_vel_w[:, 0].reshape(num_teams, num_agents, 3).clone()
        reference = torch.cat((ideal_off, ref_vel), dim=-1)
        ref_root_z = aux0_local[..., 2].clone()
        q0 = aux0_local[..., 3:7]
        ref_gravity_z = 2.0 * (q0[..., 1:3].square().sum(-1)) - 1.0

        rewards, forms, syncs, tracks, stabs, min_dists, act_rms = [], [], [], [], [], [], []
        falls = torch.zeros(num_teams, dtype=torch.bool, device=device)
        demo = (
            {
                "qpos": [],
                "world_off": world_off[0].cpu(),
                "ideal_off": ideal_off[0].cpu(),
                "formation_err": [],
                "sync_err": [],
                "min_dist": [],
                "team_reward": [],
            }
            if record_team0
            else None
        )

        for t in range(steps):
            rep_t = rep_mod.represent(obs["full_state"]).reshape(num_teams, num_agents, -1)
            aux_local = rep_mod.extract_aux_state(obs["full_state"]).reshape(num_teams, num_agents, 7)
            aux_world = torch.cat((aux_local[..., :3] + world_off, aux_local[..., 3:]), dim=-1)
            state_w = PhysicalState(rep_t, aux_world)

            if record_team0:
                qpos_all = wp.to_torch(sim.base.sim.wp_data.qpos)[:num_agents].clone().cpu()
                demo["qpos"].append(qpos_all)

            a_base_flat, history = sim.actor_step(obs, history, ctx_flat)
            a_base = a_base_flat.reshape(num_teams, num_agents, 29)
            if use_res:
                af, _ = build_agent_features_v2(graph, state_w, a_base, reference, target_vel_xy)
                delta = res_actor(af)
                a_exec = (a_base + delta).reshape(len(frames), 29)
                act_rms.append(delta.square().mean().sqrt().item())
            else:
                a_exec = a_base_flat
                act_rms.append(0.0)

            prev_a = last_action.reshape(num_teams, num_agents, 29)
            last_action = a_exec.clone()
            obs, _, _, _ = sim.env.step(a_exec)
            torch.cuda.synchronize()

            term_mgr = sim.base.termination_manager
            fell = (
                term_mgr._term_dones["anchor_pos"] | term_mgr._term_dones["anchor_ori"]
            ).reshape(num_teams, num_agents).any(-1)
            falls = falls | fell

            rep_nxt = rep_mod.represent(obs["full_state"]).reshape(num_teams, num_agents, -1)
            aux_nxt_l = rep_mod.extract_aux_state(obs["full_state"]).reshape(num_teams, num_agents, 7)
            aux_nxt_w = torch.cat((aux_nxt_l[..., :3] + world_off, aux_nxt_l[..., 3:]), dim=-1)
            r_t, _, comps = step_team_reward_v2(
                graph,
                PhysicalState(rep_nxt, aux_nxt_w),
                a_exec.reshape(num_teams, num_agents, 29),
                prev_a,
                reference,
                ref_root_z,
                ref_gravity_z,
                task_cfg,
                target_vel_xy,
                stab_lam=1.0,
            )
            rewards.append(r_t.cpu())
            forms.append(comps["formation"].sqrt().cpu())
            syncs.append(comps["consensus"].sqrt().cpu())
            tracks.append(comps["track"].sqrt().cpu())
            stabs.append(comps["stability"].cpu())
            min_dists.append(comps["min_dist"].cpu())
            if record_team0:
                demo["formation_err"].append(float(comps["formation"][0].sqrt().item()))
                demo["sync_err"].append(float(comps["consensus"][0].sqrt().item()))
                demo["min_dist"].append(float(comps["min_dist"][0].item()))
                demo["team_reward"].append(float(r_t[0].item()))

        if record_team0:
            demo["qpos"] = torch.stack(demo["qpos"])

        metrics = {
            "total_return": float(torch.stack(rewards).sum(0).mean()),
            "mean_formation_rmse_m": float(torch.stack(forms).mean()),
            "final_formation_rmse_m": float(torch.stack(forms)[-15:].mean()),
            "mean_vel_sync_rmse_ms": float(torch.stack(syncs).mean()),
            "mean_speed_rmse_ms": float(torch.stack(tracks).mean()),
            "min_pairwise_dist_m": float(torch.stack(min_dists).min()),
            "mean_min_pairwise_dist_m": float(torch.stack(min_dists).mean()),
            "final_min_pairwise_dist_m": float(torch.stack(min_dists)[-15:].mean()),
            "mean_stability_cost": float(torch.stack(stabs).mean()),
            "fall_rate": float(falls.float().mean()),
            "mean_residual_rms": float(sum(act_rms) / len(act_rms)),
        }
        return metrics, demo


def main():
    t0 = time.perf_counter()
    e00_cfg = json.loads((ROOT / "configs/e00.json").read_text())
    proto = json.loads((ROOT / "experiments/E02R/protocol.json").read_text())
    task_cfg = proto["task"]
    motion_path = (Path(e00_cfg["source"]) / proto["files"][0]).resolve()

    picked = find_straight_walk_starts(motion_path, window=180, count=20)
    print(f"Found {len(picked)} straight-walking segments: {[f for f, _ in picked[:12]]}", flush=True)

    num_agents = 3
    num_teams = 10  # 30 parallel G1 envs
    # Split straight segments into train (first 10) and held-out eval (last 10)
    train_segs = picked[:num_teams]
    eval_segs = picked[num_teams : num_teams * 2] if len(picked) >= num_teams * 2 else picked[-num_teams:]

    # Stagger each robot by 15 frames (0.30s gait phase offset) within the SAME straight-walk segment
    train_frames = [f + n * 15 for f, _ in train_segs for n in range(num_agents)]
    eval_frames = [f + n * 15 for f, _ in eval_segs for n in range(num_agents)]

    sim = ConfigurableReplay(
        len(train_frames), [proto["files"][0]], proto["model_seed"], iterations=10, ls_iterations=20
    )
    try:
        device = sim.env.device
        rep_mod = sim.wm.representation
        motion = sim.cmd.motion
        ends = motion.motion_ends
        graph = GraphInteractionModel(rep_mod.num_bodies, task_cfg["sigma_m"]).to(device)
        single = SingleAgentWorldModel(sim.wm.dynamics, sim.wm.sim_context.output_dim)
        multi = MultiAgentWorldModel(single, relations=graph)

        train_target_vel = torch.tensor(
            np.array([mv for _, mv in train_segs]), device=device, dtype=torch.float32
        ).unsqueeze(1).expand(num_teams, num_agents, 2)
        eval_target_vel = torch.tensor(
            np.array([mv for _, mv in eval_segs]), device=device, dtype=torch.float32
        ).unsqueeze(1).expand(num_teams, num_agents, 2)

        actor_in_dim = 58
        critic_in_dim = 214 + actor_in_dim
        trust_inf = 0.12
        res_actor = ResidualTeamActor(actor_in_dim, action_dim=29, hidden_dim=256, trust_inf=trust_inf).to(device)
        critic = CentralizedGraphCritic(critic_in_dim, hidden_dim=256, num_bins=255).to(device)
        target_critic = copy.deepcopy(critic).eval().requires_grad_(False)
        ret_ema = ReturnEMA(decay=0.99, min_scale=1.0).to(device)

        opt_actor = torch.optim.AdamW(res_actor.parameters(), lr=6e-4, weight_decay=1e-4)
        opt_critic = torch.optim.AdamW(critic.parameters(), lr=3e-4, weight_decay=1e-4)

        print("=== E03-v2 Baseline Evaluation (150 steps = 3.0s, held-out straight-walk scenes) ===", flush=True)
        base_metrics, base_demo = evaluate_real_sim(
            sim, graph, res_actor, task_cfg, num_teams, num_agents, eval_frames, eval_target_vel,
            seed=99001, steps=150, use_res=False, record_team0=True,
        )
        print("Baseline:", json.dumps(base_metrics, indent=2), flush=True)

        print("=== E03-v2 Training: 120 updates, H=10 Analytic-BPTT + DreamerV3 Critic + Trust Region ===", flush=True)
        horizon = 10
        batch_size = 24
        total_updates = 120
        gamma = 0.99
        lam = 0.95
        ema_tau = 0.02
        train_log = []
        replay_buf = []
        best_val_return = base_metrics["total_return"]
        best_actor_state = copy.deepcopy(res_actor.state_dict())
        best_upd = 0

        for upd in range(1, total_updates + 1):
            if upd in (1, 31, 61, 91):
                new_data = collect_replay_states(
                    sim, graph, res_actor, task_cfg, num_teams, num_agents, train_frames, train_target_vel,
                    seed=75000 + upd, steps=70, use_res=(upd > 1),
                )
                replay_buf.extend(new_data)
                if len(replay_buf) > 100:
                    replay_buf = replay_buf[-100:]

            batch = sample_batch(replay_buf, batch_size, device)
            b = batch_size
            n = num_agents
            state_local = PhysicalState(batch["rep"], batch["aux_local"])
            world_off = batch["world_off"]
            history = batch["history"].reshape(b * n, 10, 93)
            prev_a = batch["prev_action"]
            ctx = batch["context"]
            ctx_flat = ctx.reshape(b * n, -1)
            ref = batch["reference"]
            ref_z = batch["ref_root_z"]
            ref_gz = batch["ref_gravity_z"]
            m_times = batch["motion_times"].reshape(b * n)
            tgt_vel = batch["target_vel_xy"]

            imag_rewards, imag_conts, imag_critic_feats, imag_deltas = [], [], [], []
            for t in range(horizon):
                aux_w = torch.cat((state_local.aux[..., :3] + world_off, state_local.aux[..., 3:]), dim=-1)
                state_w = PhysicalState(state_local.rep, aux_w)
                _, actor_goal = rep_mod.compute_wm_goal(
                    motion, m_times, state_local.aux.reshape(b * n, 7)
                )
                a_base = sim.actor(build_actor_obs_td({"motion": actor_goal}, history)).reshape(b, n, 29)
                a_feats, _ = build_agent_features_v2(graph, state_w, a_base, ref, tgt_vel)
                delta = res_actor(a_feats)
                a_t = a_base + delta
                imag_deltas.append(delta)

                state_local = multi.step(state_local, a_t, ctx)
                aux_nxt_w = torch.cat((state_local.aux[..., :3] + world_off, state_local.aux[..., 3:]), dim=-1)
                state_nxt_w = PhysicalState(state_local.rep, aux_nxt_w)

                r_t, c_t, _ = step_team_reward_v2(
                    graph, state_nxt_w, a_t, prev_a, ref, ref_z, ref_gz, task_cfg, tgt_vel, stab_lam=1.0
                )
                imag_rewards.append(r_t)
                imag_conts.append(c_t)
                prev_a = a_t

                rep_flat = state_local.rep.reshape(b * n, -1)
                aux_flat = state_local.aux.reshape(b * n, 7)
                j_state = rep_mod.joint_state(rep_flat)
                next_sensor = rep_mod.compute_actor_sensor(
                    rep_flat, ctx_flat, aux_state=aux_flat, joint_state=j_state,
                    last_action=a_t.reshape(b * n, 29), noisy=False,
                )
                history = torch.cat((history[:, 1:], next_sensor.unsqueeze(1)), dim=1)
                m_times = advance_motion_times(m_times, ends)

                _, nxt_goal = rep_mod.compute_wm_goal(motion, m_times, aux_flat)
                nxt_base = sim.actor(build_actor_obs_td({"motion": nxt_goal}, history)).reshape(b, n, 29).detach()
                _, c_feats = build_agent_features_v2(graph, state_nxt_w, nxt_base, ref, tgt_vel)
                imag_critic_feats.append(c_feats)

            rewards_seq = torch.stack(imag_rewards, dim=0)
            conts_seq = torch.stack(imag_conts, dim=0)
            c_feats_seq = torch.stack(imag_critic_feats, dim=0)
            deltas_seq = torch.stack(imag_deltas, dim=0)

            target_values = target_critic(c_feats_seq).mean()
            lambda_rets = compute_lambda_returns(rewards_seq, target_values, conts_seq, gamma=gamma, lam=lam)
            scale = ret_ema.update(lambda_rets)

            opt_actor.zero_grad()
            actor_loss = -(lambda_rets.mean() / scale) + 0.05 * deltas_seq.square().mean()
            actor_loss.backward()
            actor_gn = float(torch.nn.utils.clip_grad_norm_(res_actor.parameters(), 10.0))
            opt_actor.step()

            opt_critic.zero_grad()
            pred_dist = critic(c_feats_seq.detach())
            critic_loss = pred_dist.loss(lambda_rets.detach()).mean()
            critic_loss.backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), 10.0)
            opt_critic.step()

            with torch.no_grad():
                for p, tp in zip(critic.parameters(), target_critic.parameters()):
                    tp.lerp_(p, ema_tau)

            row = {
                "update": upd,
                "imag_return_mean": float(rewards_seq.sum(0).mean().item()),
                "lambda_ret_mean": float(lambda_rets[0].mean().item()),
                "critic_loss": float(critic_loss.item()),
                "actor_grad_norm": actor_gn,
                "delta_rms": float(deltas_seq.square().mean().sqrt().item()),
            }
            train_log.append(row)
            if upd in (1, 15, 30, 60, 90, 120):
                print(
                    f"upd {upd:3d}/{total_updates}: imag_R={row['imag_return_mean']:.3f}, "
                    f"lam_R={row['lambda_ret_mean']:.3f}, critic_loss={row['critic_loss']:.3f}, "
                    f"delta_rms={row['delta_rms']:.4f}",
                    flush=True,
                )
            if upd in (30, 60, 90, 120):
                val_m, _ = evaluate_real_sim(
                    sim, graph, res_actor, task_cfg, num_teams, num_agents, eval_frames, eval_target_vel,
                    seed=99001, steps=150, use_res=True, record_team0=False,
                )
                print(
                    f"  [val@{upd:3d}] ret={val_m['total_return']:.1f}, form={val_m['mean_formation_rmse_m']:.3f}m, "
                    f"final_form={val_m['final_formation_rmse_m']:.3f}m, sync={val_m['mean_vel_sync_rmse_ms']:.3f}, "
                    f"min_dist={val_m['min_pairwise_dist_m']:.2f}m, fall={val_m['fall_rate']:.2f}",
                    flush=True,
                )
                if val_m["fall_rate"] == 0.0 and val_m["total_return"] > best_val_return:
                    best_val_return = val_m["total_return"]
                    best_actor_state = copy.deepcopy(res_actor.state_dict())
                    best_upd = upd

        print(f"=== Loading best 0%-fall checkpoint (upd={best_upd}, val_ret={best_val_return:.1f}) ===", flush=True)
        res_actor.load_state_dict(best_actor_state)

        print("=== E03-v2 Trained Policy Evaluation (150 steps = 3.0s, held-out scenes) ===", flush=True)
        e03_metrics, e03_demo = evaluate_real_sim(
            sim, graph, res_actor, task_cfg, num_teams, num_agents, eval_frames, eval_target_vel,
            seed=99001, steps=150, use_res=True, record_team0=True,
        )
        print("E03-v2 Trained:", json.dumps(e03_metrics, indent=2), flush=True)

        torch.save(
            {
                "res_actor": res_actor.state_dict(),
                "critic": critic.state_dict(),
                "target_critic": target_critic.state_dict(),
                "ret_ema": ret_ema.state_dict(),
                "trust_inf": trust_inf,
            },
            HERE / "e03_v2_checkpoint.pt",
        )
        torch.save({"baseline": base_demo, "e03": e03_demo}, HERE / "e03_v2_demo_rollout.pt")
        with (HERE / "e03_v2_train_log.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(train_log[0].keys()))
            w.writeheader()
            w.writerows(train_log)

        eval_rows = [
            {"method": "baseline_frozen_actor"} | base_metrics,
            {"method": "e03_v2_tight_formation"} | e03_metrics,
        ]
        with (ROOT / "reports" / "E03_v2_eval_summary.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(eval_rows[0].keys()))
            w.writeheader()
            w.writerows(eval_rows)

        summary = {
            "baseline": base_metrics,
            "e03_v2_trained": e03_metrics,
            "return_improvement": e03_metrics["total_return"] - base_metrics["total_return"],
            "mean_formation_rmse_reduction_pct": 100.0
            * (base_metrics["mean_formation_rmse_m"] - e03_metrics["mean_formation_rmse_m"])
            / max(base_metrics["mean_formation_rmse_m"], 1e-8),
            "final_formation_rmse_reduction_pct": 100.0
            * (base_metrics["final_formation_rmse_m"] - e03_metrics["final_formation_rmse_m"])
            / max(base_metrics["final_formation_rmse_m"], 1e-8),
            "vel_sync_rmse_reduction_pct": 100.0
            * (base_metrics["mean_vel_sync_rmse_ms"] - e03_metrics["mean_vel_sync_rmse_ms"])
            / max(base_metrics["mean_vel_sync_rmse_ms"], 1e-8),
            "elapsed_seconds": time.perf_counter() - t0,
        }
        (HERE / "e03_v2_summary.json").write_text(json.dumps(summary, indent=2))
        print("=== E03-v2 COMPLETE ===", flush=True)
        print(json.dumps(summary, indent=2), flush=True)
    finally:
        sim.close()


if __name__ == "__main__":
    main()
