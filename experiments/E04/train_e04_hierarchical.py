"""E04: Hierarchical Velocity-Command Multi-Agent Control (SuperMimic x DreamerV3).

Architecture:
- Low-Level Locomotion Primitive (Frozen): SuperMimic omnidirectional velocity policy
  (joint_motion_vel_g1/actor_rl_vel.pt) taking 3D heading-frame [vx, vy, wz] -> 29D joints.
- Dynamics (Frozen): SuperMimic MaxCoord Dynamics (joint_motion_vel_g1/world_model.pt).
- High-Level Multi-Agent Actor (CTDE, Decentralized Execution): SE(2)-invariant local
  heading-frame graph policy pi_hi(o_i, m_i) -> 3D velocity command [vx, vy, wz].
- Critic (CTDE, Centralized Training): DreamerV3 255-bin two-hot symlog CentralizedGraphCritic
  + EMA target + ReturnEMA percentile normalization + differentiable lambda-return bootstrap.
- Full end-to-end Analytic BPTT gradient flows:
  pi_hi -> 3D cmd -> Frozen Velocity Actor -> 29D joints -> Frozen Dynamics -> Team Reward + V_bar!
"""

import copy
import csv
import json
import sys
import time
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F
import warp as wp

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "E02R"))
sys.path.insert(0, str(ROOT / "experiments" / "E03"))
sys.path.insert(0, "/mnt/d/supermimic")

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg
from mjlab.utils.lab_api.math import quat_apply_inverse, yaw_quat
from mjlab.utils.torch import configure_torch_backends
import mujoco_warp as mjw
import supermimic.tasks  # noqa: F401
from supermimic.runners.supermimic_runner import SuperMimicRunnerCfg, build_world_model
from supermimic.tasks.task_spec import build_actor_obs_td
from rl_velocity import RLVelocityMultiEncoderAE, fall_termination, make_rl_velocity_task_specs

from dreamerv3_core import CentralizedGraphCritic, ReturnEMA, compute_lambda_returns
from models.graph_interaction import GraphInteractionModel
from models.multi_agent_world_model import MultiAgentWorldModel
from models.single_agent_world_model import PhysicalState, SingleAgentWorldModel


def v_formation(device, dtype, b, n=3):
    """Tight 3-G1 V-formation: left wing, center leader (+0.45m ahead), right wing."""
    pts = torch.tensor(
        [[0.0, -0.95, 0.0], [0.45, 0.0, 0.0], [0.0, 0.95, 0.0]],
        device=device,
        dtype=dtype,
    )
    return pts.unsqueeze(0).expand(b, n, 3)


def build_hi_features(graph, state_w, reference, cruise_vel_w, d_safe=0.80):
    """SE(2) heading-frame per-agent features for high-level velocity policy & centralized critic.

    All relative vectors are rotated into each robot's own yaw frame so the policy directly
    sees 'formation target is +dx ahead, +dy to my left' and 'neighbor is too close on my right'.
    """
    b, n = state_w.aux.shape[:2]
    pos_w = state_w.aux[..., :3]
    quat = state_w.aux[..., 3:7]
    q_yaw = yaw_quat(quat.reshape(b * n, 4))

    vel_w = graph.root_velocity(state_w)  # [B, N, 3]
    vel_h = quat_apply_inverse(q_yaw, vel_w.reshape(b * n, 3)).reshape(b, n, 3)
    cruise_h = quat_apply_inverse(q_yaw, cruise_vel_w.reshape(b * n, 3)).reshape(b, n, 3)

    # Current heading cos/sin vs world +x (so policy can align yaw smoothly to +x)
    w, x, y, z = quat.unbind(-1)
    hx = (1.0 - 2.0 * (y.square() + z.square())).unsqueeze(-1)
    hy = (2.0 * (w * z + x * y)).unsqueeze(-1)
    grav_z = (2.0 * (quat[..., 1:3].square().sum(-1, keepdim=True)) - 1.0)
    root_z = pos_w[..., 2:3]

    # Pairwise relative positions & velocities in world frame
    # rel_pos[b, i, j] = pos_j - pos_i
    rel_pos_w = pos_w.unsqueeze(-3) - pos_w.unsqueeze(-2)  # [B, N, N, 3]
    ref_pos_w = reference[..., :3]
    ref_rel_w = ref_pos_w.unsqueeze(-3) - ref_pos_w.unsqueeze(-2)
    rel_vel_w = vel_w.unsqueeze(-3) - vel_w.unsqueeze(-2)

    off_diag = ~torch.eye(n, dtype=torch.bool, device=pos_w.device)
    w_ref = (torch.exp(-ref_rel_w.square().sum(-1) / (graph.sigma**2)) * off_diag).detach()
    w_norm = w_ref / w_ref.sum(-1, keepdim=True).clamp_min(1e-12)

    # Formation error for agent i: desired displacement to move toward ideal relative formation
    # If (pos_j - pos_i) > (ref_j - ref_i), agent i should move in +(pos_j - pos_i - (ref_j - ref_i))
    form_err_w = (w_norm.unsqueeze(-1) * (rel_pos_w - ref_rel_w)).sum(-2)  # [B, N, 3]
    vel_diff_w = (w_norm.unsqueeze(-1) * rel_vel_w).sum(-2)  # [B, N, 3]

    # Repulsive vector away from any neighbor closer than d_safe + 0.25m
    dist_xy = torch.sqrt(rel_pos_w[..., :2].square().sum(-1) + 1e-6)  # [B, N, N]
    prox = F.relu(d_safe + 0.25 - dist_xy) * off_diag
    dir_away_xy = -rel_pos_w[..., :2] / dist_xy.unsqueeze(-1)
    repulse_xy_w = (prox.unsqueeze(-1) * dir_away_xy).sum(-2)  # [B, N, 2]
    repulse_w = torch.cat((repulse_xy_w, torch.zeros_like(repulse_xy_w[..., :1])), dim=-1)

    # Rotate team guidance vectors into each robot's local heading frame
    form_err_h = quat_apply_inverse(q_yaw, form_err_w.reshape(b * n, 3)).reshape(b, n, 3)
    vel_diff_h = quat_apply_inverse(q_yaw, vel_diff_w.reshape(b * n, 3)).reshape(b, n, 3)
    repulse_h = quat_apply_inverse(q_yaw, repulse_w.reshape(b * n, 3)).reshape(b, n, 3)

    # Min neighbor distance scalar
    min_d = dist_xy.masked_fill(~off_diag, 9.0).amin(dim=-1, keepdim=True)  # [B, N, 1]

    # Actor features: 1+1+2+3+3+3+3+2+1 = 19 dims (clean, low-dim, SE(2)-equivariant!)
    actor_feats = torch.cat(
        (root_z, grav_z, hx, hy, vel_h, cruise_h, form_err_h, vel_diff_h, repulse_h[..., :2], min_d),
        dim=-1,
    )
    critic_feats = torch.cat((state_w.rep, actor_feats), dim=-1)
    return actor_feats, critic_feats


class HighLevelVelocityActor(nn.Module):
    """Decentralized high-level policy outputting 3D heading-frame velocity commands [vx, vy, wz]."""

    def __init__(self, in_dim: int = 19, hidden_dim: int = 128, cruise_vx: float = 0.70):
        super().__init__()
        self.cruise_vx = cruise_vx
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 3),
        )
        nn.init.uniform_(self.net[-1].weight, -1e-3, 1e-3)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        raw = torch.tanh(self.net(feats))
        # Safe omnidirectional command bounds around nominal forward cruise speed:
        # vx in [0.15, 1.25] m/s, vy in [-0.40, +0.40] m/s, wz in [-0.60, +0.60] rad/s
        vx = self.cruise_vx + 0.55 * raw[..., 0]
        vy = 0.40 * raw[..., 1]
        wz = 0.60 * raw[..., 2]
        return torch.stack((vx, vy, wz), dim=-1)


def step_hierarchical_reward(graph, state_next, cmd, prev_cmd, reference, cruise_vel_w, d_safe=0.80):
    """Differentiable team reward for hierarchical velocity-command formation control."""
    vel_w = graph.root_velocity(state_next)  # [B, N, 3]
    # Forward cruise velocity tracking (team mean velocity tracks cruise_vel_w, plus individual)
    team_vel_xy = vel_w[..., :2].mean(dim=1)  # [B, 2]
    target_xy = cruise_vel_w[:, 0, :2]  # [B, 2]
    cruise_err = (team_vel_xy - target_xy).square().sum(-1)  # [B]
    indiv_spd_err = (vel_w[..., :2] - cruise_vel_w[..., :2]).square().sum(-1).mean(-1)

    # Yaw alignment to +x heading so all robots face forward cleanly
    quat = state_next.aux[..., 3:7]
    w, x, y, z = quat.unbind(-1)
    hx = 1.0 - 2.0 * (y.square() + z.square())
    yaw_err = (1.0 - hx).clamp_min(0.0).mean(-1)  # [B]

    # Physical stability (SuperMimic Table A.6: h_root < 0.35m or 1 + u_z > 0.7)
    root_z = state_next.aux[..., 2]
    grav_z = 2.0 * (quat[..., 1:3].square().sum(-1)) - 1.0
    h_pen = F.relu(0.62 - root_z).square().mean(-1)
    tilt_pen = (1.0 + grav_z).clamp_min(0.0).square().mean(-1)
    norm_fall = torch.maximum((0.55 - root_z) / 0.20, (1.0 + grav_z) / 0.70)
    term_prob = torch.sigmoid((norm_fall - 1.0) / 0.10)
    cont = (1.0 - term_prob.amax(dim=-1)).clamp(0.0, 1.0)

    # Reference-topology formation error & velocity consensus
    rel = graph(state_next, reference=reference)
    ref_pos = reference[..., :3]
    ref_diff = ref_pos.unsqueeze(-3) - ref_pos.unsqueeze(-2)
    n = ref_pos.shape[-2]
    off_diag = ~torch.eye(n, dtype=torch.bool, device=ref_pos.device)
    w_ref = (torch.exp(-ref_diff.square().sum(-1) / (graph.sigma**2)) * off_diag).detach()
    pair_mass = w_ref.sum((-2, -1)).clamp_min(1e-12)

    offset_err = rel.edge[..., :2] - rel.edge[..., 8:10]  # horizontal xy formation error
    vel_diff = rel.edge[..., 3:5]
    formation = (w_ref * offset_err.square().sum(-1)).sum((-2, -1)) / pair_mass
    consensus = (w_ref * vel_diff.square().sum(-1)).sum((-2, -1)) / pair_mass

    # Differentiable collision-avoidance barrier (d_safe = 0.80m)
    pos_xy = state_next.aux[..., :2]
    diff_xy = pos_xy.unsqueeze(-3) - pos_xy.unsqueeze(-2)
    dist_xy = torch.sqrt(diff_xy.square().sum(-1) + 1e-6)
    violation = F.softplus((d_safe - dist_xy) / 0.04) * 0.04
    sep_barrier = (violation.square() * off_diag).sum((-2, -1)) / max(n * (n - 1), 1)
    min_dist = dist_xy.masked_fill(~off_diag, 99.0).amin(dim=(-2, -1))

    cmd_smooth = (cmd - prev_cmd).square().mean(dim=(-1, -2))

    cost = (
        6.0 * formation
        + 1.5 * consensus
        + 1.5 * cruise_err
        + 0.4 * indiv_spd_err
        + 0.8 * yaw_err
        + 15.0 * sep_barrier
        + 0.08 * cmd_smooth
        + 2.0 * (h_pen + tilt_pen)
    )
    return -cost, cont, {
        "formation": formation,
        "consensus": consensus,
        "cruise_err": cruise_err,
        "min_dist": min_dist,
        "sep_barrier": sep_barrier,
    }


def load_velocity_sim_and_models(num_envs: int, device: str, seed: int = 53021):
    """Build real MuJoCo Warp env + frozen joint_motion_vel_g1 WorldModel & Velocity Actor."""
    configure_torch_backends()
    torch.manual_seed(seed)
    e00_cfg = json.loads((ROOT / "configs/e00.json").read_text())
    source = Path(e00_cfg["source"])
    ckpt_dir = source / "logs/SuperMimic-MaxCoord-G1/joint_motion_vel_g1"

    cfg = load_env_cfg(e00_cfg["task"], play=True)
    cfg.scene.num_envs = num_envs
    cfg.seed = seed
    cfg.observations["actor"].enable_corruption = False
    cfg.commands["motion"].motion_file = [str((source / "../motions/walk1_subject1.npz").resolve())]
    # Drop mocap-clip anchor terminations so velocity-controlled robots can freely steer meters!
    cfg.terminations.pop("anchor_pos", None)
    cfg.terminations.pop("anchor_ori", None)

    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=device))
    base = env.unwrapped
    base.sim.wp_model.opt.deterministic = int(mjw.DeterminismType.ALL)
    base.sim.create_graph()

    runner = SuperMimicRunnerCfg(representation="maxcoord", actor_obs="proprio", history_length=10)
    wm = build_world_model(runner, env, device)
    wm.load_bundle(torch.load(ckpt_dir / "world_model.pt", map_location=device, weights_only=True))
    wm.dynamics.eval().requires_grad_(False)

    obs_dim = wm.representation.proprio_obs_dim(wm.num_actions)
    specs = make_rl_velocity_task_specs(wm.representation, wm.num_goals)
    vel_actor = RLVelocityMultiEncoderAE(
        obs_dim=obs_dim,
        action_dim=wm.num_actions,
        task_specs=specs,
        slot_mix={"motion": 0.0, "velocity": 1.0},
        history_length=10,
    ).to(device)
    vel_actor.load_state_dict(
        torch.load(ckpt_dir / "actor_rl_vel.pt", map_location=device, weights_only=True)
    )
    vel_actor.eval().requires_grad_(False)
    return env, wm, vel_actor


def reset_upright_walking(env, wm, vel_actor, num_teams, num_agents, seed, cruise_vx=0.70):
    """Reset all robots cleanly to upright walking pose facing +x and warm up 15 steps."""
    base = env.unwrapped
    cmd_term = base.command_manager.get_term("motion")
    device = env.device
    total = num_teams * num_agents
    ids = torch.arange(total, device=device)

    base.common_step_counter = 0
    base._sim_step_counter = 0
    base.reset(seed=seed)
    # Start near a clean upright standing/walking frame in walk1 (frame 400 + small phase jitter)
    frames = torch.tensor([400 + (i % 3) * 12 for i in range(total)], device=device, dtype=torch.long)
    cmd_term.set_time_steps(ids, frames)
    cmd_term._write_reference_state_to_sim(
        ids,
        cmd_term.body_pos_w[:, 0],
        cmd_term.body_quat_w[:, 0],
        cmd_term.body_lin_vel_w[:, 0],
        cmd_term.body_ang_vel_w[:, 0],
        cmd_term.joint_pos,
        cmd_term.joint_vel,
    )
    base.scene.write_data_to_sim()
    base.sim.forward()
    cmd_term.update_relative_body_poses()
    base.sim.sense()
    base.observation_manager.compute(update_history=True)
    obs = env.get_observations()

    ctx_flat = wm.sim_context.read(base).clone()
    rep_mod = wm.representation
    history = None
    cruise_cmd = torch.tensor([[cruise_vx, 0.0, 0.0]], device=device).expand(total, 3)
    last_action = None
    # 15-step smooth velocity warmup so all robots settle into steady +x walking
    for _ in range(15):
        gt_rep = rep_mod.represent(obs["full_state"])
        sensor = rep_mod.compute_actor_sensor(gt_rep, ctx_flat, sim_actor_obs=obs["actor"])
        history = (
            sensor.unsqueeze(1).repeat(1, 10, 1)
            if history is None
            else torch.cat((history[:, 1:], sensor.unsqueeze(1)), dim=1)
        )
        act = vel_actor(build_actor_obs_td({"velocity": cruise_cmd}, history))
        last_action = act.clone()
        obs, _, _, _ = env.step(act)
        torch.cuda.synchronize()
    return obs, history, last_action, ctx_flat


@torch.no_grad()
def collect_replay(env, wm, vel_actor, graph, hi_actor, num_teams, num_agents, seed, steps=80, use_hi=False, cruise_vx=0.70):
    device = env.device
    rep_mod = wm.representation
    gen = torch.Generator(device=device).manual_seed(seed)
    stream = wp.stream_from_torch(torch.cuda.current_stream())
    buf = []
    with wp.ScopedStream(stream):
        obs, history, last_action, ctx_flat = reset_upright_walking(
            env, wm, vel_actor, num_teams, num_agents, seed, cruise_vx=cruise_vx
        )
        ctx = ctx_flat.reshape(num_teams, num_agents, -1)
        ideal_off = v_formation(device, torch.float32, num_teams, num_agents)
        # Large, diverse initial scatter (+/- 0.55m) including close-proximity pairs!
        disturb = torch.zeros(num_teams, num_agents, 3, device=device)
        disturb[..., :2] = (
            torch.randn(num_teams, num_agents, 2, generator=gen, device=device).clamp(-1.8, 1.8) * 0.35
        )
        aux0_local = rep_mod.extract_aux_state(obs["full_state"]).reshape(num_teams, num_agents, 7)
        world_off = torch.zeros_like(ideal_off)
        world_off[..., :2] = ideal_off[..., :2] + disturb[..., :2] - aux0_local[..., :2]

        cruise_vel_w = torch.tensor([cruise_vx, 0.0, 0.0], device=device).view(1, 1, 3).expand(num_teams, num_agents, 3)
        reference = torch.cat((ideal_off, cruise_vel_w), dim=-1)
        prev_cmd = torch.tensor([cruise_vx, 0.0, 0.0], device=device).view(1, 1, 3).expand(num_teams, num_agents, 3).clone()

        for t in range(steps):
            rep_t = rep_mod.represent(obs["full_state"]).reshape(num_teams, num_agents, -1)
            aux_local = rep_mod.extract_aux_state(obs["full_state"]).reshape(num_teams, num_agents, 7)
            aux_world = torch.cat((aux_local[..., :3] + world_off, aux_local[..., 3:]), dim=-1)
            state_w = PhysicalState(rep_t, aux_world)

            if t % 2 == 0:
                buf.append({
                    "rep": rep_t.clone().cpu(),
                    "aux_local": aux_local.clone().cpu(),
                    "world_off": world_off.clone().cpu(),
                    "history": history.reshape(num_teams, num_agents, 10, 93).clone().cpu(),
                    "prev_cmd": prev_cmd.clone().cpu(),
                    "context": ctx.clone().cpu(),
                    "reference": reference.clone().cpu(),
                    "cruise_vel_w": cruise_vel_w.clone().cpu(),
                })

            if use_hi:
                af, _ = build_hi_features(graph, state_w, reference, cruise_vel_w)
                cmd = hi_actor(af)
            else:
                # Exploration around cruise velocity for initial replay diversity
                noise = torch.randn(num_teams, num_agents, 3, generator=gen, device=device) * torch.tensor([0.20, 0.15, 0.15], device=device)
                cmd = (prev_cmd * 0.8 + (cruise_vel_w + noise) * 0.2).clamp(
                    min=torch.tensor([0.15, -0.35, -0.5], device=device),
                    max=torch.tensor([1.20, 0.35, 0.5], device=device),
                )
            prev_cmd = cmd.clone()

            gt_rep = rep_mod.represent(obs["full_state"])
            sensor = rep_mod.compute_actor_sensor(gt_rep, ctx_flat, sim_actor_obs=obs["actor"])
            history = torch.cat((history[:, 1:], sensor.unsqueeze(1)), dim=1)
            act = vel_actor(build_actor_obs_td({"velocity": cmd.reshape(-1, 3)}, history))
            obs, _, _, _ = env.step(act)
            torch.cuda.synchronize()
    return buf


def sample_batch(replay_buf, batch_size, device):
    total_chunks = len(replay_buf)
    num_teams = replay_buf[0]["rep"].shape[0]
    c_idx = torch.randint(0, total_chunks, (batch_size,))
    t_idx = torch.randint(0, num_teams, (batch_size,))
    return {
        k: torch.stack([replay_buf[int(c)][k][int(b)] for c, b in zip(c_idx, t_idx)]).to(device)
        for k in replay_buf[0].keys()
    }


@torch.no_grad()
def evaluate_real_sim(env, wm, vel_actor, graph, hi_actor, num_teams, num_agents, seed, steps=200, use_hi=False, cruise_vx=0.70, record_team0=False):
    device = env.device
    rep_mod = wm.representation
    stream = wp.stream_from_torch(torch.cuda.current_stream())
    with wp.ScopedStream(stream):
        obs, history, _, ctx_flat = reset_upright_walking(
            env, wm, vel_actor, num_teams, num_agents, seed, cruise_vx=cruise_vx
        )
        ideal_off = v_formation(device, torch.float32, num_teams, num_agents)
        # Dramatic test disturbance:
        # Robot 0 (left wing) pushed inward (+0.45m in y) & lagging (-0.45m in x) -> dangerously close to Robot 1 (~0.56m!)
        # Robot 1 (center leader) pushed slightly back (-0.15m)
        # Robot 2 (right wing) pushed far outward (+0.45m in y) & ahead (+0.40m in x)
        disturb = torch.tensor(
            [[-0.45, +0.48, 0.0], [-0.10, -0.05, 0.0], [+0.45, +0.40, 0.0]],
            device=device,
            dtype=torch.float32,
        ).unsqueeze(0).expand(num_teams, num_agents, 3)

        aux0_local = rep_mod.extract_aux_state(obs["full_state"]).reshape(num_teams, num_agents, 7)
        world_off = torch.zeros_like(ideal_off)
        world_off[..., :2] = ideal_off[..., :2] + disturb[..., :2] - aux0_local[..., :2]

        cruise_vel_w = torch.tensor([cruise_vx, 0.0, 0.0], device=device).view(1, 1, 3).expand(num_teams, num_agents, 3)
        reference = torch.cat((ideal_off, cruise_vel_w), dim=-1)
        prev_cmd = torch.tensor([cruise_vx, 0.0, 0.0], device=device).view(1, 1, 3).expand(num_teams, num_agents, 3).clone()

        rewards, forms, syncs, min_dists = [], [], [], []
        falls = torch.zeros(num_teams, dtype=torch.bool, device=device)
        demo = (
            {
                "qpos": [],
                "world_off": world_off[0].cpu(),
                "ideal_off": ideal_off[0].cpu(),
                "formation_err": [],
                "sync_err": [],
                "min_dist": [],
                "cmds": [],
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
                qpos_3 = wp.to_torch(env.unwrapped.sim.wp_data.qpos)[:num_agents].clone().cpu()
                demo["qpos"].append(qpos_3)

            if use_hi:
                af, _ = build_hi_features(graph, state_w, reference, cruise_vel_w)
                cmd = hi_actor(af)
            else:
                cmd = cruise_vel_w.clone()

            gt_rep = rep_mod.represent(obs["full_state"])
            sensor = rep_mod.compute_actor_sensor(gt_rep, ctx_flat, sim_actor_obs=obs["actor"])
            history = torch.cat((history[:, 1:], sensor.unsqueeze(1)), dim=1)
            act = vel_actor(build_actor_obs_td({"velocity": cmd.reshape(-1, 3)}, history))
            obs, _, _, _ = env.step(act)
            torch.cuda.synchronize()

            fell = fall_termination(env.unwrapped).reshape(num_teams, num_agents).any(-1)
            falls = falls | fell

            rep_nxt = rep_mod.represent(obs["full_state"]).reshape(num_teams, num_agents, -1)
            aux_nxt_l = rep_mod.extract_aux_state(obs["full_state"]).reshape(num_teams, num_agents, 7)
            aux_nxt_w = torch.cat((aux_nxt_l[..., :3] + world_off, aux_nxt_l[..., 3:]), dim=-1)
            r_t, _, comps = step_hierarchical_reward(
                graph, PhysicalState(rep_nxt, aux_nxt_w), cmd, prev_cmd, reference, cruise_vel_w
            )
            prev_cmd = cmd.clone()

            rewards.append(r_t.cpu())
            forms.append(comps["formation"].sqrt().cpu())
            syncs.append(comps["consensus"].sqrt().cpu())
            min_dists.append(comps["min_dist"].cpu())
            if record_team0:
                demo["formation_err"].append(float(comps["formation"][0].sqrt().item()))
                demo["sync_err"].append(float(comps["consensus"][0].sqrt().item()))
                demo["min_dist"].append(float(comps["min_dist"][0].item()))
                demo["cmds"].append(cmd[0].clone().cpu())

        if record_team0:
            demo["qpos"] = torch.stack(demo["qpos"])
            demo["cmds"] = torch.stack(demo["cmds"])

        metrics = {
            "total_return": float(torch.stack(rewards).sum(0).mean()),
            "init_formation_rmse_m": float(torch.stack(forms)[0].mean()),
            "mean_formation_rmse_m": float(torch.stack(forms).mean()),
            "final_formation_rmse_m": float(torch.stack(forms)[-20:].mean()),
            "mean_vel_sync_rmse_ms": float(torch.stack(syncs).mean()),
            "final_vel_sync_rmse_ms": float(torch.stack(syncs)[-20:].mean()),
            "init_min_dist_m": float(torch.stack(min_dists)[0].mean()),
            "final_min_dist_m": float(torch.stack(min_dists)[-20:].mean()),
            "fall_rate": float(falls.float().mean()),
        }
        return metrics, demo


def main():
    t0 = time.perf_counter()
    num_teams = 8
    num_agents = 3
    device = "cuda:0"
    cruise_vx = 0.70

    env, wm, vel_actor = load_velocity_sim_and_models(num_teams * num_agents, device=device)
    try:
        rep_mod = wm.representation
        graph = GraphInteractionModel(rep_mod.num_bodies, sigma=2.0).to(device)
        single = SingleAgentWorldModel(wm.dynamics, wm.sim_context.output_dim)
        multi = MultiAgentWorldModel(single, relations=graph)

        hi_actor = HighLevelVelocityActor(in_dim=19, hidden_dim=128, cruise_vx=cruise_vx).to(device)
        critic = CentralizedGraphCritic(node_dim=214 + 19, hidden_dim=256, num_bins=255).to(device)
        target_critic = copy.deepcopy(critic).eval().requires_grad_(False)
        ret_ema = ReturnEMA(decay=0.99, min_scale=1.0).to(device)

        opt_actor = torch.optim.AdamW(hi_actor.parameters(), lr=1.5e-3, weight_decay=1e-4)
        opt_critic = torch.optim.AdamW(critic.parameters(), lr=4e-4, weight_decay=1e-4)

        print("=== E04 Baseline Evaluation (200 steps = 4.0s, open-loop cruise cmd) ===", flush=True)
        base_metrics, base_demo = evaluate_real_sim(
            env, wm, vel_actor, graph, hi_actor, num_teams, num_agents,
            seed=94001, steps=200, use_hi=False, cruise_vx=cruise_vx, record_team0=True,
        )
        print("Baseline:", json.dumps(base_metrics, indent=2), flush=True)

        print("=== E04 Training: Hierarchical Analytic-BPTT (H=12) + DreamerV3 Critic ===", flush=True)
        horizon = 12
        batch_size = 24
        total_updates = 100
        gamma = 0.99
        lam = 0.95
        ema_tau = 0.02
        replay_buf = []
        train_log = []
        best_val_ret = base_metrics["total_return"]
        best_state = copy.deepcopy(hi_actor.state_dict())
        best_upd = 0

        for upd in range(1, total_updates + 1):
            if upd in (1, 26, 51, 76):
                new_data = collect_replay(
                    env, wm, vel_actor, graph, hi_actor, num_teams, num_agents,
                    seed=84000 + upd, steps=80, use_hi=(upd > 1), cruise_vx=cruise_vx,
                )
                replay_buf.extend(new_data)
                if len(replay_buf) > 100:
                    replay_buf = replay_buf[-100:]

            batch = sample_batch(replay_buf, batch_size, device)
            b, n = batch_size, num_agents
            state_local = PhysicalState(batch["rep"], batch["aux_local"])
            world_off = batch["world_off"]
            history = batch["history"].reshape(b * n, 10, 93)
            prev_cmd = batch["prev_cmd"]
            ctx = batch["context"]
            ctx_flat = ctx.reshape(b * n, -1)
            ref = batch["reference"]
            cruise_vel_w = batch["cruise_vel_w"]

            imag_rewards, imag_conts, imag_cfeats = [], [], []
            for t in range(horizon):
                aux_w = torch.cat((state_local.aux[..., :3] + world_off, state_local.aux[..., 3:]), dim=-1)
                state_w = PhysicalState(state_local.rep, aux_w)
                af, _ = build_hi_features(graph, state_w, ref, cruise_vel_w)
                cmd = hi_actor(af)  # [B, N, 3] — differentiable!

                # Differentiable forward through frozen SuperMimic Velocity Actor -> 29D joints!
                act_flat = vel_actor(build_actor_obs_td({"velocity": cmd.reshape(b * n, 3)}, history))
                act = act_flat.reshape(b, n, 29)

                # Differentiable forward through frozen SuperMimic Dynamics!
                state_local = multi.step(state_local, act, ctx)
                aux_nxt_w = torch.cat((state_local.aux[..., :3] + world_off, state_local.aux[..., 3:]), dim=-1)
                state_nxt_w = PhysicalState(state_local.rep, aux_nxt_w)

                r_t, c_t, _ = step_hierarchical_reward(
                    graph, state_nxt_w, cmd, prev_cmd, ref, cruise_vel_w
                )
                imag_rewards.append(r_t)
                imag_conts.append(c_t)
                prev_cmd = cmd

                # Differentiable closed-loop sensor update
                rep_flat = state_local.rep.reshape(b * n, -1)
                aux_flat = state_local.aux.reshape(b * n, 7)
                j_state = rep_mod.joint_state(rep_flat)
                next_sensor = rep_mod.compute_actor_sensor(
                    rep_flat, ctx_flat, aux_state=aux_flat, joint_state=j_state,
                    last_action=act_flat, noisy=False,
                )
                history = torch.cat((history[:, 1:], next_sensor.unsqueeze(1)), dim=1)

                _, cf = build_hi_features(graph, state_nxt_w, ref, cruise_vel_w)
                imag_cfeats.append(cf)

            rewards_seq = torch.stack(imag_rewards, dim=0)
            conts_seq = torch.stack(imag_conts, dim=0)
            cfeats_seq = torch.stack(imag_cfeats, dim=0)

            target_values = target_critic(cfeats_seq).mean()
            lambda_rets = compute_lambda_returns(rewards_seq, target_values, conts_seq, gamma=gamma, lam=lam)
            scale = ret_ema.update(lambda_rets)

            opt_actor.zero_grad()
            actor_loss = -(lambda_rets.mean() / scale)
            actor_loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(hi_actor.parameters(), 10.0))
            opt_actor.step()

            opt_critic.zero_grad()
            critic_loss = critic(cfeats_seq.detach()).loss(lambda_rets.detach()).mean()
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
                "actor_grad_norm": gn,
            }
            train_log.append(row)
            if upd in (1, 10, 25, 50, 75, 100):
                print(
                    f"upd {upd:3d}/{total_updates}: imag_R={row['imag_return_mean']:.3f}, "
                    f"lam_R={row['lambda_ret_mean']:.3f}, critic_loss={row['critic_loss']:.3f}, gn={gn:.3f}",
                    flush=True,
                )
            if upd in (25, 50, 75, 100):
                vm, _ = evaluate_real_sim(
                    env, wm, vel_actor, graph, hi_actor, num_teams, num_agents,
                    seed=94001, steps=200, use_hi=True, cruise_vx=cruise_vx, record_team0=False,
                )
                print(
                    f"  [val@{upd:3d}] ret={vm['total_return']:.1f}, form={vm['init_formation_rmse_m']:.3f}->{vm['final_formation_rmse_m']:.3f}m, "
                    f"sync={vm['final_vel_sync_rmse_ms']:.3f}m/s, minD={vm['init_min_dist_m']:.2f}->{vm['final_min_dist_m']:.2f}m, fall={vm['fall_rate']:.2f}",
                    flush=True,
                )
                if vm["fall_rate"] == 0.0 and vm["total_return"] > best_val_ret:
                    best_val_ret = vm["total_return"]
                    best_state = copy.deepcopy(hi_actor.state_dict())
                    best_upd = upd

        print(f"=== Loading best 0%-fall checkpoint (upd={best_upd}, val_ret={best_val_ret:.1f}) ===", flush=True)
        hi_actor.load_state_dict(best_state)
        e04_metrics, e04_demo = evaluate_real_sim(
            env, wm, vel_actor, graph, hi_actor, num_teams, num_agents,
            seed=94001, steps=200, use_hi=True, cruise_vx=cruise_vx, record_team0=True,
        )
        print("E04 Trained:", json.dumps(e04_metrics, indent=2), flush=True)

        torch.save(
            {"hi_actor": hi_actor.state_dict(), "critic": critic.state_dict(), "cruise_vx": cruise_vx},
            HERE / "e04_checkpoint.pt",
        )
        torch.save({"baseline": base_demo, "e04": e04_demo}, HERE / "e04_demo_rollout.pt")
        with (HERE / "e04_train_log.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(train_log[0].keys()))
            w.writeheader()
            w.writerows(train_log)

        eval_rows = [
            {"method": "baseline_cruise_velocity"} | base_metrics,
            {"method": "e04_hierarchical_supermimic_dreamerv3"} | e04_metrics,
        ]
        with (ROOT / "reports" / "E04_eval_summary.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(eval_rows[0].keys()))
            w.writeheader()
            w.writerows(eval_rows)

        summary = {
            "best_update": best_upd,
            "baseline": base_metrics,
            "e04_trained": e04_metrics,
            "return_improvement": e04_metrics["total_return"] - base_metrics["total_return"],
            "final_formation_rmse_reduction_pct": 100.0
            * (base_metrics["final_formation_rmse_m"] - e04_metrics["final_formation_rmse_m"])
            / max(base_metrics["final_formation_rmse_m"], 1e-8),
            "final_vel_sync_reduction_pct": 100.0
            * (base_metrics["final_vel_sync_rmse_ms"] - e04_metrics["final_vel_sync_rmse_ms"])
            / max(base_metrics["final_vel_sync_rmse_ms"], 1e-8),
            "elapsed_seconds": time.perf_counter() - t0,
        }
        (HERE / "e04_summary.json").write_text(json.dumps(summary, indent=2))
        print("=== E04 COMPLETE ===", flush=True)
        print(json.dumps(summary, indent=2), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
