"""E05: 4-Way Core Ablation Study for SuperMimic x DreamerV3 Multi-Agent Control.

Compares under identical budget (80 updates, H=12, same frozen velocity base & replay):
  M1_REINFORCE_DreamerV3        : DreamerV3 Critic + REINFORCE (NO analytic BPTT)
  M2_Pure_BPTT_NoCritic         : SuperMimic Analytic BPTT only (NO DreamerV3 Critic)
  M3_Hybrid_BPTT_DreamerV3      : Analytic BPTT + DreamerV3 Two-Hot Critic (memoryless)
  M4_Full_SuperMimic_DreamerV3_RSSM : Analytic BPTT + DreamerV3 Critic + Residual RSSM

Evaluates all 4 methods on BOTH Clean and Partial-Observability (30% neighbor comm
dropout + 0.12m pos / 0.10m/s vel sensor noise) 200-step (4.0s) real MuJoCo Warp rollouts.
"""

import copy
import csv
import json
import sys
import time
from pathlib import Path

import torch
from torch import nn
import warp as wp

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "E03"))
sys.path.insert(0, str(ROOT / "experiments" / "E04"))
sys.path.insert(0, str(HERE))
sys.path.insert(0, "/mnt/d/supermimic")

from dreamerv3_core import CentralizedGraphCritic, ReturnEMA, compute_lambda_returns
from models.graph_interaction import GraphInteractionModel
from models.multi_agent_world_model import MultiAgentWorldModel
from models.single_agent_world_model import PhysicalState, SingleAgentWorldModel
from residual_rssm import ResidualRSSM
from supermimic.tasks.task_spec import build_actor_obs_td
from rl_velocity import fall_termination
from train_e04_hierarchical import (
    HighLevelVelocityActor,
    build_hi_features,
    load_velocity_sim_and_models,
    reset_upright_walking,
    step_hierarchical_reward,
    v_formation,
)


def corrupt_team_features(actor_feats: torch.Tensor, gen: torch.Generator, dropout_p: float = 0.30, pos_noise: float = 0.12, vel_noise: float = 0.10):
    """Apply partial observability to the neighbor-communication slice of actor_feats [..., 19].

    Indices in actor_feats:
      0..9   : local proprio (root_z, grav_z, hx, hy, vel_h[3], cruise_h[3]) -> always available
      10..12 : form_err_h[3]   (neighbor-dependent)
      13..15 : vel_diff_h[3]   (neighbor-dependent)
      16..17 : repulse_h[2]    (neighbor-dependent)
      18     : min_d[1]        (neighbor-dependent)
    """
    out = actor_feats.clone()
    shape_prefix = out.shape[:-1]
    # Add sensor noise to neighbor-derived channels
    n_pos = torch.randn(*shape_prefix, 3, generator=gen, device=out.device, dtype=out.dtype) * pos_noise
    n_vel = torch.randn(*shape_prefix, 3, generator=gen, device=out.device, dtype=out.dtype) * vel_noise
    out[..., 10:13] = out[..., 10:13] + n_pos
    out[..., 13:16] = out[..., 13:16] + n_vel
    # Packet dropout: zero out neighbor channels with probability dropout_p
    keep = (torch.rand(*shape_prefix, 1, generator=gen, device=out.device) >= dropout_p).to(out.dtype)
    out[..., 10:19] = out[..., 10:19] * keep
    return out


class GaussianHighLevelActor(nn.Module):
    """Stochastic Gaussian wrapper for M1 REINFORCE ablation (same capacity as HighLevelVelocityActor)."""

    def __init__(self, in_dim: int = 19, hidden_dim: int = 128, cruise_vx: float = 0.70, std: float = 0.12):
        super().__init__()
        self.mean_actor = HighLevelVelocityActor(in_dim=in_dim, hidden_dim=hidden_dim, cruise_vx=cruise_vx)
        self.std = std

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        return self.mean_actor(feats)

    def sample_and_logprob(self, feats: torch.Tensor):
        mu = self.mean_actor(feats)
        dist = torch.distributions.Normal(mu, self.std)
        raw = dist.sample()
        cmd = torch.stack(
            (raw[..., 0].clamp(0.15, 1.25), raw[..., 1].clamp(-0.40, 0.40), raw[..., 2].clamp(-0.60, 0.60)),
            dim=-1,
        )
        logp = dist.log_prob(cmd).sum(dim=(-1, -2))  # sum over agents & 3 cmd dims -> [B]
        ent = dist.entropy().sum(dim=(-1, -2))
        return cmd, logp, ent


class RSSMHighLevelActor(nn.Module):
    """High-level actor conditioned on both current obs_feat and ResidualRSSM belief [h, z]."""

    def __init__(self, obs_dim: int = 19, rssm_feat_dim: int = 128, hidden_dim: int = 128, cruise_vx: float = 0.70):
        super().__init__()
        self.base = HighLevelVelocityActor(
            in_dim=obs_dim + rssm_feat_dim, hidden_dim=hidden_dim, cruise_vx=cruise_vx
        )

    def forward(self, obs_feat: torch.Tensor, h: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return self.base(torch.cat((obs_feat, h, z), dim=-1))


@torch.no_grad()
def collect_replay_e05(
    env, wm, vel_actor, graph, actor, rssm, num_teams, num_agents, seed, steps=80,
    use_policy=False, use_rssm=False, cruise_vx=0.70, partial_obs=False,
):
    device = env.device
    rep_mod = wm.representation
    gen = torch.Generator(device=device).manual_seed(seed)
    stream = wp.stream_from_torch(torch.cuda.current_stream())
    buf = []
    with wp.ScopedStream(stream):
        obs, history, _, ctx_flat = reset_upright_walking(
            env, wm, vel_actor, num_teams, num_agents, seed, cruise_vx=cruise_vx
        )
        ctx = ctx_flat.reshape(num_teams, num_agents, -1)
        ideal_off = v_formation(device, torch.float32, num_teams, num_agents)
        disturb = torch.zeros(num_teams, num_agents, 3, device=device)
        disturb[..., :2] = (
            torch.randn(num_teams, num_agents, 2, generator=gen, device=device).clamp(-1.8, 1.8) * 0.35
        )
        aux0_local = rep_mod.extract_aux_state(obs["full_state"]).reshape(num_teams, num_agents, 7)
        world_off = torch.zeros_like(ideal_off)
        world_off[..., :2] = ideal_off[..., :2] + disturb[..., :2] - aux0_local[..., :2]

        cruise_vel_w = torch.tensor([cruise_vx, 0.0, 0.0], device=device).view(1, 1, 3).expand(num_teams, num_agents, 3)
        reference = torch.cat((ideal_off, cruise_vel_w), dim=-1)
        prev_cmd = cruise_vel_w.clone()

        h_rssm, z_rssm = (
            rssm.init_state((num_teams, num_agents), device) if use_rssm else (None, None)
        )

        for t in range(steps):
            rep_t = rep_mod.represent(obs["full_state"]).reshape(num_teams, num_agents, -1)
            aux_local = rep_mod.extract_aux_state(obs["full_state"]).reshape(num_teams, num_agents, 7)
            aux_world = torch.cat((aux_local[..., :3] + world_off, aux_local[..., 3:]), dim=-1)
            state_w = PhysicalState(rep_t, aux_world)

            af_clean, _ = build_hi_features(graph, state_w, reference, cruise_vel_w)
            af_obs = corrupt_team_features(af_clean, gen) if partial_obs else af_clean

            if use_rssm:
                h_rssm, z_rssm, _, _ = rssm.observe_step(h_rssm, z_rssm, prev_cmd, af_obs, deterministic=False)

            if t % 2 == 0:
                entry = {
                    "rep": rep_t.clone().cpu(),
                    "aux_local": aux_local.clone().cpu(),
                    "world_off": world_off.clone().cpu(),
                    "history": history.reshape(num_teams, num_agents, 10, 93).clone().cpu(),
                    "prev_cmd": prev_cmd.clone().cpu(),
                    "context": ctx.clone().cpu(),
                    "reference": reference.clone().cpu(),
                    "cruise_vel_w": cruise_vel_w.clone().cpu(),
                    "af_obs": af_obs.clone().cpu(),
                    "af_clean": af_clean.clone().cpu(),
                }
                if use_rssm:
                    entry["h_rssm"] = h_rssm.clone().cpu()
                    entry["z_rssm"] = z_rssm.clone().cpu()
                buf.append(entry)

            if use_policy:
                cmd = actor(af_obs, h_rssm, z_rssm) if use_rssm else actor(af_obs)
            else:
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


def sample_batch(buf, batch_size, device):
    c_idx = torch.randint(0, len(buf), (batch_size,))
    t_idx = torch.randint(0, buf[0]["rep"].shape[0], (batch_size,))
    return {
        k: torch.stack([buf[int(c)][k][int(b)] for c, b in zip(c_idx, t_idx)]).to(device)
        for k in buf[0].keys()
    }


@torch.no_grad()
def eval_method(
    env, wm, vel_actor, graph, actor, rssm, num_teams, num_agents, seed, steps=200,
    use_policy=True, use_rssm=False, cruise_vx=0.70, partial_obs=False,
):
    device = env.device
    rep_mod = wm.representation
    gen = torch.Generator(device=device).manual_seed(seed + 777)
    stream = wp.stream_from_torch(torch.cuda.current_stream())
    with wp.ScopedStream(stream):
        obs, history, _, ctx_flat = reset_upright_walking(
            env, wm, vel_actor, num_teams, num_agents, seed, cruise_vx=cruise_vx
        )
        ideal_off = v_formation(device, torch.float32, num_teams, num_agents)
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
        prev_cmd = cruise_vel_w.clone()
        h_rssm, z_rssm = (
            rssm.init_state((num_teams, num_agents), device) if use_rssm else (None, None)
        )

        rewards, forms, syncs, min_dists = [], [], [], []
        falls = torch.zeros(num_teams, dtype=torch.bool, device=device)

        for _ in range(steps):
            rep_t = rep_mod.represent(obs["full_state"]).reshape(num_teams, num_agents, -1)
            aux_local = rep_mod.extract_aux_state(obs["full_state"]).reshape(num_teams, num_agents, 7)
            aux_world = torch.cat((aux_local[..., :3] + world_off, aux_local[..., 3:]), dim=-1)
            state_w = PhysicalState(rep_t, aux_world)

            af_clean, _ = build_hi_features(graph, state_w, reference, cruise_vel_w)
            af_obs = corrupt_team_features(af_clean, gen) if partial_obs else af_clean

            if use_rssm:
                h_rssm, z_rssm, _, _ = rssm.observe_step(h_rssm, z_rssm, prev_cmd, af_obs, deterministic=True)

            if not use_policy:
                cmd = cruise_vel_w.clone()
            elif use_rssm:
                cmd = actor(af_obs, h_rssm, z_rssm)
            else:
                cmd = actor(af_obs)

            gt_rep = rep_mod.represent(obs["full_state"])
            sensor = rep_mod.compute_actor_sensor(gt_rep, ctx_flat, sim_actor_obs=obs["actor"])
            history = torch.cat((history[:, 1:], sensor.unsqueeze(1)), dim=1)
            act = vel_actor(build_actor_obs_td({"velocity": cmd.reshape(-1, 3)}, history))
            obs, _, _, _ = env.step(act)
            torch.cuda.synchronize()

            falls = falls | fall_termination(env.unwrapped).reshape(num_teams, num_agents).any(-1)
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

        return {
            "total_return": float(torch.stack(rewards).sum(0).mean()),
            "mean_formation_rmse_m": float(torch.stack(forms).mean()),
            "final_formation_rmse_m": float(torch.stack(forms)[-20:].mean()),
            "final_vel_sync_rmse_ms": float(torch.stack(syncs)[-20:].mean()),
            "final_min_dist_m": float(torch.stack(min_dists)[-20:].mean()),
            "fall_rate": float(falls.float().mean()),
        }


def train_one_method(method_name, env, wm, vel_actor, graph, multi, num_teams, num_agents, cruise_vx=0.70):
    t0 = time.perf_counter()
    device = env.device
    rep_mod = wm.representation
    torch.manual_seed(55001)

    use_rssm = method_name == "M4_Full_SuperMimic_DreamerV3_RSSM"
    use_critic = method_name != "M2_Pure_BPTT_NoCritic"
    use_reinforce = method_name == "M1_REINFORCE_DreamerV3"

    rssm = ResidualRSSM(obs_dim=19, cmd_dim=3, deter_dim=64, num_cats=8, num_classes=8).to(device) if use_rssm else None
    if use_reinforce:
        actor = GaussianHighLevelActor(in_dim=19, hidden_dim=128, cruise_vx=cruise_vx, std=0.12).to(device)
    elif use_rssm:
        actor = RSSMHighLevelActor(obs_dim=19, rssm_feat_dim=rssm.feat_dim, hidden_dim=128, cruise_vx=cruise_vx).to(device)
    else:
        actor = HighLevelVelocityActor(in_dim=19, hidden_dim=128, cruise_vx=cruise_vx).to(device)

    critic_dim = 214 + 19 + (rssm.feat_dim if use_rssm else 0)
    critic = CentralizedGraphCritic(node_dim=critic_dim, hidden_dim=256, num_bins=255).to(device) if use_critic else None
    target_critic = copy.deepcopy(critic).eval().requires_grad_(False) if use_critic else None
    ret_ema = ReturnEMA(decay=0.99, min_scale=1.0).to(device)

    opt_actor = torch.optim.AdamW(actor.parameters(), lr=1.5e-3, weight_decay=1e-4)
    opt_critic = torch.optim.AdamW(critic.parameters(), lr=4e-4, weight_decay=1e-4) if use_critic else None
    opt_rssm = torch.optim.AdamW(rssm.parameters(), lr=1e-3, weight_decay=1e-4) if use_rssm else None

    horizon = 12
    batch_size = 24
    total_updates = 80
    gamma, lam, ema_tau = 0.99, 0.95, 0.02
    replay_buf = []
    curve = []
    rssm_log = []
    gen = torch.Generator(device=device).manual_seed(66001)

    print(f"\n================ Training {method_name} ================", flush=True)
    for upd in range(1, total_updates + 1):
        if upd in (1, 21, 41, 61):
            # M4 trains with mixed clean + partial observability so RSSM learns real belief filtering
            new_data = collect_replay_e05(
                env, wm, vel_actor, graph, actor, rssm, num_teams, num_agents,
                seed=85000 + upd, steps=80, use_policy=(upd > 1), use_rssm=use_rssm,
                cruise_vx=cruise_vx, partial_obs=use_rssm,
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

        # Step 1 (M4 only): Update ResidualRSSM via DreamerV3 KL-balanced free-bits loss
        if use_rssm:
            opt_rssm.zero_grad()
            h_obs, z_obs, p_log, q_log = rssm.observe_step(
                batch["h_rssm"].detach(), batch["z_rssm"].detach(), prev_cmd, batch["af_obs"], deterministic=False
            )
            target_team_obs = batch["af_clean"][..., 10:16]  # clean [form_err_h(3), vel_diff_h(3)]
            rssm_loss, rinfo = rssm.loss(h_obs, z_obs, p_log, q_log, target_team_obs, free_bits=1.0)
            rssm_loss.backward()
            torch.nn.utils.clip_grad_norm_(rssm.parameters(), 10.0)
            opt_rssm.step()
            rssm_log.append({"update": upd, "rssm_loss": float(rssm_loss.item()), **rinfo})
            h_cur, z_cur = h_obs.detach(), z_obs.detach()
        else:
            h_cur, z_cur = None, None

        imag_rewards, imag_conts, imag_cfeats, imag_logps, imag_ents = [], [], [], [], []
        for _ in range(horizon):
            aux_w = torch.cat((state_local.aux[..., :3] + world_off, state_local.aux[..., 3:]), dim=-1)
            state_w = PhysicalState(state_local.rep, aux_w)
            af_clean, _ = build_hi_features(graph, state_w, ref, cruise_vel_w)
            af_in = corrupt_team_features(af_clean, gen) if use_rssm else af_clean

            if use_reinforce:
                cmd, logp, ent = actor.sample_and_logprob(af_in.detach())
                imag_logps.append(logp)
                imag_ents.append(ent)
                with torch.no_grad():
                    act_flat = vel_actor(build_actor_obs_td({"velocity": cmd.detach().reshape(b * n, 3)}, history))
                    state_local = multi.step(state_local, act_flat.reshape(b, n, 29), ctx)
                    aux_nxt_w = torch.cat((state_local.aux[..., :3] + world_off, state_local.aux[..., 3:]), dim=-1)
                    state_nxt_w = PhysicalState(state_local.rep, aux_nxt_w)
                    r_t, c_t, _ = step_hierarchical_reward(graph, state_nxt_w, cmd.detach(), prev_cmd, ref, cruise_vel_w)
                    rep_flat = state_local.rep.reshape(b * n, -1)
                    aux_flat = state_local.aux.reshape(b * n, 7)
                    next_sensor = rep_mod.compute_actor_sensor(
                        rep_flat, ctx_flat, aux_state=aux_flat,
                        joint_state=rep_mod.joint_state(rep_flat), last_action=act_flat, noisy=False,
                    )
                    history = torch.cat((history[:, 1:], next_sensor.unsqueeze(1)), dim=1)
                    _, cf = build_hi_features(graph, state_nxt_w, ref, cruise_vel_w)
                prev_cmd = cmd.detach()
            else:
                if use_rssm:
                    cmd = actor(af_in, h_cur, z_cur)
                    h_cur, z_cur, _ = rssm.prior_step(h_cur, z_cur, cmd, deterministic=False)
                else:
                    cmd = actor(af_in)
                act_flat = vel_actor(build_actor_obs_td({"velocity": cmd.reshape(b * n, 3)}, history))
                state_local = multi.step(state_local, act_flat.reshape(b, n, 29), ctx)
                aux_nxt_w = torch.cat((state_local.aux[..., :3] + world_off, state_local.aux[..., 3:]), dim=-1)
                state_nxt_w = PhysicalState(state_local.rep, aux_nxt_w)
                r_t, c_t, _ = step_hierarchical_reward(graph, state_nxt_w, cmd, prev_cmd, ref, cruise_vel_w)
                prev_cmd = cmd

                rep_flat = state_local.rep.reshape(b * n, -1)
                aux_flat = state_local.aux.reshape(b * n, 7)
                next_sensor = rep_mod.compute_actor_sensor(
                    rep_flat, ctx_flat, aux_state=aux_flat,
                    joint_state=rep_mod.joint_state(rep_flat), last_action=act_flat, noisy=False,
                )
                history = torch.cat((history[:, 1:], next_sensor.unsqueeze(1)), dim=1)
                _, cf = build_hi_features(graph, state_nxt_w, ref, cruise_vel_w)
                if use_rssm:
                    cf = torch.cat((cf, h_cur, z_cur), dim=-1)

            imag_rewards.append(r_t)
            imag_conts.append(c_t)
            imag_cfeats.append(cf)

        rewards_seq = torch.stack(imag_rewards, dim=0)
        conts_seq = torch.stack(imag_conts, dim=0)
        cfeats_seq = torch.stack(imag_cfeats, dim=0)

        if use_critic:
            target_values = target_critic(cfeats_seq).mean()
            lambda_rets = compute_lambda_returns(rewards_seq, target_values, conts_seq, gamma=gamma, lam=lam)
        else:
            # M2: Pure short-horizon BPTT (V = 0)
            zeros_v = torch.zeros_like(rewards_seq)
            lambda_rets = compute_lambda_returns(rewards_seq, zeros_v, conts_seq, gamma=gamma, lam=1.0)

        scale = ret_ema.update(lambda_rets)
        opt_actor.zero_grad()
        if use_reinforce:
            logps = torch.stack(imag_logps, dim=0)
            ents = torch.stack(imag_ents, dim=0)
            adv = ((lambda_rets - target_values).detach() / scale).clamp(-5.0, 5.0)
            actor_loss = -(adv * logps).mean() - 0.003 * ents.mean()
        else:
            actor_loss = -(lambda_rets.mean() / scale)
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 10.0)
        opt_actor.step()

        if use_critic:
            opt_critic.zero_grad()
            c_loss = critic(cfeats_seq.detach()).loss(lambda_rets.detach()).mean()
            c_loss.backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), 10.0)
            opt_critic.step()
            with torch.no_grad():
                for p, tp in zip(critic.parameters(), target_critic.parameters()):
                    tp.lerp_(p, ema_tau)

        if upd in (20, 40, 60, 80):
            vc = eval_method(
                env, wm, vel_actor, graph, actor, rssm, num_teams, num_agents,
                seed=95001, steps=200, use_policy=True, use_rssm=use_rssm,
                cruise_vx=cruise_vx, partial_obs=False,
            )
            vp = eval_method(
                env, wm, vel_actor, graph, actor, rssm, num_teams, num_agents,
                seed=95001, steps=200, use_policy=True, use_rssm=use_rssm,
                cruise_vx=cruise_vx, partial_obs=True,
            )
            pt = {
                "method": method_name,
                "update": upd,
                "clean_return": vc["total_return"],
                "clean_final_form_m": vc["final_formation_rmse_m"],
                "clean_final_sync_ms": vc["final_vel_sync_rmse_ms"],
                "clean_final_min_dist_m": vc["final_min_dist_m"],
                "clean_fall_rate": vc["fall_rate"],
                "po_return": vp["total_return"],
                "po_final_form_m": vp["final_formation_rmse_m"],
                "po_final_sync_ms": vp["final_vel_sync_rmse_ms"],
                "po_final_min_dist_m": vp["final_min_dist_m"],
                "po_fall_rate": vp["fall_rate"],
            }
            curve.append(pt)
            print(
                f"  [{method_name}@{upd:2d}] CLEAN ret={vc['total_return']:.1f} form={vc['final_formation_rmse_m']:.3f}m | "
                f"PO(30%drop) ret={vp['total_return']:.1f} form={vp['final_formation_rmse_m']:.3f}m fall={vp['fall_rate']:.2f}",
                flush=True,
            )

    if use_rssm:
        torch.save({"actor": actor.state_dict(), "rssm": rssm.state_dict(), "critic": critic.state_dict()}, HERE / "e05_full_rssm_ckpt.pt")
        with (HERE / "e05_rssm_log.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rssm_log[0].keys()))
            w.writeheader()
            w.writerows(rssm_log)

    return curve, time.perf_counter() - t0


def main():
    t0 = time.perf_counter()
    num_teams, num_agents, cruise_vx = 8, 3, 0.70
    device = "cuda:0"
    env, wm, vel_actor = load_velocity_sim_and_models(num_teams * num_agents, device=device)
    try:
        graph = GraphInteractionModel(wm.representation.num_bodies, sigma=2.0).to(device)
        single = SingleAgentWorldModel(wm.dynamics, wm.sim_context.output_dim)
        multi = MultiAgentWorldModel(single, relations=graph)

        # Evaluate Baseline (constant cruise) on Clean & PO
        base_clean = eval_method(env, wm, vel_actor, graph, None, None, num_teams, num_agents, 95001, 200, False, False, cruise_vx, False)
        base_po = eval_method(env, wm, vel_actor, graph, None, None, num_teams, num_agents, 95001, 200, False, False, cruise_vx, True)
        print("Baseline CLEAN:", json.dumps(base_clean), flush=True)

        methods = [
            "M1_REINFORCE_DreamerV3",
            "M2_Pure_BPTT_NoCritic",
            "M3_Hybrid_BPTT_DreamerV3",
            "M4_Full_SuperMimic_DreamerV3_RSSM",
        ]
        all_curves = []
        final_table = [
            {
                "method": "Baseline_Cruise",
                "clean_return": base_clean["total_return"],
                "clean_final_form_m": base_clean["final_formation_rmse_m"],
                "clean_final_sync_ms": base_clean["final_vel_sync_rmse_ms"],
                "clean_final_min_dist_m": base_clean["final_min_dist_m"],
                "clean_fall_rate": base_clean["fall_rate"],
                "po_return": base_po["total_return"],
                "po_final_form_m": base_po["final_formation_rmse_m"],
                "po_final_sync_ms": base_po["final_vel_sync_rmse_ms"],
                "po_final_min_dist_m": base_po["final_min_dist_m"],
                "po_fall_rate": base_po["fall_rate"],
                "train_seconds": 0.0,
            }
        ]

        for m in methods:
            curve, dt_s = train_one_method(m, env, wm, vel_actor, graph, multi, num_teams, num_agents, cruise_vx)
            all_curves.extend(curve)
            last = curve[-1]
            final_table.append({k: v for k, v in last.items() if k != "update"} | {"train_seconds": dt_s})

        with (HERE / "e05_ablation_curves.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(all_curves[0].keys()))
            w.writeheader()
            w.writerows(all_curves)
        with (ROOT / "reports" / "E05_ablation_summary.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(final_table[0].keys()))
            w.writeheader()
            w.writerows(final_table)
        (HERE / "e05_summary.json").write_text(
            json.dumps({"final_table": final_table, "elapsed_seconds": time.perf_counter() - t0}, indent=2)
        )
        print("\n=== E05 4-WAY ABLATION COMPLETE ===", flush=True)
        print(json.dumps(final_table, indent=2), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
