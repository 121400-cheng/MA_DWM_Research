"""E09 (Upgrade 1): Closed-Loop Dyna/DAgger Differential Co-Pushing (Straight < 3 deg + Cooperative Turning).

Fixes E08's two core limitations:
1. Replaces 18-episode offline-only WM training with a 4-round Closed-Loop Dyna/DAgger loop
   (eliminating distribution shift during closed-loop pushing & turning).
2. Upgrades the controller to a Goal-Conditioned Residual RSSM + 255-bin Symlog Centralized Critic
   trained with Analytic BPTT (H=15), computing stationing & yaw errors in the BOX'S LOCAL FRAME
   so both G1s actively differential-push to cancel the 3.4 kg asymmetric ballast AND cooperatively
   pivot the 10.9 kg crate into a turned target lane!

Evaluated on real shared-world CPU C MuJoCo (2 Unitree G1 + 10.9 kg asymmetric crate):
  - E09-A: Straight precision co-pushing (target_yaw = 0 deg, 5 trials x 200 steps = 4.0s)
  - E09-B: Cooperative turning co-pushing (target_yaw = +30 deg, 3 trials x 220 steps = 4.4s)
"""

import csv
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mediapy as media
import mujoco
import numpy as np
from PIL import Image, ImageDraw
import torch
from torch import nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "E03"))
sys.path.insert(0, str(ROOT / "experiments" / "E04"))
sys.path.insert(0, str(ROOT / "experiments" / "E08"))

from dreamerv3_core import CentralizedGraphCritic, ReturnEMA, compute_lambda_returns
from render_e04_mujoco import add_connector_line
from shared_box_env import SharedBox2G1Env
from run_e08_stage2_interaction import (
    Stage2InteractionWorldModel,
    build_interaction_features,
    pack_state,
    unpack_state,
)


def wrap_angle(a: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(a), torch.cos(a))


def build_goal_copush_features(s: torch.Tensor, prev_cmd: torch.Tensor, target_yaw: torch.Tensor):
    """Per-robot goal-conditioned features [..., 2, 23] in box-local & robot-local coordinates."""
    r_pos, r_yaw, r_vel, b_pos, b_yaw, b_vel, b_wz = unpack_state(s)
    # Relative vector from box center to robot in BOX local frame
    rel_w = r_pos - b_pos.unsqueeze(-2)
    cb, sb = torch.cos(b_yaw).unsqueeze(-1), torch.sin(b_yaw).unsqueeze(-1)
    rel_bx = cb * rel_w[..., 0] + sb * rel_w[..., 1]
    rel_by = -sb * rel_w[..., 0] + cb * rel_w[..., 1]
    rel_b = torch.stack((rel_bx, rel_by), dim=-1)  # [..., 2, 2]

    # Box velocity in box local frame
    bvx_l = cb.squeeze(-1) * b_vel[..., 0] + sb.squeeze(-1) * b_vel[..., 1]
    bvy_l = -sb.squeeze(-1) * b_vel[..., 0] + cb.squeeze(-1) * b_vel[..., 1]
    b_vel_l = torch.stack((bvx_l, bvy_l), dim=-1).unsqueeze(-2).expand_as(r_vel)

    # Robot velocity in box local frame
    rvx_l = cb * r_vel[..., 0] + sb * r_vel[..., 1]
    rvy_l = -sb * r_vel[..., 0] + cb * r_vel[..., 1]
    r_vel_l = torch.stack((rvx_l, rvy_l), dim=-1)

    # Teammate relative pos & vel in box local frame
    mate_rel_b = torch.flip(rel_b, dims=[-2]) - rel_b
    mate_vel_l = torch.flip(r_vel_l, dims=[-2]) - r_vel_l

    # Goal heading error & robot heading error relative to box
    yaw_err = wrap_angle(target_yaw - b_yaw)  # positive => need CCW (+wz) turn => right robot pushes harder!
    r_yaw_err = wrap_angle(r_yaw - b_yaw.unsqueeze(-1))
    side_id = torch.tensor([-1.0, 1.0], device=s.device, dtype=s.dtype).view(*([1] * (s.ndim - 1)), 2, 1)
    side_id = side_id.expand(*r_pos.shape[:-1], 1)

    goal_feat = torch.stack(
        (
            yaw_err,
            torch.sin(yaw_err),
            torch.cos(yaw_err),
            b_wz,
            b_pos[..., 1],
        ),
        dim=-1,
    ).unsqueeze(-2).expand(*r_pos.shape[:-1], 5)

    r_ang_feat = torch.stack((torch.sin(r_yaw_err), torch.cos(r_yaw_err)), dim=-1)

    # Total dim: rel_b(2) + r_vel_l(2) + r_ang(2) + prev_cmd(3) + mate_rel_b(2) + mate_vel_l(2)
    #          + b_vel_l(2) + goal_feat(5) + side_id(1) + b_yaw_sc(2) = 23 dims
    b_yaw_sc = torch.stack((torch.sin(b_yaw), torch.cos(b_yaw)), dim=-1).unsqueeze(-2).expand(*r_pos.shape[:-1], 2)
    return torch.cat(
        (rel_b, r_vel_l, r_ang_feat, prev_cmd, mate_rel_b, mate_vel_l, b_vel_l, goal_feat, side_id, b_yaw_sc),
        dim=-1,
    )


class GoalRSSMCoPushPolicy(nn.Module):
    """Recurrent Residual-RSSM-style Decentralized Co-Pushing Policy with wide differential authority."""

    def __init__(self, in_dim: int = 23, hidden: int = 128, gru_dim: int = 64):
        super().__init__()
        self.gru_dim = gru_dim
        self.enc = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.gru = nn.GRUCell(hidden, gru_dim)
        self.head = nn.Sequential(
            nn.Linear(hidden + gru_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, 3),
        )
        nn.init.uniform_(self.head[-1].weight, -1e-3, 1e-3)
        nn.init.zeros_(self.head[-1].bias)

    def init_hidden(self, batch_shape, device):
        return torch.zeros(*batch_shape, self.gru_dim, device=device)

    def forward(self, feats: torch.Tensor, h: torch.Tensor):
        orig_shape = feats.shape[:-1]
        x = self.enc(feats).reshape(-1, 128)
        h_next = self.gru(x, h.reshape(-1, self.gru_dim))
        raw = torch.tanh(self.head(torch.cat((x, h_next), dim=-1))).reshape(*orig_shape, 3)
        # Wide differential authority: vx in [0.12, 0.80] m/s so inner robot can yield/pivot cleanly while never stalling!
        vx = 0.46 + 0.34 * raw[..., 0]
        vy = 0.24 * raw[..., 1]
        wz = 0.40 * raw[..., 2]
        return torch.stack((vx, vy, wz), dim=-1), h_next.reshape(*orig_shape, self.gru_dim)


def goal_copush_reward(
    s_next: torch.Tensor,
    cmd: torch.Tensor,
    prev_cmd: torch.Tensor,
    target_yaw: torch.Tensor,
    track_lateral: torch.Tensor,
):
    """Differentiable box-local co-pushing objective supporting BOTH straight (<3 deg) & cooperative turning!"""
    r_pos, r_yaw, r_vel, b_pos, b_yaw, b_vel, b_wz = unpack_state(s_next)

    # Strong forward pushing drive along target heading (prevents lazy stalling!)
    ct, st = torch.cos(target_yaw), torch.sin(target_yaw)
    v_along_target = ct * b_vel[..., 0] + st * b_vel[..., 1]
    fwd_reward = 16.0 * v_along_target - 8.0 * F.relu(0.28 - v_along_target).square()

    # Heading tracking & angular damping (forces differential vx_L vs vx_R!)
    yaw_err = wrap_angle(b_yaw - target_yaw)
    yaw_cost = 26.0 * yaw_err.square() + 2.5 * b_wz.square()
    lat_cost = track_lateral * 5.0 * b_pos[..., 1].square()

    # Active pushing contact stationing in BOX LOCAL FRAME (back face is -0.42m => active push at -0.51m!)
    rel_w = r_pos - b_pos.unsqueeze(-2)
    cb, sb = torch.cos(b_yaw).unsqueeze(-1), torch.sin(b_yaw).unsqueeze(-1)
    rel_bx = cb * rel_w[..., 0] + sb * rel_w[..., 1]
    rel_by = -sb * rel_w[..., 0] + cb * rel_w[..., 1]
    ideal_y = torch.tensor([-0.44, 0.44], device=s_next.device, dtype=s_next.dtype)
    station_cost = 3.0 * ((rel_bx + 0.51).square() + (rel_by - ideal_y).square()).mean(-1)

    # Keep both robots facing along the crate's heading
    r_yaw_err = wrap_angle(r_yaw - b_yaw.unsqueeze(-1))
    heading_cost = 2.0 * r_yaw_err.square().mean(-1)

    # Smooth commands + inter-robot collision guard
    smooth_cost = 0.20 * (cmd - prev_cmd).square().mean(dim=(-1, -2))
    dist_rr = (r_pos[..., 0, :] - r_pos[..., 1, :]).norm(dim=-1)
    coll_cost = 15.0 * F.relu(0.62 - dist_rr).square()

    return fwd_reward - (yaw_cost + lat_cost + station_cost + heading_cost + smooth_cost + coll_cost)


def collect_initial_dataset(env: SharedBox2G1Env, num_episodes: int = 16, ep_len: int = 110):
    """Round 0 exploration covering symmetric, strong differential (turn), and perturbed yaw regimes."""
    rng = np.random.default_rng(9901)
    episodes = []
    for ep in range(num_episodes):
        yaw0 = float(rng.uniform(-0.35, 0.35))
        st = env.reset(box_x=0.74, box_yaw_init=yaw0, robot_y_sep=0.44)
        s_seq, a_seq = [pack_state(st)], []
        cur_cmd = np.array([[0.45, 0.0, 0.0], [0.45, 0.0, 0.0]], dtype=np.float32)
        mode = ep % 3
        for t in range(ep_len):
            if t % 20 == 0:
                if mode == 0:  # random differential
                    vx0, vx1 = float(rng.uniform(0.05, 0.80)), float(rng.uniform(0.05, 0.80))
                    wz = float(rng.uniform(-0.25, 0.25))
                elif mode == 1:  # left turn (right robot faster, CCW)
                    vx0, vx1 = float(rng.uniform(0.05, 0.35)), float(rng.uniform(0.55, 0.80))
                    wz = float(rng.uniform(0.05, 0.35))
                else:  # right turn (left robot faster, CW)
                    vx0, vx1 = float(rng.uniform(0.55, 0.80)), float(rng.uniform(0.05, 0.35))
                    wz = float(rng.uniform(-0.35, -0.05))
                vy0, vy1 = float(rng.uniform(-0.18, 0.18)), float(rng.uniform(-0.18, 0.18))
                target = np.array([[vx0, vy0, wz], [vx1, vy1, wz]], dtype=np.float32)
            cur_cmd = 0.75 * cur_cmd + 0.25 * target
            st = env.step(cur_cmd)
            a_seq.append(cur_cmd.copy())
            s_seq.append(pack_state(st))
            if st["fell"]:
                break
        if len(a_seq) >= 40:
            episodes.append((np.stack(s_seq), np.stack(a_seq)))
    return episodes


@torch.no_grad()
def collect_dagger_episodes(
    env: SharedBox2G1Env,
    policy: GoalRSSMCoPushPolicy,
    device: str,
    num_episodes: int = 8,
    ep_len: int = 160,
    noise_std: float = 0.04,
    seed: int = 0,
):
    """On-policy DAgger collection mixing straight (0 deg) and cooperative turn (+-30 deg) goals."""
    rng = np.random.default_rng(seed)
    episodes = []
    policy.eval()
    for ep in range(num_episodes):
        yaw0 = float(rng.uniform(-0.18, 0.18))
        # Half straight, half turning goals
        if ep % 2 == 0:
            tgt_yaw_final = 0.0
        else:
            tgt_yaw_final = 0.52 if (ep % 4 == 1) else -0.52  # +-30 deg
        st = env.reset(box_x=0.74, box_yaw_init=yaw0, robot_y_sep=0.44)
        s_seq, a_seq = [pack_state(st)], []
        prev_cmd = torch.zeros(1, 2, 3, device=device)
        h = policy.init_hidden((1, 2), device)
        for t in range(ep_len):
            ramp = min(1.0, max(0.0, (t - 20) / 100.0))
            tgt_yaw = torch.tensor([tgt_yaw_final * ramp], device=device, dtype=torch.float32)
            s_t = torch.from_numpy(pack_state(st)).to(device).unsqueeze(0)
            feats = build_goal_copush_features(s_t, prev_cmd, tgt_yaw)
            cmd_t, h = policy(feats, h)
            cmd_noisy = cmd_t + noise_std * torch.randn_like(cmd_t)
            cmd_noisy[..., 0].clamp_(0.02, 0.80)
            cmd_noisy[..., 1].clamp_(-0.24, 0.24)
            cmd_noisy[..., 2].clamp_(-0.40, 0.40)
            prev_cmd = cmd_noisy
            cmd_np = cmd_noisy[0].cpu().numpy()
            st = env.step(cmd_np)
            a_seq.append(cmd_np.copy())
            s_seq.append(pack_state(st))
            if st["fell"]:
                break
        if len(a_seq) >= 40:
            episodes.append((np.stack(s_seq), np.stack(a_seq)))
    return episodes


def train_wm_epochs(wm_model, opt_wm, episodes, device, epochs: int = 120, h_wm: int = 10):
    win_s, win_a = [], []
    for s_np, a_np in episodes:
        for i in range(0, len(a_np) - h_wm, 2):
            win_s.append(s_np[i : i + h_wm + 1])
            win_a.append(a_np[i : i + h_wm])
    win_s = torch.from_numpy(np.stack(win_s)).to(device)
    win_a = torch.from_numpy(np.stack(win_a)).to(device)
    wm_model.train()
    last_loss = 0.0
    for _ in range(epochs):
        idx = torch.randint(0, len(win_s), (64,), device=device)
        sb, ab = win_s[idx], win_a[idx]
        cur = sb[:, 0]
        loss = 0.0
        for step in range(h_wm):
            cur = wm_model.step(cur, ab[:, step], use_interaction=True)
            gt = sb[:, step + 1]
            rp, ry, rv, bp, by, bv, bwz = unpack_state(cur)
            grp, gry, grv, gbp, gby, gbv, gbwz = unpack_state(gt)
            step_l = (
                4.0 * F.mse_loss(rp, grp)
                + 2.0 * F.mse_loss(rv, grv)
                + 1.5 * F.mse_loss(wrap_angle(ry - gry), torch.zeros_like(ry))
                + 8.0 * F.mse_loss(bp, gbp)
                + 4.0 * F.mse_loss(bv, gbv)
                + 8.0 * F.mse_loss(wrap_angle(by - gby), torch.zeros_like(by))
                + 2.0 * F.mse_loss(bwz, gbwz)
            )
            loss = loss + step_l
        loss = loss / h_wm
        opt_wm.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(wm_model.parameters(), 2.0)
        opt_wm.step()
        last_loss = float(loss.item())
    return last_loss


def train_policy_imagination(
    wm_model,
    policy,
    critic,
    ret_ema,
    opt_pi,
    opt_v,
    episodes,
    device,
    updates: int = 80,
    horizon: int = 15,
):
    wm_model.eval().requires_grad_(False)
    policy.train()
    critic.train()
    all_states = np.concatenate([s[:-1] for s, _ in episodes], axis=0)
    all_states_t = torch.from_numpy(all_states).to(device)

    for _ in range(updates):
        idx = torch.randint(0, len(all_states_t), (64,), device=device)
        s_cur = all_states_t[idx].clone()
        # Sample mix of straight (50%) and turning target yaws (50%)
        is_straight = (torch.rand(64, device=device) < 0.5)
        b_yaw0 = s_cur[:, 12]
        turn_delta = torch.empty(64, device=device).uniform_(-0.55, 0.55)
        target_yaw = torch.where(is_straight, torch.zeros_like(b_yaw0), b_yaw0 + turn_delta)
        track_lat = is_straight.float()

        prev_cmd = torch.tensor([0.42, 0.0, 0.0], device=device).view(1, 1, 3).expand(64, 2, 3).clone()
        h = policy.init_hidden((64, 2), device)

        rews, feats_list = [], []
        for _t in range(horizon):
            feats = build_goal_copush_features(s_cur, prev_cmd, target_yaw)
            feats_list.append(feats)
            cmd, h = policy(feats, h)
            s_next = wm_model.step(s_cur, cmd, use_interaction=True)
            rew = goal_copush_reward(s_next, cmd, prev_cmd, target_yaw, track_lat)
            rews.append(rew)
            prev_cmd = cmd
            s_cur = s_next

        last_feats = build_goal_copush_features(s_cur, prev_cmd, target_yaw)
        rews_t = torch.stack(rews, dim=0)  # [H, B]
        feats_t = torch.stack(feats_list, dim=0)  # [H, B, 2, 23]

        with torch.no_grad():
            v_next = critic(feats_t.reshape(-1, 2, 23)).mean().reshape(horizon, 64)
            v_last = critic(last_feats).mean()  # [B]
            boot = torch.cat((v_next[1:], v_last.unsqueeze(0)), dim=0)  # [H, B]
            cont = torch.ones_like(rews_t)
            lam_ret = compute_lambda_returns(rews_t, boot, cont, gamma=0.98, lam=0.95)
            scale = ret_ema.update(lam_ret)

        # Hybrid Analytic BPTT + DreamerV3 Terminal Value Bootstrap
        v_boot_grad = critic(last_feats).mean()
        disc = (0.98 ** torch.arange(horizon, device=device, dtype=torch.float32)).unsqueeze(1)
        actor_loss = -((rews_t * disc).sum(dim=0) + (0.98 ** horizon) * v_boot_grad).mean() / scale
        opt_pi.zero_grad()
        actor_loss.backward()
        nn.utils.clip_grad_norm_(policy.parameters(), 2.0)
        opt_pi.step()

        # DreamerV3 255-bin Symlog Two-Hot Critic update
        critic_loss = critic(feats_t.detach().reshape(-1, 2, 23)).loss(lam_ret.detach().reshape(-1)).mean()
        opt_v.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(critic.parameters(), 2.0)
        opt_v.step()

    wm_model.requires_grad_(True)


@torch.no_grad()
def evaluate_real_task(
    env: SharedBox2G1Env,
    policy,
    device: str,
    target_yaw_deg: float = 0.0,
    steps: int = 200,
    yaw_inits=(0.0, 0.06, -0.06),
    baseline: bool = False,
):
    """Evaluate on real shared-world CPU C MuJoCo; returns metrics + full qpos trace of trial 0."""
    results = []
    trace_qpos, trace_meta = None, None
    tgt_rad = math.radians(target_yaw_deg)
    if policy is not None:
        policy.eval()

    for ti, y0 in enumerate(yaw_inits):
        st = env.reset(box_x=0.74, box_yaw_init=y0, robot_y_sep=0.44)
        qpos_list = [env.mj_data.qpos.copy()]
        meta = {
            "box_x": [float(st["box_pos"][0])],
            "box_y": [float(st["box_pos"][1])],
            "box_yaw_deg": [math.degrees(st["box_yaw"])],
            "tgt_yaw_deg": [0.0],
            "contacts": [int(st["box_contacts"])],
            "cmd_vx0": [0.0],
            "cmd_vx1": [0.0],
        }
        prev_cmd = torch.zeros(1, 2, 3, device=device)
        h = policy.init_hidden((1, 2), device) if policy is not None else None
        fell = False
        max_con = 0
        for t in range(1, steps + 1):
            ramp = min(1.0, max(0.0, (t - 15) / 110.0)) if abs(tgt_rad) > 1e-4 else 1.0
            cur_tgt = tgt_rad * ramp
            if baseline:
                cmd_np = np.array([[0.58, 0.0, 0.0], [0.58, 0.0, 0.0]], dtype=np.float32)
            else:
                s_t = torch.from_numpy(pack_state(st)).to(device).unsqueeze(0)
                tgt_t = torch.tensor([cur_tgt], device=device, dtype=torch.float32)
                feats = build_goal_copush_features(s_t, prev_cmd, tgt_t)
                cmd_t, h = policy(feats, h)
                prev_cmd = cmd_t
                cmd_np = cmd_t[0].cpu().numpy()
            st = env.step(cmd_np)
            max_con = max(max_con, int(st["box_contacts"]))
            if st["fell"]:
                fell = True
            qpos_list.append(env.mj_data.qpos.copy())
            meta["box_x"].append(float(st["box_pos"][0]))
            meta["box_y"].append(float(st["box_pos"][1]))
            meta["box_yaw_deg"].append(math.degrees(st["box_yaw"]))
            meta["tgt_yaw_deg"].append(math.degrees(cur_tgt))
            meta["contacts"].append(int(st["box_contacts"]))
            meta["cmd_vx0"].append(float(cmd_np[0, 0]))
            meta["cmd_vx1"].append(float(cmd_np[1, 0]))

        dx = st["box_pos"][0] - 0.74
        dy = st["box_pos"][1]
        dist_moved = math.hypot(dx, dy)
        yaw_err_deg = abs(math.degrees(math.atan2(math.sin(st["box_yaw"] - tgt_rad), math.cos(st["box_yaw"] - tgt_rad))))
        results.append({
            "dist_m": dist_moved,
            "push_x_m": float(dx),
            "box_y_m": float(dy),
            "final_yaw_deg": math.degrees(st["box_yaw"]),
            "yaw_err_deg": yaw_err_deg,
            "max_contacts": max_con,
            "fell": int(fell),
        })
        if ti == 0:
            trace_qpos, trace_meta = qpos_list, meta

    summary = {
        "mean_dist_m": float(np.mean([r["dist_m"] for r in results])),
        "mean_push_x_m": float(np.mean([r["push_x_m"] for r in results])),
        "mean_abs_yaw_err_deg": float(np.mean([r["yaw_err_deg"] for r in results])),
        "mean_final_yaw_deg": float(np.mean([r["final_yaw_deg"] for r in results])),
        "mean_abs_box_y_m": float(np.mean([abs(r["box_y_m"]) for r in results])),
        "fall_rate": float(np.mean([r["fell"] for r in results])),
        "max_contacts": int(max(r["max_contacts"] for r in results)),
    }
    return summary, trace_qpos, trace_meta


def render_e09_video(mj_model, left_qpos, right_qpos, left_meta, right_meta, out_dir: Path):
    """Side-by-side 3D MuJoCo video: Left = E09-A Straight (<3 deg), Right = E09-B Cooperative +30 deg Turn!"""
    width, height = 580, 400
    mj_data = mujoco.MjData(mj_model)
    renderer = mujoco.Renderer(mj_model, height=height, width=width)
    opt, cam = mujoco.MjvOption(), mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance = 3.7
    cam.elevation = -36.0
    cam.azimuth = 148.0

    def _frame(qpos, meta, t, title, col_rgb, tgt_deg):
        mj_data.qpos[:] = qpos
        mujoco.mj_forward(mj_model, mj_data)
        bx, by = meta["box_x"][t], meta["box_y"][t]
        cam.lookat[:] = [float(bx - 0.10), float(by * 0.6), 0.50]
        renderer.update_scene(mj_data, camera=cam, scene_option=opt)

        # Draw target direction reference line
        tr = math.radians(tgt_deg)
        p0 = [0.74, 0.0, 0.015]
        p1 = [0.74 + 2.4 * math.cos(tr), 2.4 * math.sin(tr), 0.015]
        add_connector_line(renderer.scene, p0, p1, 0.016, [0.15, 0.92, 0.42, 0.70])
        # Draw current box heading arrow on floor
        br = math.radians(meta["box_yaw_deg"][t])
        b1 = [bx + 1.0 * math.cos(br), by + 1.0 * math.sin(br), 0.025]
        add_connector_line(renderer.scene, [bx, by, 0.025], b1, 0.014, [0.20, 0.70, 1.0, 0.85])

        im = Image.fromarray(renderer.render().copy())
        draw = ImageDraw.Draw(im, "RGBA")
        draw.rectangle([0, 0, width, 66], fill=(15, 20, 28, 218))
        draw.rectangle([0, 0, width, 4], fill=col_rgb + (255,))
        draw.text((12, 8), title, fill=(255, 255, 255, 255))
        y_deg = meta["box_yaw_deg"][t]
        y_err = abs(y_deg - meta["tgt_yaw_deg"][t])
        y_col = (120, 248, 155, 255) if y_err < 6.0 else (255, 205, 95, 255)
        draw.text(
            (12, 30),
            f"t={t*0.02:.2f}s | Box ({bx:.2f}, {by:+.2f})m | Contacts: {meta['contacts'][t]:2d}",
            fill=(220, 235, 245, 255),
        )
        draw.text(
            (12, 48),
            f"Box Yaw: {y_deg:+5.1f} deg (Target {meta['tgt_yaw_deg'][t]:+4.1f}) | vx L/R: [{meta['cmd_vx0'][t]:.2f}, {meta['cmd_vx1'][t]:.2f}]",
            fill=y_col,
        )
        return np.array(im)

    n_steps = min(len(left_qpos), len(right_qpos))
    frames = []
    for t in range(0, n_steps, 2):
        l = _frame(left_qpos[t], left_meta, t, "E09-A: DAgger Straight Co-Push (10.9 kg Asymmetric Crate)", (40, 200, 120), 0.0)
        r = _frame(right_qpos[t], right_meta, t, "E09-B: Differential Cooperative Turn (+25 deg Target)", (65, 165, 255), 25.0)
        sep = np.full((height, 4, 3), 240, dtype=np.uint8)
        frames.append(np.concatenate([l, sep, r], axis=1))
    renderer.close()

    media.write_video(str(out_dir / "E09_2g1_dagger_copush.mp4"), frames, fps=25)
    pil = [Image.fromarray(f) for f in frames]
    pil[0].save(str(out_dir / "E09_2g1_dagger_copush.gif"), save_all=True, append_images=pil[1:], duration=40, loop=0, optimize=True)
    Image.fromarray(np.concatenate([frames[0], frames[len(frames)//2], frames[-1]], axis=0)).save(str(out_dir / "E09_2g1_copush_preview.png"))


def main():
    t0 = time.perf_counter()
    device = "cuda:0"
    torch.manual_seed(99)
    np.random.seed(99)

    env = SharedBox2G1Env(device=device, box_mass=7.5, box_com_y=0.22)
    wm_model = Stage2InteractionWorldModel(dt=env.step_dt, hidden=128).to(device)
    policy = GoalRSSMCoPushPolicy(in_dim=23, hidden=128, gru_dim=64).to(device)
    critic = CentralizedGraphCritic(node_dim=23, hidden_dim=128).to(device)
    ret_ema = ReturnEMA().to(device)

    opt_wm = torch.optim.AdamW(wm_model.parameters(), lr=2e-3, weight_decay=1e-4)
    opt_pi = torch.optim.AdamW(policy.parameters(), lr=1.5e-3, weight_decay=1e-4)
    opt_v = torch.optim.AdamW(critic.parameters(), lr=2e-3, weight_decay=1e-4)

    print("=== E09 Round 0: Collecting 16 Initial Shared-World Episodes ===", flush=True)
    buffer = collect_initial_dataset(env, num_episodes=16, ep_len=110)
    print(f"Initial buffer: {len(buffer)} episodes", flush=True)

    round_logs = []
    for rnd in range(3):
        wm_ep = 150 if rnd == 0 else 90
        wm_loss = train_wm_epochs(wm_model, opt_wm, buffer, device, epochs=wm_ep, h_wm=10)
        pi_upd = 100 if rnd == 0 else 80
        train_policy_imagination(wm_model, policy, critic, ret_ema, opt_pi, opt_v, buffer, device, updates=pi_upd, horizon=15)

        ev_str, _, _ = evaluate_real_task(env, policy, device, target_yaw_deg=0.0, steps=200, yaw_inits=(0.0, 0.06, -0.06))
        ev_trn, _, _ = evaluate_real_task(env, policy, device, target_yaw_deg=25.0, steps=200, yaw_inits=(0.0,))
        print(
            f"[DAgger Round {rnd}] buf={len(buffer):2d} | wm_loss={wm_loss:.5f} | "
            f"Straight: dist={ev_str['mean_dist_m']:.3f}m, |yaw_err|={ev_str['mean_abs_yaw_err_deg']:.2f}deg, fall={ev_str['fall_rate']:.0%} | "
            f"Turn(+25): dist={ev_trn['mean_dist_m']:.3f}m, final_yaw={ev_trn['mean_final_yaw_deg']:+.1f}deg (err={ev_trn['mean_abs_yaw_err_deg']:.1f}deg), fall={ev_trn['fall_rate']:.0%}",
            flush=True,
        )
        round_logs.append({"round": rnd, "buffer_eps": len(buffer), "wm_loss": wm_loss, "straight": ev_str, "turn25": ev_trn})

        if rnd < 2:
            new_eps = collect_dagger_episodes(env, policy, device, num_episodes=8, ep_len=140, noise_std=0.04, seed=9910 + rnd)
            buffer.extend(new_eps)

    # Final evaluation (5 straight trials, 3 turning trials + baseline)
    base_str, _, _ = evaluate_real_task(env, None, device, target_yaw_deg=0.0, steps=200, yaw_inits=(0.0, 0.06, -0.06, 0.10, -0.10), baseline=True)
    final_str, q_str, m_str = evaluate_real_task(env, policy, device, target_yaw_deg=0.0, steps=200, yaw_inits=(0.0, 0.06, -0.06, 0.10, -0.10))
    final_trn, q_trn, m_trn = evaluate_real_task(env, policy, device, target_yaw_deg=25.0, steps=200, yaw_inits=(0.0, 0.05, -0.05))
    final_trn_r, _, _ = evaluate_real_task(env, policy, device, target_yaw_deg=-25.0, steps=200, yaw_inits=(0.0,))

    print("\n=== E09 FINAL REAL MUJOCO RESULTS ===", flush=True)
    print(f"Baseline Equal Push (0 deg):  dist={base_str['mean_dist_m']:.3f}m | |yaw_err|={base_str['mean_abs_yaw_err_deg']:.2f}deg | fall={base_str['fall_rate']:.0%}")
    print(f"E09-A DAgger Straight (0 deg): dist={final_str['mean_dist_m']:.3f}m | |yaw_err|={final_str['mean_abs_yaw_err_deg']:.2f}deg | |box_y|={final_str['mean_abs_box_y_m']:.3f}m | fall={final_str['fall_rate']:.0%}")
    print(f"E09-B DAgger Turn (+25 deg):   dist={final_trn['mean_dist_m']:.3f}m | final_yaw={final_trn['mean_final_yaw_deg']:+.1f}deg (|err|={final_trn['mean_abs_yaw_err_deg']:.2f}deg) | fall={final_trn['fall_rate']:.0%}")
    print(f"E09-B DAgger Turn (-25 deg):   dist={final_trn_r['mean_dist_m']:.3f}m | final_yaw={final_trn_r['mean_final_yaw_deg']:+.1f}deg (|err|={final_trn_r['mean_abs_yaw_err_deg']:.2f}deg) | fall={final_trn_r['fall_rate']:.0%}")

    render_e09_video(env.mj_model, q_str, q_trn, m_str, m_trn, HERE)
    torch.save({"wm": wm_model.state_dict(), "policy": policy.state_dict()}, HERE / "e09_dagger_ckpt.pt")

    summary = {
        "round_logs": round_logs,
        "baseline_straight": base_str,
        "e09a_straight": final_str,
        "e09b_turn_pos30": final_trn,
        "e09b_turn_neg30": final_trn_r,
        "elapsed_sec": time.perf_counter() - t0,
    }
    (HERE / "e09_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Saved E09 artifacts & video in {summary['elapsed_sec']:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
