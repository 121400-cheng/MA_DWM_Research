"""E08 (Route 4 / Stage 2): Shared-World Physical Interaction World Model & Co-Pushing Control.

Completes the Stage 1 vs Stage 2 research arc:
1. Collects genuine shared-world MuJoCo contact trajectories of 2 Unitree G1 humanoids
   physically co-pushing an asymmetric heavy crate (ballast on +y side).
2. Trains Stage 2 Interaction World Model = Frozen Single-Agent Prior + Zero-Initialized
   Graph Interaction Residual (g_phi) + Coupled Box Dynamics (h_omega).
3. Quantitatively compares Stage 1 (no physical interaction) vs Stage 2 (learned interaction
   residual) on held-out 1/5/10/15-step multi-step physical rollout prediction.
4. Trains an interaction-aware co-pushing policy via Analytic BPTT (H=15) through Stage 2 WM
   + DreamerV3 Two-Hot Symlog Centralized Critic.
5. Evaluates on real shared-world MuJoCo (200 steps = 4.0s) and renders side-by-side 3D video!
"""

import copy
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
sys.path.insert(0, str(HERE))

from dreamerv3_core import CentralizedGraphCritic, ReturnEMA, compute_lambda_returns
from render_e04_mujoco import add_connector_line
from shared_box_env import SharedBox2G1Env


def pack_state(st: dict) -> np.ndarray:
    """Pack compact 18-dim shared-world state:
    robot0: [x, y, yaw, vx, vy] (5)
    robot1: [x, y, yaw, vx, vy] (5)
    box:    [bx, by, byaw, bvx, bvy, bwz] (6)
    contacts_flag: [contact_norm, 0] -> keep clean 16-dim physical state!
    """
    r0 = [st["robot_pos"][0, 0], st["robot_pos"][0, 1], st["robot_yaw"][0], st["robot_vel"][0, 0], st["robot_vel"][0, 1]]
    r1 = [st["robot_pos"][1, 0], st["robot_pos"][1, 1], st["robot_yaw"][1], st["robot_vel"][1, 0], st["robot_vel"][1, 1]]
    bx = [st["box_pos"][0], st["box_pos"][1], st["box_yaw"], st["box_vel"][0], st["box_vel"][1], st["box_angvel"][2]]
    return np.array(r0 + r1 + bx, dtype=np.float32)


def unpack_state(s: torch.Tensor):
    """s: [..., 16] -> r_pos [...,2,2], r_yaw [...,2], r_vel [...,2,2], b_pos [...,2], b_yaw [...], b_vel [...,2], b_wz [...]"""
    r0, r1, b = s[..., 0:5], s[..., 5:10], s[..., 10:16]
    r_pos = torch.stack((r0[..., 0:2], r1[..., 0:2]), dim=-2)
    r_yaw = torch.stack((r0[..., 2], r1[..., 2]), dim=-1)
    r_vel = torch.stack((r0[..., 3:5], r1[..., 3:5]), dim=-2)
    return r_pos, r_yaw, r_vel, b[..., 0:2], b[..., 2], b[..., 3:5], b[..., 5]


def build_interaction_features(s: torch.Tensor, cmd: torch.Tensor):
    """Build per-robot relative-to-box & teammate features [..., 2, 16]."""
    r_pos, r_yaw, r_vel, b_pos, b_yaw, b_vel, b_wz = unpack_state(s)
    # Relative vector from box center to each robot in box's local frame (captures lever arm r_i!)
    rel_w = r_pos - b_pos.unsqueeze(-2)  # [..., 2, 2]
    c, sn = torch.cos(b_yaw).unsqueeze(-1), torch.sin(b_yaw).unsqueeze(-1)
    rel_bx = c * rel_w[..., 0] + sn * rel_w[..., 1]
    rel_by = -sn * rel_w[..., 0] + c * rel_w[..., 1]
    rel_b = torch.stack((rel_bx, rel_by), dim=-1)  # [..., 2, 2]

    # Teammate relative position & velocity
    mate_pos = torch.flip(r_pos, dims=[-2]) - r_pos
    mate_vel = torch.flip(r_vel, dims=[-2]) - r_vel

    b_vel_exp = b_vel.unsqueeze(-2).expand_as(r_vel)
    b_yaw_exp = torch.stack((torch.cos(b_yaw), torch.sin(b_yaw), b_wz), dim=-1).unsqueeze(-2).expand(*r_pos.shape[:-1], 3)
    r_yaw_feat = torch.stack((torch.cos(r_yaw), torch.sin(r_yaw)), dim=-1)

    # Per-robot feature: rel_b(2) + r_vel(2) + r_yaw(2) + cmd(3) + mate_pos(2) + mate_vel(2) + b_vel(2) + b_yaw_wz(3) = 18 dims
    return torch.cat((rel_b, r_vel, r_yaw_feat, cmd, mate_pos, mate_vel, b_vel_exp, b_yaw_exp), dim=-1)


class Stage2InteractionWorldModel(nn.Module):
    """Stage 2 World Model = Frozen Single-Agent Prior + Zero-Init Interaction Residual g_phi + Box Dynamics h_omega.

    When interaction_enabled=False, reduces exactly to Stage 1 (independent single-agent velocity prior,
    zero robot-box contact coupling!).
    """

    def __init__(self, dt: float = 0.02, hidden: int = 128):
        super().__init__()
        self.dt = dt
        # Zero-initialized robot interaction residual g_phi: predicts delta_vel [2] & delta_yaw_rate [1]
        self.robot_residual = nn.Sequential(
            nn.Linear(18, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, 3),
        )
        nn.init.zeros_(self.robot_residual[-1].weight)
        nn.init.zeros_(self.robot_residual[-1].bias)

        # Coupled box dynamics h_omega: encodes each robot's push contribution & sums (permutation-invariant)
        self.push_encoder = nn.Sequential(
            nn.Linear(18, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.box_head = nn.Sequential(
            nn.Linear(hidden + 5, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, 3),  # delta [bvx, bvy, bwz]
        )
        nn.init.zeros_(self.box_head[-1].weight)
        nn.init.zeros_(self.box_head[-1].bias)

    def step(self, s: torch.Tensor, cmd: torch.Tensor, use_interaction: bool = True) -> torch.Tensor:
        r_pos, r_yaw, r_vel, b_pos, b_yaw, b_vel, b_wz = unpack_state(s)
        # Stage 1 Single-Agent Velocity Prior (first-order tracking of heading-frame cmd, no box awareness)
        c, sn = torch.cos(r_yaw), torch.sin(r_yaw)
        cmd_vx_w = c * cmd[..., 0] - sn * cmd[..., 1]
        cmd_vy_w = sn * cmd[..., 0] + c * cmd[..., 1]
        cmd_vel_w = torch.stack((cmd_vx_w, cmd_vy_w), dim=-1)
        alpha = 0.18
        prior_r_vel = (1.0 - alpha) * r_vel + alpha * cmd_vel_w
        prior_r_yaw = r_yaw + self.dt * cmd[..., 2]

        if use_interaction:
            feats = build_interaction_features(s, cmd)  # [..., 2, 18]
            res = self.robot_residual(feats)  # [..., 2, 3]
            nxt_r_vel = prior_r_vel + res[..., 0:2]
            nxt_r_yaw = prior_r_yaw + self.dt * res[..., 2]

            # Permutation-invariant sum of per-robot push embeddings -> box acceleration
            push_agg = self.push_encoder(feats).sum(dim=-2)  # [..., hidden]
            box_self = torch.stack((torch.cos(b_yaw), torch.sin(b_yaw), b_vel[..., 0], b_vel[..., 1], b_wz), dim=-1)
            box_delta = self.box_head(torch.cat((push_agg, box_self), dim=-1))
            nxt_b_vel = 0.90 * b_vel + box_delta[..., 0:2]
            nxt_b_wz = 0.88 * b_wz + box_delta[..., 2]
        else:
            # Stage 1 baseline: independent robots (no box resistance), uncoupled damped box
            nxt_r_vel = prior_r_vel
            nxt_r_yaw = prior_r_yaw
            nxt_b_vel = 0.92 * b_vel
            nxt_b_wz = 0.92 * b_wz

        nxt_r_pos = r_pos + self.dt * nxt_r_vel
        nxt_b_pos = b_pos + self.dt * nxt_b_vel
        nxt_b_yaw = b_yaw + self.dt * nxt_b_wz

        r0 = torch.cat((nxt_r_pos[..., 0, :], nxt_r_yaw[..., 0:1], nxt_r_vel[..., 0, :]), dim=-1)
        r1 = torch.cat((nxt_r_pos[..., 1, :], nxt_r_yaw[..., 1:2], nxt_r_vel[..., 1, :]), dim=-1)
        bx = torch.cat((nxt_b_pos, nxt_b_yaw.unsqueeze(-1), nxt_b_vel, nxt_b_wz.unsqueeze(-1)), dim=-1)
        return torch.cat((r0, r1, bx), dim=-1)


class CoPushPolicy(nn.Module):
    """Decentralized per-robot co-pushing policy outputting 3D velocity command [vx, vy, wz]."""

    def __init__(self, in_dim: int = 18, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, 3),
        )
        nn.init.uniform_(self.net[-1].weight, -1e-3, 1e-3)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        raw = torch.tanh(self.net(feats))
        # Safe controlled co-pushing bounds: vx in [0.20, 0.78] m/s, vy in [-0.20, 0.20], wz in [-0.25, 0.25]
        vx = 0.49 + 0.29 * raw[..., 0]
        vy = 0.20 * raw[..., 1]
        wz = 0.25 * raw[..., 2]
        return torch.stack((vx, vy, wz), dim=-1)


def copush_step_reward(s_next: torch.Tensor, cmd: torch.Tensor, prev_cmd: torch.Tensor):
    """Differentiable co-pushing objective: push box straight forward (+x) with zero yaw & lateral drift."""
    r_pos, r_yaw, r_vel, b_pos, b_yaw, b_vel, b_wz = unpack_state(s_next)
    fwd_reward = 5.0 * b_vel[..., 0]
    yaw_cost = 25.0 * b_yaw.square() + 3.0 * b_wz.square() + 10.0 * b_pos[..., 1].square()
    # Keep both robots stationed behind left/right halves of the 0.84m-deep crate (rel_x ~ -0.56, rel_y ~ +-0.44)
    ideal_y = torch.tensor([-0.44, 0.44], device=s_next.device, dtype=s_next.dtype)
    rel_x = r_pos[..., 0] - (b_pos[..., 0:1] - 0.56)
    rel_y = r_pos[..., 1] - (b_pos[..., 1:2] + ideal_y)
    station_cost = 3.0 * (rel_x.square() + rel_y.square()).mean(-1)
    heading_cost = 1.5 * r_yaw.square().mean(-1)
    smooth_cost = 0.20 * (cmd - prev_cmd).square().mean(dim=(-1, -2))
    return fwd_reward - (yaw_cost + station_cost + heading_cost + smooth_cost)


def collect_shared_world_dataset(env: SharedBox2G1Env, num_episodes: int = 24, ep_len: int = 120):
    """Collect genuine shared-world MuJoCo trajectories covering symmetric & asymmetric pushing."""
    rng = np.random.default_rng(8801)
    episodes = []
    for ep in range(num_episodes):
        yaw0 = float(rng.uniform(-0.18, 0.18))
        st = env.reset(box_x=0.74, box_yaw_init=yaw0, robot_y_sep=0.44)
        s_seq, a_seq = [pack_state(st)], []
        cur_cmd = np.array([[0.55, 0.0, 0.0], [0.55, 0.0, 0.0]], dtype=np.float32)
        for t in range(ep_len):
            if t % 20 == 0:
                vx0 = float(rng.uniform(0.22, 0.78))
                vx1 = float(rng.uniform(0.22, 0.78))
                vy0 = float(rng.uniform(-0.15, 0.15))
                vy1 = float(rng.uniform(-0.15, 0.15))
                target = np.array([[vx0, vy0, 0.0], [vx1, vy1, 0.0]], dtype=np.float32)
            cur_cmd = 0.75 * cur_cmd + 0.25 * target
            st = env.step(cur_cmd)
            a_seq.append(cur_cmd.copy())
            s_seq.append(pack_state(st))
            if st["fell"]:
                break
        if len(a_seq) >= 40:
            episodes.append((np.stack(s_seq), np.stack(a_seq)))
    return episodes


def eval_wm_multistep(wm_model, episodes, device, horizons=(1, 5, 10, 15)):
    """Compare Stage 1 (no interaction) vs Stage 2 (learned interaction) multi-step rollout error."""
    results = {}
    for label, use_int in (("Stage1_Independent", False), ("Stage2_InteractionWM", True)):
        errs = {h: {"robot_pos_m": [], "robot_vel_ms": [], "box_pos_m": [], "box_yaw_deg": []} for h in horizons}
        max_h = max(horizons)
        with torch.no_grad():
            for s_np, a_np in episodes:
                s_t = torch.from_numpy(s_np).to(device)
                a_t = torch.from_numpy(a_np).to(device)
                # Evaluate from multiple starting windows per episode
                for t0 in range(15, len(a_t) - max_h, 10):
                    cur = s_t[t0 : t0 + 1]
                    for step in range(1, max_h + 1):
                        cur = wm_model.step(cur, a_t[t0 + step - 1 : t0 + step], use_interaction=use_int)
                        if step in errs:
                            gt = s_t[t0 + step : t0 + step + 1]
                            rp, _, rv, bp, by, _, _ = unpack_state(cur)
                            grp, _, grv, gbp, gby, _, _ = unpack_state(gt)
                            errs[step]["robot_pos_m"].append(float((rp - grp).norm(dim=-1).mean()))
                            errs[step]["robot_vel_ms"].append(float((rv - grv).norm(dim=-1).mean()))
                            errs[step]["box_pos_m"].append(float((bp - gbp).norm(dim=-1).mean()))
                            errs[step]["box_yaw_deg"].append(float(math.degrees((by - gby).abs().mean().item())))
        results[label] = {
            str(h): {k: float(np.mean(v)) for k, v in d.items()} for h, d in errs.items()
        }
    return results


def render_copush_video(mj_model, base_qpos, s2_qpos, base_meta, s2_meta, out_dir: Path):
    width, height = 580, 400
    mj_data = mujoco.MjData(mj_model)
    renderer = mujoco.Renderer(mj_model, height=height, width=width)
    opt, pert, cam = mujoco.MjvOption(), mujoco.MjvPerturb(), mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance = 3.5
    cam.elevation = -34.0
    cam.azimuth = 148.0

    def _frame(qpos, meta, t, title, col_rgb):
        mj_data.qpos[:] = qpos
        mujoco.mj_forward(mj_model, mj_data)
        bx, by = meta["box_x"][t], meta["box_y"][t]
        cam.lookat[:] = [float(bx - 0.15), float(by * 0.5), 0.55]
        renderer.update_scene(mj_data, camera=cam, scene_option=opt)

        # Draw green straight target lane rails along y = +-0.85m
        for sy in (-0.85, 0.85):
            add_connector_line(renderer.scene, [0.0, sy, 0.015], [3.2, sy, 0.015], 0.014, [0.15, 0.88, 0.35, 0.55])
        # Centerline
        add_connector_line(renderer.scene, [0.0, 0.0, 0.012], [3.2, 0.0, 0.012], 0.008, [0.25, 0.85, 0.95, 0.45])

        im = Image.fromarray(renderer.render().copy())
        draw = ImageDraw.Draw(im, "RGBA")
        draw.rectangle([0, 0, width, 64], fill=(15, 20, 28, 215))
        draw.rectangle([0, 0, width, 4], fill=col_rgb + (255,))
        draw.text((12, 8), title, fill=(255, 255, 255, 255))
        yaw_deg = meta["box_yaw_deg"][t]
        y_col = (255, 105, 95, 255) if abs(yaw_deg) > 6.0 else (120, 245, 155, 255)
        draw.text(
            (12, 30),
            f"t={t*0.02:.2f}s | Box X: {bx:.2f}m | Box Y: {by:+.2f}m | Contacts: {meta['contacts'][t]:2d}",
            fill=(220, 235, 245, 255),
        )
        draw.text((12, 46), f"Box Yaw: {yaw_deg:+5.1f} deg   |   Cmd vx L/R: [{meta['cmd_vx0'][t]:.2f}, {meta['cmd_vx1'][t]:.2f}] m/s", fill=y_col)
        return np.array(im)

    frames = []
    for t in range(0, len(base_qpos), 2):  # 25 fps, 100 frames = 4.0s
        l = _frame(base_qpos[t], base_meta, t, "Baseline: Equal Push (Asymmetric Crate Spins!)", (220, 80, 70))
        r = _frame(s2_qpos[t], s2_meta, t, "Stage 2 Interaction WM + DreamerV3 Co-Push", (40, 200, 120))
        sep = np.full((height, 4, 3), 240, dtype=np.uint8)
        frames.append(np.concatenate([l, sep, r], axis=1))
    renderer.close()

    media.write_video(str(out_dir / "E08_2g1_shared_box_pushing.mp4"), frames, fps=25)
    pil = [Image.fromarray(f) for f in frames]
    pil[0].save(str(out_dir / "E08_2g1_shared_box_pushing.gif"), save_all=True, append_images=pil[1:], duration=40, loop=0, optimize=True)
    Image.fromarray(np.concatenate([frames[0], frames[len(frames)//2], frames[-1]], axis=0)).save(str(out_dir / "E08_2g1_box_preview.png"))


def main():
    t0 = time.perf_counter()
    device = "cuda:0"
    env = SharedBox2G1Env(device=device, box_mass=7.5, box_com_y=0.22)

    print("=== Step 1: Collecting 24 Shared-World 2-G1 + Box Episodes ===", flush=True)
    episodes = collect_shared_world_dataset(env, num_episodes=24, ep_len=120)
    train_eps, test_eps = episodes[:18], episodes[18:]
    print(f"Collected {len(episodes)} valid episodes (train={len(train_eps)}, test={len(test_eps)})", flush=True)

    print("=== Step 2: Training Stage 2 Interaction-Residual World Model ===", flush=True)
    wm_model = Stage2InteractionWorldModel(dt=env.step_dt, hidden=128).to(device)
    opt_wm = torch.optim.AdamW(wm_model.parameters(), lr=2e-3, weight_decay=1e-4)

    # Pre-pack training windows of length H_wm = 10 for multi-step rollout training
    h_wm = 10
    win_s, win_a = [], []
    for s_np, a_np in train_eps:
        for i in range(0, len(a_np) - h_wm, 2):
            win_s.append(s_np[i : i + h_wm + 1])
            win_a.append(a_np[i : i + h_wm])
    win_s = torch.from_numpy(np.stack(win_s)).to(device)  # [M, H+1, 16]
    win_a = torch.from_numpy(np.stack(win_a)).to(device)  # [M, H, 2, 3]

    for epoch in range(1, 201):
        idx = torch.randint(0, len(win_s), (64,), device=device)
        sb, ab = win_s[idx], win_a[idx]
        cur = sb[:, 0]
        loss = 0.0
        for step in range(h_wm):
            cur = wm_model.step(cur, ab[:, step], use_interaction=True)
            loss = loss + F.mse_loss(cur, sb[:, step + 1])
        loss = loss / h_wm
        opt_wm.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(wm_model.parameters(), 10.0)
        opt_wm.step()
        if epoch in (1, 50, 100, 200):
            print(f"  WM epoch {epoch:3d}/200: 10-step rollout MSE = {loss.item():.6f}", flush=True)

    print("=== Step 3: Held-Out Multi-Step Prediction Ablation (Stage 1 vs Stage 2) ===", flush=True)
    wm_model.eval()
    wm_eval = eval_wm_multistep(wm_model, test_eps, device, horizons=(1, 5, 10, 15))
    print(json.dumps(wm_eval, indent=2), flush=True)

    print("=== Step 4: Training Stage 2 Co-Push Policy (Analytic BPTT H=15 + DreamerV3 Critic) ===", flush=True)
    for p in wm_model.parameters():
        p.requires_grad_(False)
    policy = CoPushPolicy(in_dim=18, hidden=128).to(device)
    critic = CentralizedGraphCritic(node_dim=18, hidden_dim=128, num_bins=255).to(device)
    target_critic = copy.deepcopy(critic).eval().requires_grad_(False)
    ret_ema = ReturnEMA(decay=0.99, min_scale=1.0).to(device)

    opt_pi = torch.optim.AdamW(policy.parameters(), lr=2e-3, weight_decay=1e-4)
    opt_v = torch.optim.AdamW(critic.parameters(), lr=5e-4, weight_decay=1e-4)
    start_states = win_s[:, 0]

    for upd in range(1, 181):
        idx = torch.randint(0, len(start_states), (48,), device=device)
        cur = start_states[idx].clone()
        # Add diverse initial box yaw & robot offset augmentations in imagination
        cur[:, 12] = cur[:, 12] + torch.empty(48, device=device).uniform_(-0.22, 0.22)
        prev_cmd = torch.tensor([0.65, 0.0, 0.0], device=device).view(1, 1, 3).expand(48, 2, 3)

        rews, cfeats = [], []
        for _ in range(15):
            feats = build_interaction_features(cur, prev_cmd)
            cmd = policy(feats)
            cur = wm_model.step(cur, cmd, use_interaction=True)
            r_t = copush_step_reward(cur, cmd, prev_cmd)
            rews.append(r_t)
            cfeats.append(build_interaction_features(cur, cmd))
            prev_cmd = cmd

        rew_seq = torch.stack(rews, dim=0)
        cf_seq = torch.stack(cfeats, dim=0)
        conts = torch.ones_like(rew_seq)
        vals = target_critic(cf_seq).mean()
        lam_rets = compute_lambda_returns(rew_seq, vals, conts, gamma=0.99, lam=0.95)
        scale = ret_ema.update(lam_rets)

        opt_pi.zero_grad()
        pi_loss = -(lam_rets.mean() / scale)
        pi_loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 10.0)
        opt_pi.step()

        opt_v.zero_grad()
        v_loss = critic(cf_seq.detach()).loss(lam_rets.detach()).mean()
        v_loss.backward()
        torch.nn.utils.clip_grad_norm_(critic.parameters(), 10.0)
        opt_v.step()
        with torch.no_grad():
            for p, tp in zip(critic.parameters(), target_critic.parameters()):
                tp.lerp_(p, 0.02)

        if upd in (1, 60, 120, 180):
            print(f"  Policy upd {upd:3d}/180: imag_R={rew_seq.sum(0).mean().item():.2f}, critic_loss={v_loss.item():.3f}", flush=True)

    print("=== Step 5: Real Shared-World MuJoCo Evaluation (200 steps = 4.0s, 5 test yaws) ===", flush=True)
    policy.eval()
    test_yaws = [0.10, -0.10, 0.05, -0.05, 0.0]

    def _run_eval(use_policy: bool):
        all_m = []
        demo_qpos, demo_meta = None, None
        for idx_y, y0 in enumerate(test_yaws):
            st = env.reset(box_x=0.74, box_yaw_init=y0, robot_y_sep=0.44)
            prev_cmd = np.array([[0.55, 0.0, 0.0], [0.55, 0.0, 0.0]], dtype=np.float32)
            q_rec = []
            meta = {"box_x": [], "box_y": [], "box_yaw_deg": [], "contacts": [], "cmd_vx0": [], "cmd_vx1": []}
            yaws_abs, ys_abs, max_con = [], [], 0
            fell = False
            for _ in range(200):
                if idx_y == 0:
                    q_rec.append(env.mj_data.qpos.copy())
                if use_policy:
                    s_t = torch.from_numpy(pack_state(st)).to(device).unsqueeze(0)
                    pc_t = torch.from_numpy(prev_cmd).to(device).unsqueeze(0)
                    with torch.no_grad():
                        cmd = policy(build_interaction_features(s_t, pc_t))[0].cpu().numpy()
                else:
                    cmd = np.array([[0.55, 0.0, 0.0], [0.55, 0.0, 0.0]], dtype=np.float32)
                prev_cmd = cmd.astype(np.float32)
                st = env.step(cmd)
                fell = fell or st["fell"]
                max_con = max(max_con, st["box_contacts"])
                yaws_abs.append(abs(math.degrees(st["box_yaw"])))
                ys_abs.append(abs(st["box_pos"][1]))
                if idx_y == 0:
                    meta["box_x"].append(float(st["box_pos"][0]))
                    meta["box_y"].append(float(st["box_pos"][1]))
                    meta["box_yaw_deg"].append(float(math.degrees(st["box_yaw"])))
                    meta["contacts"].append(int(st["box_contacts"]))
                    meta["cmd_vx0"].append(float(cmd[0, 0]))
                    meta["cmd_vx1"].append(float(cmd[1, 0]))
            all_m.append({
                "box_dx_m": float(st["box_pos"][0] - 0.74),
                "mean_abs_yaw_deg": float(np.mean(yaws_abs)),
                "final_abs_yaw_deg": float(np.mean(yaws_abs[-20:])),
                "final_abs_y_drift_m": float(np.mean(ys_abs[-20:])),
                "max_box_contacts": int(max_con),
                "fell": float(fell),
            })
            if idx_y == 0:
                demo_qpos, demo_meta = q_rec, meta
        agg = {k: float(np.mean([m[k] for m in all_m])) for k in all_m[0]}
        return agg, demo_qpos, demo_meta

    base_m, base_q, base_meta = _run_eval(False)
    s2_m, s2_q, s2_meta = _run_eval(True)
    print("Baseline Co-Push:", json.dumps(base_m, indent=2), flush=True)
    print("Stage 2 Co-Push:", json.dumps(s2_m, indent=2), flush=True)

    print("=== Step 6: Rendering 4.0s Shared-World 2-G1 + Box MuJoCo Video ===", flush=True)
    render_copush_video(env.mj_model, base_q, s2_q, base_meta, s2_meta, HERE)

    torch.save({"wm": wm_model.state_dict(), "policy": policy.state_dict(), "critic": critic.state_dict()}, HERE / "e08_stage2_ckpt.pt")
    summary = {
        "wm_multistep_ablation": wm_eval,
        "copush_baseline": base_m,
        "copush_stage2": s2_m,
        "yaw_error_reduction_pct": 100.0 * (base_m["final_abs_yaw_deg"] - s2_m["final_abs_yaw_deg"]) / max(base_m["final_abs_yaw_deg"], 1e-6),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    (HERE / "e08_summary.json").write_text(json.dumps(summary, indent=2))
    with (ROOT / "reports" / "E08_stage2_summary.csv").open("w", newline="") as f:
        rows = [{"method": "baseline_equal_push"} | base_m, {"method": "stage2_interaction_wm_dreamerv3"} | s2_m]
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("=== E08 STAGE 2 COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
