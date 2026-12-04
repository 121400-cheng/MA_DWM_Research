"""E07 (Route 2): Zero-Shot Generalization Showcase using E05 M4 (SuperMimic x DreamerV3 + RSSM).

Runs TWO zero-shot stress tests (ZERO retraining — loads e05_full_rssm_ckpt.pt directly!):
  E07-A: Dynamic Formation Morphing + Narrow-Gate Passage (3 G1s, 6.0s = 300 steps)
         V-Formation (0-1.8s) -> Single-File Column through 1.2m Narrow Gate (1.8-4.2s) -> V-Formation (4.2-6.0s)
  E07-B: Zero-Shot Scalability N=3 -> N=6 (6 G1 humanoids, 5.0s = 250 steps)
         Scattered start -> 6-Robot Double-Chevron Formation, Baseline vs M4 Zero-Shot!
"""

import csv
import json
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
from render_e04_mujoco import add_connector_line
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


def formation_schedule_narrow_gate(t: int, device, dtype):
    """Smoothly morph target formation: V-Formation -> Single-File Column -> V-Formation."""
    v_form = torch.tensor([[0.0, -0.95, 0.0], [0.45, 0.0, 0.0], [0.0, 0.95, 0.0]], device=device, dtype=dtype)
    col_form = torch.tensor([[-1.00, 0.0, 0.0], [0.0, 0.0, 0.0], [1.00, 0.0, 0.0]], device=device, dtype=dtype)
    # Smooth cosine blend
    if t < 65:
        alpha = 0.0
        phase = "1/3 WIDE V-FORMATION"
    elif t < 115:
        u = (t - 65) / 50.0
        alpha = 0.5 * (1.0 - np.cos(np.pi * u))
        phase = "2/3 MORPHING -> SINGLE-FILE (NARROW GATE)"
    elif t < 200:
        alpha = 1.0
        phase = "2/3 PASSING NARROW GATE (1.2m)"
    elif t < 245:
        u = (t - 200) / 45.0
        alpha = 1.0 - 0.5 * (1.0 - np.cos(np.pi * u))
        phase = "3/3 RE-EXPANDING -> V-FORMATION"
    else:
        alpha = 0.0
        phase = "3/3 WIDE V-FORMATION RESTORED"
    pts = (1.0 - alpha) * v_form + alpha * col_form
    return pts.unsqueeze(0), phase


def chevron_6_formation(device, dtype):
    """6-G1 Double-Chevron / Wedge Formation (~1.0m minimum spacing)."""
    pts = torch.tensor(
        [
            [-0.90, -1.75, 0.0],
            [-0.45, -0.90, 0.0],
            [0.35, 0.00, 0.0],
            [-0.45, 0.90, 0.0],
            [-0.90, 1.75, 0.0],
            [-0.85, 0.00, 0.0],
        ],
        device=device,
        dtype=dtype,
    )
    return pts.unsqueeze(0)  # [1, 6, 3]


@torch.no_grad()
def run_narrow_gate_3g1(actor, rssm, device, cruise_vx=0.70, steps=300):
    env, wm, vel_actor = load_velocity_sim_and_models(3, device=device, seed=53021)
    try:
        rep_mod = wm.representation
        graph = GraphInteractionModel(rep_mod.num_bodies, sigma=2.0).to(device)
        mj_model = env.unwrapped.sim.mj_model

        def _rollout(use_m4: bool):
            stream = wp.stream_from_torch(torch.cuda.current_stream())
            with wp.ScopedStream(stream):
                obs, history, _, ctx_flat = reset_upright_walking(env, wm, vel_actor, 1, 3, seed=97001, cruise_vx=cruise_vx)
                init_form, _ = formation_schedule_narrow_gate(0, device, torch.float32)
                aux0_l = rep_mod.extract_aux_state(obs["full_state"]).reshape(1, 3, 7)
                world_off = torch.zeros_like(init_form)
                world_off[..., :2] = init_form[..., :2] - aux0_l[..., :2]
                cruise_vel_w = torch.tensor([cruise_vx, 0.0, 0.0], device=device).view(1, 1, 3).expand(1, 3, 3)
                prev_cmd = cruise_vel_w.clone()
                h_rssm, z_rssm = rssm.init_state((1, 3), device) if use_m4 else (None, None)

                qpos_list, form_errs, min_dists, ideal_list, phases = [], [], [], [], []
                gate_clear_hits = 0
                fell = False
                # Place the narrow gate at x = 2.25m (centroid reaches it around t=160 = 3.2s)
                gate_x = 2.25
                gate_half_y = 0.62  # 1.24m wide opening

                for t in range(steps):
                    cur_ideal, phase_str = formation_schedule_narrow_gate(t, device, torch.float32)
                    ref = torch.cat((cur_ideal, cruise_vel_w), dim=-1)
                    rep_t = rep_mod.represent(obs["full_state"]).reshape(1, 3, -1)
                    aux_l = rep_mod.extract_aux_state(obs["full_state"]).reshape(1, 3, 7)
                    aux_w = torch.cat((aux_l[..., :3] + world_off, aux_l[..., 3:]), dim=-1)
                    st_w = PhysicalState(rep_t, aux_w)

                    qpos_list.append(wp.to_torch(env.unwrapped.sim.wp_data.qpos)[:3].clone().cpu())
                    ideal_list.append(cur_ideal[0].clone().cpu())
                    phases.append(phase_str)

                    # Check pillar clearance when any robot passes through gate zone |x - gate_x| < 0.30
                    roots_xy = aux_w[0, :, :2]
                    in_gate = (roots_xy[:, 0] - gate_x).abs() < 0.30
                    if (in_gate & (roots_xy[:, 1].abs() > gate_half_y - 0.12)).any():
                        gate_clear_hits += 1

                    af, _ = build_hi_features(graph, st_w, ref, cruise_vel_w)
                    if use_m4:
                        h_rssm, z_rssm, _, _ = rssm.observe_step(h_rssm, z_rssm, prev_cmd, af, deterministic=True)
                        cmd = actor(af, h_rssm, z_rssm)
                    else:
                        cmd = cruise_vel_w.clone()

                    gt_rep = rep_mod.represent(obs["full_state"])
                    sensor = rep_mod.compute_actor_sensor(gt_rep, ctx_flat, sim_actor_obs=obs["actor"])
                    history = torch.cat((history[:, 1:], sensor.unsqueeze(1)), dim=1)
                    act = vel_actor(build_actor_obs_td({"velocity": cmd.reshape(-1, 3)}, history))
                    obs, _, _, _ = env.step(act)
                    torch.cuda.synchronize()
                    fell = fell or bool(fall_termination(env.unwrapped).any())

                    rep_n = rep_mod.represent(obs["full_state"]).reshape(1, 3, -1)
                    aux_nl = rep_mod.extract_aux_state(obs["full_state"]).reshape(1, 3, 7)
                    aux_nw = torch.cat((aux_nl[..., :3] + world_off, aux_nl[..., 3:]), dim=-1)
                    _, _, comps = step_hierarchical_reward(graph, PhysicalState(rep_n, aux_nw), cmd, prev_cmd, ref, cruise_vel_w)
                    prev_cmd = cmd.clone()
                    form_errs.append(float(comps["formation"][0].sqrt().item()))
                    min_dists.append(float(comps["min_dist"][0].item()))

                return {
                    "qpos": torch.stack(qpos_list),
                    "world_off": world_off[0].cpu(),
                    "ideal_seq": torch.stack(ideal_list),
                    "form_err": form_errs,
                    "min_dist": min_dists,
                    "phases": phases,
                    "gate_x": gate_x,
                    "gate_half_y": gate_half_y,
                    "metrics": {
                        "mean_form_rmse_m": float(np.mean(form_errs)),
                        "gate_phase_form_rmse_m": float(np.mean(form_errs[120:200])),
                        "restored_form_rmse_m": float(np.mean(form_errs[-25:])),
                        "min_dist_overall_m": float(np.min(min_dists)),
                        "gate_pillar_collision_steps": int(gate_clear_hits),
                        "fell": bool(fell),
                    },
                }

        base_r = _rollout(False)
        m4_r = _rollout(True)
        print("E07-A Narrow-Gate Baseline:", json.dumps(base_r["metrics"]), flush=True)
        print("E07-A Narrow-Gate M4 Zero-Shot:", json.dumps(m4_r["metrics"]), flush=True)

        # Render 6.0s Narrow-Gate video (25 fps -> 150 frames)
        width, height = 580, 400
        mj_data = mujoco.MjData(mj_model)
        renderer = mujoco.Renderer(mj_model, height=height, width=width)
        opt, pert, cam = mujoco.MjvOption(), mujoco.MjvPerturb(), mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.distance = 5.2
        cam.elevation = -42.0
        cam.azimuth = 180.0

        def _render_one(rec, t, title, col_rgb):
            q3 = rec["qpos"][t].numpy()
            woff = rec["world_off"].numpy()
            ideal = rec["ideal_seq"][t].numpy()
            roots = q3[:, :3] + woff
            centroid = roots.mean(axis=0)
            cam.lookat[:] = [float(centroid[0]), 0.0, 0.65]

            mj_data.qpos[:] = q3[0]
            mj_data.qpos[:3] += woff[0]
            mujoco.mj_forward(mj_model, mj_data)
            renderer.update_scene(mj_data, camera=cam, scene_option=opt)
            for idx in (1, 2):
                mj_data.qpos[:] = q3[idx]
                mj_data.qpos[:3] += woff[idx]
                mujoco.mj_forward(mj_model, mj_data)
                mujoco.mjv_addGeoms(mj_model, mj_data, opt, pert, mujoco.mjtCatBit.mjCAT_DYNAMIC, renderer.scene)

            # Draw two tall orange/red Narrow-Gate Pillars at x = gate_x, y = +- (gate_half_y + 0.18)
            for sign in (-1.0, 1.0):
                if renderer.scene.ngeom < renderer.scene.maxgeom:
                    g = renderer.scene.geoms[renderer.scene.ngeom]
                    mujoco.mjv_initGeom(
                        g, mujoco.mjtGeom.mjGEOM_BOX,
                        np.array([0.16, 0.16, 0.85]),
                        np.array([rec["gate_x"], sign * (rec["gate_half_y"] + 0.18), 0.85]),
                        np.eye(3).flatten(),
                        np.array([0.92, 0.35, 0.15, 0.90], dtype=np.float32),
                    )
                    renderer.scene.ngeom += 1

            # Draw dynamic target markers
            ic = ideal - ideal.mean(axis=0, keepdims=True)
            for idx in range(3):
                if renderer.scene.ngeom < renderer.scene.maxgeom:
                    g = renderer.scene.geoms[renderer.scene.ngeom]
                    mujoco.mjv_initGeom(
                        g, mujoco.mjtGeom.mjGEOM_CYLINDER,
                        np.array([0.16, 0.012, 0.0]),
                        np.array([centroid[0] + ic[idx, 0], centroid[1] + ic[idx, 1], 0.015]),
                        np.eye(3).flatten(),
                        np.array([0.15, 0.88, 0.35, 0.58], dtype=np.float32),
                    )
                    renderer.scene.ngeom += 1

            im = Image.fromarray(renderer.render().copy())
            draw = ImageDraw.Draw(im, "RGBA")
            draw.rectangle([0, 0, width, 62], fill=(15, 20, 28, 215))
            draw.rectangle([0, 0, width, 4], fill=col_rgb + (255,))
            draw.text((12, 8), f"{title}", fill=(255, 255, 255, 255))
            draw.text((12, 28), f"{rec['phases'][t]}", fill=(255, 215, 110, 255))
            draw.text(
                (12, 44),
                f"t={t*0.02:.2f}s | Form RMSE: {rec['form_err'][t]:.3f}m | MinDist: {rec['min_dist'][t]:.2f}m",
                fill=(220, 235, 245, 255),
            )
            return np.array(im)

        frames = []
        for t in range(0, steps, 2):
            l = _render_one(base_r, t, "Baseline: Constant Cruise (Hits Narrow Gate)", (220, 80, 70))
            r = _render_one(m4_r, t, "M4 Full (Zero-Shot): V -> Column -> V Morphing", (40, 200, 120))
            sep = np.full((height, 4, 3), 240, dtype=np.uint8)
            frames.append(np.concatenate([l, sep, r], axis=1))
        renderer.close()

        media.write_video(str(HERE / "E07A_3g1_narrow_gate.mp4"), frames, fps=25)
        pil = [Image.fromarray(f) for f in frames]
        pil[0].save(str(HERE / "E07A_3g1_narrow_gate.gif"), save_all=True, append_images=pil[1:], duration=40, loop=0, optimize=True)
        # Keyframes: V-form (t=0.4s), Passing Gate in Column (t=3.2s -> f=80), Restored V (t=5.8s -> -1)
        Image.fromarray(np.concatenate([frames[10], frames[80], frames[-1]], axis=0)).save(str(HERE / "E07A_narrow_gate_preview.png"))
        return base_r["metrics"], m4_r["metrics"]
    finally:
        env.close()


@torch.no_grad()
def run_scalability_6g1(actor, rssm, device, cruise_vx=0.70, steps=250):
    """Zero-shot deploy N=3 trained M4 policy to N=6 G1 humanoids in a 6-robot double chevron!"""
    env, wm, vel_actor = load_velocity_sim_and_models(6, device=device, seed=53021)
    try:
        rep_mod = wm.representation
        graph = GraphInteractionModel(rep_mod.num_bodies, sigma=2.5).to(device)
        mj_model = env.unwrapped.sim.mj_model

        def _rollout(use_m4: bool):
            stream = wp.stream_from_torch(torch.cuda.current_stream())
            with wp.ScopedStream(stream):
                obs, history, _, ctx_flat = reset_upright_walking(env, wm, vel_actor, 1, 6, seed=97006, cruise_vx=cruise_vx)
                ideal_6 = chevron_6_formation(device, torch.float32)  # [1, 6, 3]
                disturb = torch.tensor(
                    [[
                        [-0.40, +0.45, 0.0],
                        [+0.35, -0.35, 0.0],
                        [-0.25, +0.20, 0.0],
                        [+0.40, +0.35, 0.0],
                        [-0.35, -0.45, 0.0],
                        [+0.30, -0.25, 0.0],
                    ]],
                    device=device,
                    dtype=torch.float32,
                )
                aux0_l = rep_mod.extract_aux_state(obs["full_state"]).reshape(1, 6, 7)
                world_off = torch.zeros_like(ideal_6)
                world_off[..., :2] = ideal_6[..., :2] + disturb[..., :2] - aux0_l[..., :2]

                cruise_vel_w = torch.tensor([cruise_vx, 0.0, 0.0], device=device).view(1, 1, 3).expand(1, 6, 3)
                ref = torch.cat((ideal_6, cruise_vel_w), dim=-1)
                prev_cmd = cruise_vel_w.clone()
                h_rssm, z_rssm = rssm.init_state((1, 6), device) if use_m4 else (None, None)

                qpos_list, form_errs, sync_errs, min_dists = [], [], [], []
                fell = False

                for _ in range(steps):
                    rep_t = rep_mod.represent(obs["full_state"]).reshape(1, 6, -1)
                    aux_l = rep_mod.extract_aux_state(obs["full_state"]).reshape(1, 6, 7)
                    aux_w = torch.cat((aux_l[..., :3] + world_off, aux_l[..., 3:]), dim=-1)
                    st_w = PhysicalState(rep_t, aux_w)
                    qpos_list.append(wp.to_torch(env.unwrapped.sim.wp_data.qpos)[:6].clone().cpu())

                    af, _ = build_hi_features(graph, st_w, ref, cruise_vel_w)
                    if use_m4:
                        h_rssm, z_rssm, _, _ = rssm.observe_step(h_rssm, z_rssm, prev_cmd, af, deterministic=True)
                        cmd = actor(af, h_rssm, z_rssm)
                    else:
                        cmd = cruise_vel_w.clone()

                    gt_rep = rep_mod.represent(obs["full_state"])
                    sensor = rep_mod.compute_actor_sensor(gt_rep, ctx_flat, sim_actor_obs=obs["actor"])
                    history = torch.cat((history[:, 1:], sensor.unsqueeze(1)), dim=1)
                    act = vel_actor(build_actor_obs_td({"velocity": cmd.reshape(-1, 3)}, history))
                    obs, _, _, _ = env.step(act)
                    torch.cuda.synchronize()
                    fell = fell or bool(fall_termination(env.unwrapped).any())

                    rep_n = rep_mod.represent(obs["full_state"]).reshape(1, 6, -1)
                    aux_nl = rep_mod.extract_aux_state(obs["full_state"]).reshape(1, 6, 7)
                    aux_nw = torch.cat((aux_nl[..., :3] + world_off, aux_nl[..., 3:]), dim=-1)
                    _, _, comps = step_hierarchical_reward(graph, PhysicalState(rep_n, aux_nw), cmd, prev_cmd, ref, cruise_vel_w)
                    prev_cmd = cmd.clone()
                    form_errs.append(float(comps["formation"][0].sqrt().item()))
                    sync_errs.append(float(comps["consensus"][0].sqrt().item()))
                    min_dists.append(float(comps["min_dist"][0].item()))

                return {
                    "qpos": torch.stack(qpos_list),
                    "world_off": world_off[0].cpu(),
                    "ideal": ideal_6[0].cpu(),
                    "form_err": form_errs,
                    "sync_err": sync_errs,
                    "min_dist": min_dists,
                    "metrics": {
                        "init_form_rmse_m": float(form_errs[0]),
                        "final_form_rmse_m": float(np.mean(form_errs[-25:])),
                        "final_vel_sync_ms": float(np.mean(sync_errs[-25:])),
                        "final_min_dist_m": float(np.mean(min_dists[-25:])),
                        "fell": bool(fell),
                    },
                }

        base_6 = _rollout(False)
        m4_6 = _rollout(True)
        print("E07-B 6-G1 Baseline:", json.dumps(base_6["metrics"]), flush=True)
        print("E07-B 6-G1 M4 Zero-Shot:", json.dumps(m4_6["metrics"]), flush=True)

        # Render 5.0s 6-G1 big-scene video (25 fps -> 125 frames)
        width, height = 600, 420
        mj_data = mujoco.MjData(mj_model)
        renderer = mujoco.Renderer(mj_model, height=height, width=width)
        opt, pert, cam = mujoco.MjvOption(), mujoco.MjvPerturb(), mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.distance = 6.8
        cam.elevation = -42.0
        cam.azimuth = 180.0

        def _render_6(rec, t, title, col_rgb):
            q6 = rec["qpos"][t].numpy()
            woff = rec["world_off"].numpy()
            ideal = rec["ideal"].numpy()
            roots = q6[:, :3] + woff
            centroid = roots.mean(axis=0)
            cam.lookat[:] = [float(centroid[0]), float(centroid[1]), 0.60]

            mj_data.qpos[:] = q6[0]
            mj_data.qpos[:3] += woff[0]
            mujoco.mj_forward(mj_model, mj_data)
            renderer.update_scene(mj_data, camera=cam, scene_option=opt)
            for idx in range(1, 6):
                mj_data.qpos[:] = q6[idx]
                mj_data.qpos[:3] += woff[idx]
                mujoco.mj_forward(mj_model, mj_data)
                mujoco.mjv_addGeoms(mj_model, mj_data, opt, pert, mujoco.mjtCatBit.mjCAT_DYNAMIC, renderer.scene)

            ic = ideal - ideal.mean(axis=0, keepdims=True)
            targets = []
            for idx in range(6):
                tp = np.array([centroid[0] + ic[idx, 0], centroid[1] + ic[idx, 1], 0.015])
                targets.append(tp)
                if renderer.scene.ngeom < renderer.scene.maxgeom:
                    g = renderer.scene.geoms[renderer.scene.ngeom]
                    mujoco.mjv_initGeom(
                        g, mujoco.mjtGeom.mjGEOM_CYLINDER, np.array([0.16, 0.012, 0.0]), tp,
                        np.eye(3).flatten(), np.array([0.15, 0.88, 0.35, 0.58], dtype=np.float32),
                    )
                    renderer.scene.ngeom += 1
            for a, b in ((0, 1), (1, 2), (2, 3), (3, 4), (1, 5), (3, 5)):
                add_connector_line(renderer.scene, targets[a], targets[b], 0.014, [0.15, 0.88, 0.35, 0.45])

            im = Image.fromarray(renderer.render().copy())
            draw = ImageDraw.Draw(im, "RGBA")
            draw.rectangle([0, 0, width, 60], fill=(15, 20, 28, 215))
            draw.rectangle([0, 0, width, 4], fill=col_rgb + (255,))
            draw.text((12, 10), title, fill=(255, 255, 255, 255))
            draw.text(
                (12, 34),
                f"t={t*0.02:.2f}s | 6-G1 Form RMSE: {rec['form_err'][t]:.3f}m | Sync: {rec['sync_err'][t]:.3f}m/s | MinDist: {rec['min_dist'][t]:.2f}m",
                fill=(220, 235, 245, 255),
            )
            return np.array(im)

        frames = []
        for t in range(0, steps, 2):
            l = _render_6(base_6, t, "Baseline (N=6): Constant Cruise", (220, 80, 70))
            r = _render_6(m4_6, t, "M4 Full (Trained on N=3 -> ZERO-SHOT N=6!)", (40, 200, 120))
            sep = np.full((height, 4, 3), 240, dtype=np.uint8)
            frames.append(np.concatenate([l, sep, r], axis=1))
        renderer.close()

        media.write_video(str(HERE / "E07B_6g1_zeroshot_scalability.mp4"), frames, fps=25)
        pil = [Image.fromarray(f) for f in frames]
        pil[0].save(str(HERE / "E07B_6g1_zeroshot_scalability.gif"), save_all=True, append_images=pil[1:], duration=40, loop=0, optimize=True)
        Image.fromarray(np.concatenate([frames[0], frames[len(frames)//2], frames[-1]], axis=0)).save(str(HERE / "E07B_6g1_preview.png"))
        return base_6["metrics"], m4_6["metrics"]
    finally:
        env.close()


def main():
    t0 = time.perf_counter()
    device = "cuda:0"
    cruise_vx = 0.70
    rssm = ResidualRSSM(obs_dim=19, cmd_dim=3, deter_dim=64, num_cats=8, num_classes=8).to(device)
    actor = RSSMHighLevelActor(obs_dim=19, rssm_feat_dim=rssm.feat_dim, hidden_dim=128, cruise_vx=cruise_vx).to(device)
    ckpt = torch.load(ROOT / "experiments/E05/e05_full_rssm_ckpt.pt", map_location=device, weights_only=True)
    actor.load_state_dict(ckpt["actor"])
    rssm.load_state_dict(ckpt["rssm"])
    actor.eval()
    rssm.eval()

    print("=== E07-A: Zero-Shot Dynamic Formation Morphing + Narrow-Gate Passage ===", flush=True)
    ng_base, ng_m4 = run_narrow_gate_3g1(actor, rssm, device, cruise_vx=cruise_vx)

    print("=== E07-B: Zero-Shot Scalability N=3 -> N=6 ===", flush=True)
    s6_base, s6_m4 = run_scalability_6g1(actor, rssm, device, cruise_vx=cruise_vx)

    summary = {
        "e07a_narrow_gate": {"baseline": ng_base, "m4_zero_shot": ng_m4},
        "e07b_scalability_6g1": {
            "baseline": s6_base,
            "m4_zero_shot": s6_m4,
            "final_form_reduction_pct": 100.0
            * (s6_base["final_form_rmse_m"] - s6_m4["final_form_rmse_m"])
            / max(s6_base["final_form_rmse_m"], 1e-8),
        },
        "elapsed_seconds": time.perf_counter() - t0,
    }
    (HERE / "e07_summary.json").write_text(json.dumps(summary, indent=2))
    print("=== E07 GENERALIZATION COMPLETE ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
