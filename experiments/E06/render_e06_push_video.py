"""Render 5.0s MuJoCo 3-G1 External Push Recovery comparison video (MP4 + GIF) for E06."""

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mediapy as media
import mujoco
import numpy as np
from PIL import Image, ImageDraw
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "E04"))

from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
import supermimic.tasks  # noqa: F401
from render_e04_mujoco import add_connector_line


def render_push_frame(renderer, mj_model, mj_data, opt, pert, cam, qpos_3, world_off_3, ideal_off_3, push_on):
    roots_world = qpos_3[:, :3] + world_off_3
    centroid = roots_world.mean(axis=0)
    cam.lookat[:] = [float(centroid[0]), float(centroid[1]), 0.65]

    mj_data.qpos[:] = qpos_3[0]
    mj_data.qpos[:3] += world_off_3[0]
    mujoco.mj_forward(mj_model, mj_data)
    renderer.update_scene(mj_data, camera=cam, scene_option=opt)

    for idx in (1, 2):
        mj_data.qpos[:] = qpos_3[idx]
        mj_data.qpos[:3] += world_off_3[idx]
        mujoco.mj_forward(mj_model, mj_data)
        mujoco.mjv_addGeoms(
            mj_model, mj_data, opt, pert, mujoco.mjtCatBit.mjCAT_DYNAMIC, renderer.scene
        )

    # Ideal V-formation markers
    ideal_centered = ideal_off_3 - ideal_off_3.mean(axis=0, keepdims=True)
    targets = []
    for idx in range(3):
        tp = np.array(
            [centroid[0] + ideal_centered[idx, 0], centroid[1] + ideal_centered[idx, 1], 0.015],
            dtype=np.float64,
        )
        targets.append(tp)
        if renderer.scene.ngeom < renderer.scene.maxgeom:
            g = renderer.scene.geoms[renderer.scene.ngeom]
            mujoco.mjv_initGeom(
                g,
                mujoco.mjtGeom.mjGEOM_CYLINDER,
                np.array([0.17, 0.012, 0.0], dtype=np.float64),
                tp,
                np.eye(3, dtype=np.float64).flatten(),
                np.array([0.15, 0.88, 0.35, 0.58], dtype=np.float32),
            )
            renderer.scene.ngeom += 1

    add_connector_line(renderer.scene, targets[0], targets[1], 0.014, [0.15, 0.88, 0.35, 0.48])
    add_connector_line(renderer.scene, targets[1], targets[2], 0.014, [0.15, 0.88, 0.35, 0.48])

    for i, j in ((0, 1), (1, 2), (0, 2)):
        p1 = np.array([roots_world[i, 0], roots_world[i, 1], 0.03], dtype=np.float64)
        p2 = np.array([roots_world[j, 0], roots_world[j, 1], 0.03], dtype=np.float64)
        dist = float(np.linalg.norm(p1[:2] - p2[:2]))
        rgba = [0.95, 0.18, 0.15, 0.92] if dist < 0.80 else [0.25, 0.78, 0.98, 0.55]
        add_connector_line(renderer.scene, p1, p2, 0.018 if dist < 0.80 else 0.010, rgba)

    # Draw bright RED 3D push arrow hitting Robot 1's pelvis during push impulse!
    if push_on and renderer.scene.ngeom < renderer.scene.maxgeom:
        p_hit = np.array([roots_world[1, 0], roots_world[1, 1], 0.85], dtype=np.float64)
        p_start = p_hit + np.array([0.85, -0.35, 0.0], dtype=np.float64)
        g = renderer.scene.geoms[renderer.scene.ngeom]
        mujoco.mjv_initGeom(
            g, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.eye(3).flatten(),
            np.array([1.0, 0.15, 0.10, 0.95], dtype=np.float32),
        )
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, 0.045, p_start, p_hit)
        renderer.scene.ngeom += 1

    return renderer.render().copy()


def annotate_push_panel(img_arr, title, color_rgb, t_idx, dt, form_err, l_vx, w_vx, min_dist, push_on):
    im = Image.fromarray(img_arr)
    draw = ImageDraw.Draw(im, "RGBA")
    w, h = im.size
    draw.rectangle([0, 0, w, 64], fill=(15, 20, 28, 215))
    draw.rectangle([0, 0, w, 4], fill=color_rgb + (255,))
    draw.text((12, 8), title, fill=(255, 255, 255, 255))
    if push_on:
        draw.rectangle([w - 195, 8, w - 10, 28], fill=(220, 35, 30, 235))
        draw.text((w - 186, 12), "EXTERNAL PUSH (-130N)!", fill=(255, 255, 255, 255))
    draw.text(
        (12, 30),
        f"t={t_idx*dt:.2f}s | Form RMSE: {form_err:.3f}m | MinDist: {min_dist:.2f}m",
        fill=(220, 235, 245, 255),
    )
    draw.text(
        (12, 46),
        f"Leader vx: {l_vx:+.2f} m/s  |  Teammates avg vx: {w_vx:+.2f} m/s",
        fill=(140, 240, 180, 255),
    )
    return np.array(im)


def main():
    e00_cfg = json.loads((ROOT / "configs/e00.json").read_text())
    source = Path(e00_cfg["source"])

    cfg = load_env_cfg(e00_cfg["task"], play=True)
    cfg.scene.num_envs = 1
    cfg.commands["motion"].motion_file = [str((source / "../motions/walk1_subject1.npz").resolve())]
    env = ManagerBasedRlEnv(cfg=cfg, device=e00_cfg["device"])
    try:
        mj_model = env.sim.mj_model
    finally:
        env.close()

    demo = torch.load(HERE / "e06_push_demo.pt", map_location="cpu", weights_only=True)
    base_d, m4_d = demo["baseline"], demo["m4"]
    steps = len(base_d["qpos"])
    dt = 0.02

    width, height = 580, 400
    mj_data = mujoco.MjData(mj_model)
    renderer = mujoco.Renderer(mj_model, height=height, width=width)
    opt, pert, cam = mujoco.MjvOption(), mujoco.MjvPerturb(), mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance = 5.0
    cam.elevation = -40.0
    cam.azimuth = 180.0

    frames_out = []
    base_off, ideal_off, m4_off = base_d["world_off"].numpy(), base_d["ideal_off"].numpy(), m4_d["world_off"].numpy()

    for t in range(0, steps, 2):  # 25 fps, 125 frames = 5.0s
        push_on = bool(base_d["push_active"][t])
        left = render_push_frame(renderer, mj_model, mj_data, opt, pert, cam, base_d["qpos"][t].numpy(), base_off, ideal_off, push_on)
        right = render_push_frame(renderer, mj_model, mj_data, opt, pert, cam, m4_d["qpos"][t].numpy(), m4_off, ideal_off, push_on)
        left = annotate_push_panel(
            left, "Baseline: Constant Cruise (Leaves Pushed Teammate Behind)", (220, 80, 70),
            t, dt, base_d["formation_err"][t], base_d["leader_vx"][t], base_d["wing_vx"][t], base_d["min_dist"][t], push_on,
        )
        right = annotate_push_panel(
            right, "M4 Full (Zero-Shot): Teammates Slow Down & Regroup", (40, 200, 120),
            t, dt, m4_d["formation_err"][t], m4_d["leader_vx"][t], m4_d["wing_vx"][t], m4_d["min_dist"][t], push_on,
        )
        sep = np.full((height, 4, 3), 240, dtype=np.uint8)
        frames_out.append(np.concatenate([left, sep, right], axis=1))

    renderer.close()

    mp4_path = HERE / "E06_3g1_push_recovery.mp4"
    gif_path = HERE / "E06_3g1_push_recovery.gif"
    png_path = HERE / "E06_3g1_push_preview.png"

    media.write_video(str(mp4_path), frames_out, fps=25)
    pil_frames = [Image.fromarray(f) for f in frames_out]
    pil_frames[0].save(str(gif_path), save_all=True, append_images=pil_frames[1:], duration=40, loop=0, optimize=True)
    # 3-row keyframe: push moment (t=1.28s -> frame 32), post-push recovery (t=2.4s -> frame 60), final (t=4.96s -> -1)
    keyframe = np.concatenate([frames_out[32], frames_out[62], frames_out[-1]], axis=0)
    Image.fromarray(keyframe).save(str(png_path))
    print(f"Saved: {mp4_path} ({len(frames_out)} frames), {gif_path}, {png_path}", flush=True)


if __name__ == "__main__":
    main()
