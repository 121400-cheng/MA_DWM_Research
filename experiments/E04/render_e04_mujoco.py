"""Render side-by-side 4.0s MuJoCo 3-G1 Hierarchical Formation Convergence video (MP4 + GIF) for E04."""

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

from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
import supermimic.tasks  # noqa: F401


def add_connector_line(scene, p1, p2, radius, rgba):
    if scene.ngeom >= scene.maxgeom:
        return
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        g,
        mujoco.mjtGeom.mjGEOM_CAPSULE,
        np.zeros(3, dtype=np.float64),
        np.zeros(3, dtype=np.float64),
        np.eye(3, dtype=np.float64).flatten(),
        np.array(rgba, dtype=np.float32),
    )
    mujoco.mjv_connector(
        g,
        mujoco.mjtGeom.mjGEOM_CAPSULE,
        float(radius),
        np.array(p1, dtype=np.float64),
        np.array(p2, dtype=np.float64),
    )
    scene.ngeom += 1


def render_3g1_frame(renderer, mj_model, mj_data, opt, pert, cam, qpos_3, world_off_3, ideal_off_3):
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

    # Ideal V-formation markers moving with team centroid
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
                np.array([0.18, 0.012, 0.0], dtype=np.float64),
                tp,
                np.eye(3, dtype=np.float64).flatten(),
                np.array([0.15, 0.88, 0.35, 0.60], dtype=np.float32),
            )
            renderer.scene.ngeom += 1

    # Green target V-formation outline
    add_connector_line(renderer.scene, targets[0], targets[1], 0.014, [0.15, 0.88, 0.35, 0.50])
    add_connector_line(renderer.scene, targets[1], targets[2], 0.014, [0.15, 0.88, 0.35, 0.50])

    # Pairwise actual distance lines (RED warning when < 0.80m, cyan when safe)
    for i, j in ((0, 1), (1, 2), (0, 2)):
        p1 = np.array([roots_world[i, 0], roots_world[i, 1], 0.03], dtype=np.float64)
        p2 = np.array([roots_world[j, 0], roots_world[j, 1], 0.03], dtype=np.float64)
        dist = float(np.linalg.norm(p1[:2] - p2[:2]))
        rgba = [0.95, 0.18, 0.15, 0.92] if dist < 0.80 else [0.25, 0.78, 0.98, 0.55]
        add_connector_line(renderer.scene, p1, p2, 0.018 if dist < 0.80 else 0.010, rgba)

    return renderer.render().copy()


def annotate_panel(img_arr, title, color_rgb, t_idx, dt, form_err, sync_err, min_dist):
    im = Image.fromarray(img_arr)
    draw = ImageDraw.Draw(im, "RGBA")
    w, h = im.size
    draw.rectangle([0, 0, w, 62], fill=(15, 20, 28, 215))
    draw.rectangle([0, 0, w, 4], fill=color_rgb + (255,))
    draw.text((12, 10), title, fill=(255, 255, 255, 255))
    dist_color = (255, 105, 95, 255) if min_dist < 0.80 else (120, 245, 155, 255)
    draw.text(
        (12, 35),
        f"t={t_idx*dt:.2f}s | Form RMSE: {form_err:.3f}m | Vel Sync: {sync_err:.3f}m/s | ",
        fill=(220, 235, 245, 255),
    )
    draw.text((390, 35), f"MinDist: {min_dist:.2f}m", fill=dist_color)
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

    demo = torch.load(HERE / "e04_demo_rollout.pt", map_location="cpu", weights_only=True)
    base_d = demo["baseline"]
    e04_d = demo["e04"]
    steps = len(base_d["qpos"])
    dt = 0.02

    width, height = 580, 400
    mj_data = mujoco.MjData(mj_model)
    renderer = mujoco.Renderer(mj_model, height=height, width=width)
    opt = mujoco.MjvOption()
    pert = mujoco.MjvPerturb()
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance = 5.0
    cam.elevation = -40.0
    cam.azimuth = 180.0

    frames_out = []
    base_off = base_d["world_off"].numpy()
    ideal_off = base_d["ideal_off"].numpy()
    e04_off = e04_d["world_off"].numpy()

    # Render every 2nd step (25 fps, 100 frames = 4.0s real-time)
    for t in range(0, steps, 2):
        left = render_3g1_frame(
            renderer, mj_model, mj_data, opt, pert, cam,
            base_d["qpos"][t].numpy(), base_off, ideal_off,
        )
        right = render_3g1_frame(
            renderer, mj_model, mj_data, opt, pert, cam,
            e04_d["qpos"][t].numpy(), e04_off, ideal_off,
        )
        left = annotate_panel(
            left,
            "Baseline: Constant Cruise Velocity [0.70, 0, 0]",
            (220, 80, 70),
            t, dt,
            base_d["formation_err"][t], base_d["sync_err"][t], base_d["min_dist"][t],
        )
        right = annotate_panel(
            right,
            "E04 Hierarchical: SuperMimic BPTT + DreamerV3 Critic",
            (40, 200, 120),
            t, dt,
            e04_d["formation_err"][t], e04_d["sync_err"][t], e04_d["min_dist"][t],
        )
        sep = np.full((height, 4, 3), 240, dtype=np.uint8)
        frames_out.append(np.concatenate([left, sep, right], axis=1))

    renderer.close()

    mp4_path = HERE / "E04_3g1_hierarchical_formation.mp4"
    gif_path = HERE / "E04_3g1_hierarchical_formation.gif"
    png_path = HERE / "E04_3g1_preview.png"

    media.write_video(str(mp4_path), frames_out, fps=25)
    pil_frames = [Image.fromarray(f) for f in frames_out]
    pil_frames[0].save(
        str(gif_path),
        save_all=True,
        append_images=pil_frames[1:],
        duration=40,
        loop=0,
        optimize=True,
    )
    mid = len(frames_out) // 2
    keyframe = np.concatenate([frames_out[0], frames_out[mid], frames_out[-1]], axis=0)
    Image.fromarray(keyframe).save(str(png_path))
    print(f"Saved: {mp4_path} ({len(frames_out)} frames), {gif_path}, {png_path}", flush=True)


if __name__ == "__main__":
    main()
