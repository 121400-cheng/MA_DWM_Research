"""Render side-by-side MuJoCo 3-G1 formation comparison video (MP4 + GIF) for E03."""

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


def render_3g1_frame(renderer, mj_model, mj_data, opt, pert, cam, qpos_3, world_off_3, ideal_off_3):
    """Render all 3 G1 robots simultaneously in a single MuJoCo 3D scene."""
    # Compute team centroid in world frame to track smoothly with camera
    roots_world = qpos_3[:, :3] + world_off_3
    centroid = roots_world.mean(axis=0)
    cam.lookat[:] = [float(centroid[0]), float(centroid[1]), 0.72]

    # Robot 0: resets scene and draws static world (floor/sky) + robot 0
    mj_data.qpos[:] = qpos_3[0]
    mj_data.qpos[:3] += world_off_3[0]
    mujoco.mj_forward(mj_model, mj_data)
    renderer.update_scene(mj_data, camera=cam, scene_option=opt)

    # Robots 1 & 2: append dynamic robot geoms into the same MuJoCo scene
    for idx in (1, 2):
        mj_data.qpos[:] = qpos_3[idx]
        mj_data.qpos[:3] += world_off_3[idx]
        mujoco.mj_forward(mj_model, mj_data)
        mujoco.mjv_addGeoms(
            mj_model, mj_data, opt, pert, mujoco.mjtCatBit.mjCAT_DYNAMIC, renderer.scene
        )

    # Draw subtle green target formation markers on the ground around current team centroid
    ideal_centered = ideal_off_3 - ideal_off_3.mean(axis=0, keepdims=True)
    for idx in range(3):
        if renderer.scene.ngeom >= renderer.scene.maxgeom:
            break
        target_pos = np.array(
            [centroid[0] + ideal_centered[idx, 0], centroid[1] + ideal_centered[idx, 1], 0.015],
            dtype=np.float64,
        )
        g = renderer.scene.geoms[renderer.scene.ngeom]
        mujoco.mjv_initGeom(
            g,
            mujoco.mjtGeom.mjGEOM_CYLINDER,
            np.array([0.14, 0.01, 0.0], dtype=np.float64),
            target_pos,
            np.eye(3, dtype=np.float64).flatten(),
            np.array([0.15, 0.85, 0.35, 0.55], dtype=np.float32),
        )
        renderer.scene.ngeom += 1

    return renderer.render().copy()


def annotate_panel(img_arr, title, color_rgb, t_idx, dt, form_err, sync_err, speed_err):
    im = Image.fromarray(img_arr)
    draw = ImageDraw.Draw(im, "RGBA")
    w, h = im.size
    # Top banner
    draw.rectangle([0, 0, w, 58], fill=(15, 20, 28, 200))
    draw.rectangle([0, 0, w, 4], fill=color_rgb + (255,))
    draw.text((12, 10), title, fill=(255, 255, 255, 255))
    draw.text(
        (12, 32),
        f"t={t_idx*dt:.2f}s  |  Form RMSE: {form_err:.3f}m  |  Vel Sync: {sync_err:.3f}m/s  |  Spd Err: {speed_err:.3f}m/s",
        fill=(220, 235, 245, 255),
    )
    return np.array(im)


def main():
    e00_cfg = json.loads((ROOT / "configs/e00.json").read_text())
    proto = json.loads((ROOT / "experiments/E02R/protocol.json").read_text())
    source = Path(e00_cfg["source"])

    # Load one single-env mj_model purely for MuJoCo rendering (zero mutation)
    cfg = load_env_cfg(e00_cfg["task"], play=True)
    cfg.scene.num_envs = 1
    cfg.commands["motion"].motion_file = [str((source / proto["files"][0]).resolve())]
    env = ManagerBasedRlEnv(cfg=cfg, device=e00_cfg["device"])
    try:
        mj_model = env.sim.mj_model
    finally:
        env.close()

    demo = torch.load(HERE / "e03_demo_rollout.pt", map_location="cpu", weights_only=True)
    base_d = demo["baseline"]
    e03_d = demo["e03"]
    steps = len(base_d["qpos"])
    dt = 0.02  # 50 Hz control step

    width, height = 560, 380
    mj_data = mujoco.MjData(mj_model)
    renderer = mujoco.Renderer(mj_model, height=height, width=width)
    opt = mujoco.MjvOption()
    pert = mujoco.MjvPerturb()
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance = 4.8
    cam.elevation = -26.0
    cam.azimuth = 132.0

    frames_out = []
    base_off = base_d["world_off"].numpy()
    ideal_off = base_d["ideal_off"].numpy()
    e03_off = e03_d["world_off"].numpy()

    # Render every 2nd step (25 fps, 50 frames = 2.0s real-time)
    for t in range(0, steps, 2):
        left = render_3g1_frame(
            renderer, mj_model, mj_data, opt, pert, cam,
            base_d["qpos"][t].numpy(), base_off, ideal_off,
        )
        right = render_3g1_frame(
            renderer, mj_model, mj_data, opt, pert, cam,
            e03_d["qpos"][t].numpy(), e03_off, ideal_off,
        )
        left = annotate_panel(
            left,
            "Baseline: Frozen SuperMimic Actor (delta = 0)",
            (220, 80, 70),
            t, dt,
            base_d["formation_err"][t], base_d["sync_err"][t], base_d["speed_err"][t],
        )
        right = annotate_panel(
            right,
            "E03 Policy: SuperMimic BPTT + DreamerV3 Critic",
            (40, 200, 120),
            t, dt,
            e03_d["formation_err"][t], e03_d["sync_err"][t], e03_d["speed_err"][t],
        )
        sep = np.full((height, 4, 3), 240, dtype=np.uint8)
        frames_out.append(np.concatenate([left, sep, right], axis=1))

    renderer.close()

    mp4_path = HERE / "E03_3g1_formation_comparison.mp4"
    gif_path = HERE / "E03_3g1_formation_comparison.gif"
    png_path = HERE / "E03_3g1_preview_final.png"

    media.write_video(str(mp4_path), frames_out, fps=25)
    # Save crisp GIF via Pillow
    pil_frames = [Image.fromarray(f) for f in frames_out]
    pil_frames[0].save(
        str(gif_path),
        save_all=True,
        append_images=pil_frames[1:],
        duration=40,
        loop=0,
        optimize=True,
    )
    # Save keyframe comparison (t=0 vs t=end)
    keyframe = np.concatenate([frames_out[0], frames_out[-1]], axis=0)
    Image.fromarray(keyframe).save(str(png_path))
    print(f"Saved: {mp4_path} ({len(frames_out)} frames), {gif_path}, {png_path}", flush=True)


if __name__ == "__main__":
    main()
