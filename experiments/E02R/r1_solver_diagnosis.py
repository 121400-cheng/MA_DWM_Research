"""R1: Substep divergence trace and Newton solver sweep on MuJoCo Warp."""

import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import mujoco_warp as mjw
import torch
import warp as wp

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "E02_A"))

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg
from mjlab.utils.torch import configure_torch_backends
import supermimic.tasks
from supermimic.representations import extract_actor_goal
from supermimic.runners.supermimic_runner import (
    SuperMimicRunnerCfg,
    build_actor,
    build_world_model,
)
from supermimic.tasks.task_spec import build_actor_obs_td


class ConfigurableReplay:
    """Fresh deterministic replay with configurable solver iterations (research-only)."""

    def __init__(self, size, paths, seed, iterations=10, ls_iterations=20):
        config = json.loads((ROOT / "configs/e00.json").read_text())
        source = Path(config["source"])
        configure_torch_backends()
        torch.manual_seed(seed)
        cfg = load_env_cfg(config["task"], play=True)
        cfg.scene.num_envs = size
        cfg.seed = seed
        cfg.observations["actor"].enable_corruption = False
        cfg.commands["motion"].motion_file = [str((source / p).resolve()) for p in paths]
        cfg.sim.mujoco.iterations = int(iterations)
        cfg.sim.mujoco.ls_iterations = int(ls_iterations)
        self.env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=config["device"]))
        self.base = self.env.unwrapped
        self.cmd = self.base.command_manager.get_term("motion")
        self.ids = torch.arange(size, device=self.env.device)
        self.base.sim.wp_model.opt.deterministic = int(mjw.DeterminismType.ALL)
        self.base.sim.create_graph()
        self.runner = SuperMimicRunnerCfg(
            representation="maxcoord", actor_obs="proprio", history_length=10
        )
        self.wm = build_world_model(self.runner, self.env, self.env.device)
        check = ROOT / "checkpoints"
        self.wm.load_bundle(
            torch.load(check / "world_model.pt", map_location=self.env.device, weights_only=True)
        )
        self.wm.dynamics.eval().requires_grad_(False)
        self.actor = build_actor(self.runner, self.wm, self.env.device).eval().requires_grad_(False)
        self.actor.load_state_dict(
            torch.load(check / "actor.pt", map_location=self.env.device, weights_only=True)
        )
        self.contact = self.base.sim.wp_data.contact
        self.slots = torch.arange(len(wp.to_torch(self.contact.worldid)), device=self.env.device)

    def reset(self, frames, seed):
        self.base.common_step_counter = 0
        self.base._sim_step_counter = 0
        self.base.reset(seed=seed)
        times = torch.as_tensor(frames, device=self.env.device, dtype=torch.long)
        self.cmd.set_time_steps(self.ids, times)
        self.cmd._write_reference_state_to_sim(
            self.ids,
            self.cmd.body_pos_w[:, 0],
            self.cmd.body_quat_w[:, 0],
            self.cmd.body_lin_vel_w[:, 0],
            self.cmd.body_ang_vel_w[:, 0],
            self.cmd.joint_pos,
            self.cmd.joint_vel,
        )
        self.base.scene.write_data_to_sim()
        self.base.sim.forward()
        self.cmd.update_relative_body_poses()
        self.base.sim.sense()
        self.base.observation_manager.compute(update_history=True)
        return self.env.get_observations()

    def contacts(self):
        geom = wp.to_torch(self.contact.geom).long()
        world = wp.to_torch(self.contact.worldid).long()
        distance = wp.to_torch(self.contact.dist)
        margin = wp.to_torch(self.contact.includemargin)
        count = wp.to_torch(self.base.sim.wp_data.nacon)[0]
        active = (self.slots < count) & (distance < margin)
        world = torch.where(active, world, 0).clamp(0, len(self.ids) - 1)
        key = (torch.minimum(geom[:, 0], geom[:, 1]) + 1) * 131 + torch.maximum(
            geom[:, 0], geom[:, 1]
        ) + 1
        result = []
        for val in (torch.ones_like(key), key, key.square()):
            result.append(
                torch.zeros_like(self.ids).scatter_add_(0, world, torch.where(active, val, 0))
            )
        return torch.stack(result, dim=-1)

    def substep_state(self):
        d = self.base.sim.wp_data
        torch.cuda.synchronize()
        return {
            "qpos": wp.to_torch(d.qpos).clone().cpu(),
            "qvel": wp.to_torch(d.qvel).clone().cpu(),
            "qacc": wp.to_torch(d.qacc).clone().cpu(),
            "qacc_warmstart": wp.to_torch(d.qacc_warmstart).clone().cpu(),
            "qfrc_constraint": wp.to_torch(d.qfrc_constraint).clone().cpu(),
            "nefc": wp.to_torch(d.nefc).clone().cpu(),
            "solver_niter": wp.to_torch(d.solver_niter).clone().cpu(),
            "nacon": wp.to_torch(d.nacon).clone().cpu(),
            "contact_signature": self.contacts().clone().cpu(),
        }

    def actor_step(self, obs, history, context):
        rep = self.wm.representation
        sensor = rep.compute_actor_sensor(
            rep.represent(obs["full_state"]), context, sim_actor_obs=obs["actor"]
        )
        history = (
            sensor[:, None].repeat(1, self.actor.history_length, 1)
            if history is None
            else torch.cat((history[:, 1:], sensor[:, None]), dim=1)
        )
        action = self.actor(build_actor_obs_td({"motion": extract_actor_goal(obs["goal"])}, history))
        return action, history

    def close(self):
        self.env.close()


@torch.no_grad()
def run_substep_trace(cfg):
    """Pinpoint the exact physical substep where fresh_deterministic branches first diverge."""
    frames = (cfg["pilot_frames"] * cfg["lanes"])[: cfg["lanes"]]
    steps_to_trace = 3
    traces = []
    actions_tape = None
    for branch_idx in range(2):
        sim = ConfigurableReplay(
            cfg["lanes"], cfg["files"], cfg["model_seed"], iterations=10, ls_iterations=20
        )
        try:
            stream = wp.stream_from_torch(torch.cuda.current_stream())
            with wp.ScopedStream(stream):
                obs = sim.reset(frames, cfg["pilot_seed"])
                context = sim.wm.sim_context.read(sim.base)
                history = None
                branch_trace = [("init", 0, 0, sim.substep_state())]
                local_actions = []
                for step_idx in range(1, steps_to_trace + 1):
                    if actions_tape is None:
                        a, history = sim.actor_step(obs, history, context)
                        local_actions.append(a.clone())
                    else:
                        a = actions_tape[step_idx - 1].to(sim.env.device)
                    sim.base.action_manager.process_action(a)
                    for sub in range(1, sim.base.cfg.decimation + 1):
                        sim.base.action_manager.apply_action()
                        sim.base.scene.write_data_to_sim()
                        sim.base.sim.step()
                        sim.base.scene.update(dt=sim.base.physics_dt)
                        branch_trace.append(("substep", step_idx, sub, sim.substep_state()))
                    # Complete env bookkeeping for next actor observation
                    sim.base.episode_length_buf += 1
                    sim.base.common_step_counter += 1
                    sim.base.termination_manager.compute()
                    sim.base.reward_manager.compute(dt=sim.base.step_dt)
                    sim.base.command_manager.compute(dt=sim.base.step_dt)
                    sim.base.observation_manager.compute(update_history=True)
                    obs = sim.env.get_observations()
                if actions_tape is None:
                    actions_tape = torch.stack(local_actions).cpu()
                traces.append(branch_trace)
        finally:
            sim.close()

    rows = []
    first_div = None
    for (tag, step_idx, sub, a), (_, _, _, b) in zip(traces[0], traces[1]):
        row = {
            "stage": tag,
            "control_step": step_idx,
            "substep": sub,
            "qpos_max_abs": float((a["qpos"] - b["qpos"]).abs().max()),
            "qvel_max_abs": float((a["qvel"] - b["qvel"]).abs().max()),
            "qacc_max_abs": float((a["qacc"] - b["qacc"]).abs().max()),
            "warmstart_max_abs": float((a["qacc_warmstart"] - b["qacc_warmstart"]).abs().max()),
            "qfrc_constraint_max_abs": float(
                (a["qfrc_constraint"] - b["qfrc_constraint"]).abs().max()
            ),
            "nefc_diff": int((a["nefc"] != b["nefc"]).sum()),
            "nacon_diff": int((a["nacon"] != b["nacon"]).sum()),
            "solver_niter_diff": int((a["solver_niter"] != b["solver_niter"]).sum()),
            "contact_sig_diff": int((a["contact_signature"] != b["contact_signature"]).any(-1).sum()),
        }
        rows.append(row)
        if first_div is None and any(
            row[k] > 0
            for k in (
                "qpos_max_abs",
                "qvel_max_abs",
                "qacc_max_abs",
                "warmstart_max_abs",
                "qfrc_constraint_max_abs",
            )
        ):
            first_div = row
    return rows, first_div


@torch.no_grad()
def run_full_rollout(cfg, iterations, ls_iterations, actions_tape=None):
    frames = (cfg["pilot_frames"] * cfg["lanes"])[: cfg["lanes"]]
    total_steps = cfg["prefix"] + max(cfg["horizons"])
    sim = ConfigurableReplay(
        cfg["lanes"], cfg["files"], cfg["model_seed"], iterations=iterations, ls_iterations=ls_iterations
    )
    try:
        stream = wp.stream_from_torch(torch.cuda.current_stream())
        with wp.ScopedStream(stream):
            obs = sim.reset(frames, cfg["pilot_seed"])
            context = sim.wm.sim_context.read(sim.base)
            history = None
            actions = []
            trace = []
            for t in range(total_steps):
                if actions_tape is None:
                    a, history = sim.actor_step(obs, history, context)
                else:
                    a = actions_tape[t].to(sim.env.device)
                actions.append(a.clone().cpu())
                obs, reward, done, _ = sim.env.step(a)
                torch.cuda.synchronize()
                d = sim.base.sim.wp_data
                trace.append(
                    {
                        "qpos": wp.to_torch(d.qpos).clone().cpu(),
                        "qvel": wp.to_torch(d.qvel).clone().cpu(),
                        "warmstart": wp.to_torch(d.qacc_warmstart).clone().cpu(),
                        "full_state": obs["full_state"].clone().cpu(),
                        "reward": reward.clone().cpu(),
                        "done": done.clone().cpu(),
                        "solver_niter": wp.to_torch(d.solver_niter).clone().cpu(),
                        "nefc": wp.to_torch(d.nefc).clone().cpu(),
                        "contact_sig": sim.contacts().clone().cpu(),
                    }
                )
            return torch.stack(actions), trace
    finally:
        sim.close()


def main():
    t0 = time.perf_counter()
    cfg = json.loads((HERE / "protocol.json").read_text())
    proto_sha = hashlib.sha256((HERE / "protocol.json").read_bytes()).hexdigest()

    print("=== Part 1: Substep first-divergence trace (10/20) ===", flush=True)
    sub_rows, first_div = run_substep_trace(cfg)
    with (HERE / "r1_substep_trace.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sub_rows[0].keys()))
        w.writeheader()
        w.writerows(sub_rows)
    print("First nonzero divergence:", json.dumps(first_div, indent=2), flush=True)

    print("=== Part 2: Solver iteration sweep ===", flush=True)
    sweep_rows = []
    parity_rows = []
    base_tape = None
    train_ref_trace = None

    for item in cfg["r1_solver_grid"]:
        it, ls, label = item["iterations"], item["ls_iterations"], item["label"]
        print(f"Running solver={label} (iterations={it}, ls_iterations={ls})...", flush=True)
        tape, trace0 = run_full_rollout(cfg, it, ls, actions_tape=base_tape)
        if base_tape is None:
            base_tape = tape
            train_ref_trace = trace0
        _, trace1 = run_full_rollout(cfg, it, ls, actions_tape=base_tape)
        _, trace2 = run_full_rollout(cfg, it, ls, actions_tape=base_tape)

        for h in cfg["horizons"]:
            end = cfg["prefix"] + h
            qpos_err = 0.0
            qvel_err = 0.0
            full_err = 0.0
            ws_err = 0.0
            rew_err = 0.0
            contact_mm = 0
            niter_mm = 0
            for rep_trace in (trace1, trace2):
                for t in range(cfg["prefix"], end):
                    a, b = trace0[t], rep_trace[t]
                    qpos_err = max(qpos_err, float((a["qpos"] - b["qpos"]).abs().max()))
                    qvel_err = max(qvel_err, float((a["qvel"] - b["qvel"]).abs().max()))
                    full_err = max(full_err, float((a["full_state"] - b["full_state"]).abs().max()))
                    ws_err = max(ws_err, float((a["warmstart"] - b["warmstart"]).abs().max()))
                    rew_err = max(rew_err, float((a["reward"] - b["reward"]).abs().max()))
                    contact_mm += int((a["contact_sig"] != b["contact_sig"]).any(-1).sum())
                    niter_mm += int((a["solver_niter"] != b["solver_niter"]).sum())
            sweep_rows.append(
                {
                    "solver": label,
                    "iterations": it,
                    "ls_iterations": ls,
                    "horizon": h,
                    "qpos_max_abs": qpos_err,
                    "qvel_max_abs": qvel_err,
                    "full_state_max_abs": full_err,
                    "warmstart_max_abs": ws_err,
                    "reward_max_abs": rew_err,
                    "contact_mismatches": contact_mm,
                    "solver_niter_mismatches": niter_mm,
                }
            )
            # Compare against training physics (10/20) on identical action tape
            t_idx = end - 1
            p_qpos = float((trace0[t_idx]["qpos"] - train_ref_trace[t_idx]["qpos"]).abs().max())
            p_qvel = float((trace0[t_idx]["qvel"] - train_ref_trace[t_idx]["qvel"]).abs().max())
            p_full = float(
                (trace0[t_idx]["full_state"] - train_ref_trace[t_idx]["full_state"]).abs().max()
            )
            parity_rows.append(
                {
                    "solver": label,
                    "horizon": h,
                    "vs_train_qpos_max_abs": p_qpos,
                    "vs_train_qvel_max_abs": p_qvel,
                    "vs_train_full_state_max_abs": p_full,
                }
            )

    with (HERE / "r1_solver_sweep.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sweep_rows[0].keys()))
        w.writeheader()
        w.writerows(sweep_rows)
    with (HERE / "r1_solver_vs_train_physics.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(parity_rows[0].keys()))
        w.writeheader()
        w.writerows(parity_rows)

    summary = {
        "protocol_sha256": proto_sha,
        "first_substep_divergence": first_div,
        "sweep_h32": [r for r in sweep_rows if r["horizon"] == 32],
        "vs_train_h1_h32": [r for r in parity_rows if r["horizon"] in (1, 32)],
        "elapsed_seconds": time.perf_counter() - t0,
    }
    (HERE / "r1_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
