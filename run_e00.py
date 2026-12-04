"""Freeze a deterministic evaluation fixture with original weights and dynamics."""

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import torch
import mujoco
import warp
from supermimic.representations import extract_actor_goal
from supermimic.tasks.task_spec import build_actor_obs_td

from adapters.supermimic_adapter import load_original
from evaluation.original_probe import actor_probe


ROOT = Path(__file__).resolve().parent


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def git(repo, *args):
    return subprocess.check_output(
        ["git", "--no-optional-locks", "-c", f"safe.directory={repo}", "-C", str(repo), *args],
        text=True,
    ).rstrip()


def manifest(config):
    source = Path(config["source"])
    windows = Path(config["windows_source"])
    sim = Path(config["sim_source"])
    checkpoint = source / config["checkpoint"]
    owners = {name: {
        "path": str(path), "branch": git(path, "branch", "--show-current"),
        "commit": git(path, "rev-parse", "HEAD"), "status": git(path, "status", "--short", "--branch", "-uall"),
        "tracked_diff_stat": git(path, "diff", "HEAD", "--stat"),
    } for name, path in (("windows", windows), ("runtime", source), ("simulator", sim))}
    checkpoint_files = [checkpoint / n for n in ("world_model.pt", "actor.pt", "critic.pt", "policy_motion.onnx")]
    config_log = source / config["wandb_run"] / "logs/debug.log"
    sim_files = [
        sim / "src/mjlab/envs/manager_based_rl_env.py", sim / "src/mjlab/sim/sim.py",
        sim / "src/mjlab/rl/vecenv_wrapper.py", sim / "src/mjlab/tasks/tracking/mdp/commands.py",
    ]
    inputs = sorted((source / "src").rglob("*.py")) + sorted(windows.glob("*.py"))
    inputs += [source / "pyproject.toml", source / "uv.lock", source.parent / "play_local.py",
               windows / "README.md", (source / config["motion"]).resolve(), config_log,
               *sim_files, *checkpoint_files]
    rows = []
    for path in dict.fromkeys(inputs):
        if not path.is_file():
            raise FileNotFoundError(path)
        destination = f"checkpoints/{path.name}" if path in checkpoint_files else "referenced in place"
        rows.append({"source": str(path), "sha256": sha256(path), "destination": destination})
        if destination != "referenced in place":
            backup = ROOT / destination
            backup.parent.mkdir(exist_ok=True)
            if not backup.exists():
                shutil.copyfile(path, backup)
            assert sha256(backup) == rows[-1]["sha256"]
    return owners, rows


def collect(env, runner, wm, actor, config):
    base = env.unwrapped
    motion = base.command_manager.get_term("motion")
    rep = wm.representation
    horizon = runner.policy.horizon
    ids = torch.arange(env.num_envs, device=env.device)
    env.reset()
    frames = torch.linspace(0, motion.motion.time_step_total - horizon - 2,
                            env.num_envs, device=env.device).long()
    for index, frame in enumerate(frames.tolist()):
        motion.reset_to_frame(ids[index:index + 1], frame)
    base.scene.write_data_to_sim()
    base.sim.forward()
    base.sim.sense()
    base.observation_manager.compute(update_history=True)
    obs = env.get_observations()
    context = wm.sim_context.read(base).clone()
    initial_prev_action = base.action_manager.action.clone()
    aux, encoded = rep.extract_aux_state(obs["full_state"]), rep.represent(obs["full_state"])
    data = {key: [] for key in ("sim_full", "sim_rep", "sim_aux", "wm_full", "wm_rep", "wm_aux",
                                "actions", "sim_reward", "motion_frames", "reference_body_position",
                                "reference_body_quaternion", "reference_body_linear_velocity",
                                "reference_body_angular_velocity", "sensors", "actor_history", "motion_goal")}
    history = None
    for step in range(horizon + 1):
        full = obs["full_state"]
        for name, value in (("sim_full", full), ("sim_rep", rep.represent(full)),
                            ("sim_aux", rep.extract_aux_state(full)), ("wm_rep", encoded),
                            ("wm_aux", aux), ("wm_full", rep.reconstruct_full_state(aux, encoded)),
                            ("motion_frames", motion.time_steps)):
            data[name].append(value.clone())
        reference_keys = ("reference_body_position", "reference_body_quaternion",
                          "reference_body_linear_velocity", "reference_body_angular_velocity")
        for name, value in zip(reference_keys, motion.motion.body_state(motion.time_steps), strict=True):
            data[name].append(value.clone())
        sensor = rep.compute_actor_sensor(rep.represent(full), context, sim_actor_obs=obs["actor"])
        history = (sensor.unsqueeze(1).repeat(1, actor.history_length, 1) if history is None
                   else torch.cat((history[:, 1:], sensor.unsqueeze(1)), dim=1))
        goal = extract_actor_goal(obs["goal"])
        for name, value in (("sensors", sensor), ("actor_history", history), ("motion_goal", goal)):
            data[name].append(value.clone())
        if step == horizon:
            break
        action = actor(build_actor_obs_td({"motion": goal}, history))
        aux, encoded = wm.dynamics(encoded, action, aux, context)
        obs, reward, done, _ = env.step(action)
        if done.any():
            raise RuntimeError(f"Predeclared reference fixture reset at step {step+1}: {done.tolist()}")
        data["actions"].append(action.clone())
        data["sim_reward"].append(reward.clone())
    return {name: torch.stack(value) for name, value in data.items()} | {
        "initial_prev_action": initial_prev_action, "context": context,
        "seed": config["seed"], "actor_seed": config["actor_seed"],
    }


def main():
    config = json.loads((ROOT / "configs/e00.json").read_text())
    out = ROOT / "experiments/E00"
    out.mkdir(parents=True, exist_ok=True)
    owners, mapping = manifest(config)
    (ROOT / "source_audit").mkdir(exist_ok=True)
    (ROOT / "source_audit/provenance.json").write_text(json.dumps(
        {"repos": owners, "mapping": mapping}, indent=2), encoding="utf-8")
    env, runner, wm, actor, critic, loss = load_original(config)
    try:
        with torch.no_grad():
            fixture = collect(env, runner, wm, actor, config)
        rep = wm.representation
        initial_rep = fixture["sim_rep"][0, :1]
        initial_aux = fixture["sim_aux"][0, :1]
        action = fixture["actions"][0, :1].detach().requires_grad_()
        next_aux, next_rep = wm.dynamics(initial_rep, action, initial_aux, fixture["context"][:1])
        action_gradient, = torch.autograd.grad(next_rep.square().mean() + next_aux.square().mean(), action)
        probe = actor_probe(env, runner, wm, actor, critic, wm.dynamics, fixture, config["actor_seed"], 5)
        window = runner.wm.horizon
        window_args = (initial_rep, fixture["actions"][:window, :1].transpose(0, 1),
                       initial_aux, fixture["context"][:1])
        p_rep, p_aux = loss._rollout(*window_args)
        loss_value, loss_groups = loss._compute_losses(
            p_rep, p_aux, fixture["sim_rep"][1:window, :1].transpose(0, 1),
            fixture["sim_aux"][1:window, :1].transpose(0, 1))
        repeat_rep_max = (next_rep.detach() - p_rep[:, 0]).abs().max().item()
        repeat_aux_max = (next_aux.detach() - p_aux[:, 0]).abs().max().item()
        print(f'Native grad-enabled vs no-grad-input forward: rep={repeat_rep_max}, aux={repeat_aux_max}')
        torch.testing.assert_close(next_rep.detach(), p_rep[:, 0], atol=2e-3, rtol=2e-3)
        torch.testing.assert_close(next_aux.detach(), p_aux[:, 0], atol=5e-5, rtol=5e-5)
        assert all(torch.isfinite(value).all() for value in
                   [next_aux, next_rep, action_gradient, loss_value, loss_groups, *probe.values(),
                    *[value for value in fixture.values() if isinstance(value, torch.Tensor)]])
        assert action_gradient.norm() > 0 and probe["actor_grad"].norm() > 0
        fixture |= {"action_gradient": action_gradient.detach(), "loss": loss_value.detach(),
                    "loss_groups": loss_groups.detach(), "actor_probe": probe}
        positions = fixture["sim_full"][..., :rep.num_bodies * 3].unflatten(-1, (rep.num_bodies, 3))
        start_positions = fixture["wm_full"][0, ..., :rep.num_bodies * 3].unflatten(-1, (rep.num_bodies, 3))
        torch.testing.assert_close(start_positions, positions[0], atol=1e-5, rtol=1e-5)
        checkpoint_hashes = {Path(row["source"]).name: row["sha256"]
                             for row in mapping if row["destination"].startswith("checkpoints/")}
        fixture["checkpoint_hashes"] = checkpoint_hashes
        fixture["state_normalization"] = {k: v.detach().cpu() for k, v in wm.dynamics.state_normalizer.state_dict().items()}
        fixture["action_normalization"] = {k: v.detach().cpu() for k, v in wm.dynamics.action_normalizer.state_dict().items()}
        torch.save(fixture, out / "fixture.pt")
        bundle = torch.load(ROOT / "checkpoints/world_model.pt", weights_only=True, map_location=config["device"])
        for kind in ("state", "action"):
            for key, value in fixture[f"{kind}_normalization"].items():
                assert torch.equal(value, bundle["dynamics"][f"{kind}_normalizer.{key}"].cpu())
        stat = {key: {name: {"shape": list(value.shape), "min": value.min().item(), "max": value.max().item()}
                      for name, value in fixture[key].items()} for key in ("state_normalization", "action_normalization")}
        dimensions = {
            "state_dim": rep.full_state_dim, "rep_dim": rep.rep_state_dim,
            "aux_dim": initial_aux.shape[-1], "prediction_dim": rep.prediction_dim,
            "context_dim": wm.sim_context.output_dim, "observation_dim": actor.obs_dim,
            "actor_goal_dim": probe["goal"].shape[-1], "wm_goal_dim": wm.num_goals,
            "critic_input_dim": probe["critic_input"].shape[-1], "action_dim": wm.num_actions,
            "control_dt": env.unwrapped.step_dt, "simulation_dt": env.unwrapped.cfg.sim.mujoco.timestep,
            "imagination_horizon": runner.policy.horizon, "wm_window": window,
            "wm_scored_successors": p_rep.shape[1],
            "history_length": actor.history_length, "num_bodies": rep.num_bodies,
        }
        pred_positions = fixture["wm_full"][..., :rep.num_bodies * 3].unflatten(-1, (rep.num_bodies, 3))
        positional_error = (positions - pred_positions).norm(dim=-1)
        summary = {
            "status": "passed", "dimensions": dimensions,
            "model_parameter_count": {name: sum(p.numel() for p in model.parameters()) for name, model in
                                      (("dynamics", wm.dynamics), ("actor", actor), ("critic", critic))},
            "device": str(initial_rep.device), "gpu": torch.cuda.get_device_name(),
            "dtype": str(initial_rep.dtype), "dynamics_cuda_mlp_dtype": "torch.bfloat16 under source autocast",
            "versions": {"torch": str(torch.__version__), "cuda": torch.version.cuda,
                         "mujoco": mujoco.__version__, "warp": warp.__version__},
            "normalization_statistics": stat, "original_fixture_loss": loss_value.item(), "native_repeat_rep_max": repeat_rep_max, "native_repeat_aux_max": repeat_aux_max,
            "action_gradient_norm": action_gradient.norm().item(),
            "actor_gradient_norm": probe["actor_grad"].norm().item(),
            "body_position_error_cm": {str(h): positional_error[h].mean().item() * 100 for h in (1, 8, 32)},
            "reference_frames": fixture["motion_frames"][0].tolist(), "checkpoint_hashes": checkpoint_hashes,
            "fixture_sha256": sha256(out / "fixture.pt"), "runner": asdict(runner),
        }
        (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps({key: summary[key] for key in ("status", "dimensions", "model_parameter_count",
                         "original_fixture_loss", "action_gradient_norm", "actor_gradient_norm")}, indent=2))
    finally:
        env.close()


if __name__ == "__main__":
    main()
