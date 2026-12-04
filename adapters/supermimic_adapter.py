"""Build the installed SuperMimic modules and validate their provenance."""

from pathlib import Path

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg
from mjlab.utils.torch import configure_torch_backends
import torch

import supermimic.tasks
from supermimic.envs.world_model_env import WorldModelEnv
from supermimic.learners.wm_learner import WorldModelLearner
from supermimic.models import build_mlp
from supermimic.runners.supermimic_runner import SuperMimicRunnerCfg, build_actor, build_world_model


def load_original(config):
    configure_torch_backends()
    torch.manual_seed(config["seed"])
    device = config["device"]
    source = Path(config["source"])
    assert Path(supermimic.tasks.__file__).resolve().is_relative_to(source.resolve())
    checkpoint = source / config["checkpoint"]
    cfg = load_env_cfg(config["task"], play=True)
    cfg.scene.num_envs = config["samples"]
    cfg.seed = config["seed"]
    cfg.observations["actor"].enable_corruption = False
    cfg.commands["motion"].motion_file = [str((source / config["motion"]).resolve())]
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=device))
    runner = SuperMimicRunnerCfg(
        representation=config["representation"],
        actor_obs=config["actor_obs"],
        history_length=config["history_length"],
    )
    wm = build_world_model(runner, env, device)
    wm.load_bundle(torch.load(checkpoint / "world_model.pt", map_location=device, weights_only=True))
    wm.dynamics.eval().requires_grad_(False)
    actor = build_actor(runner, wm, device).eval()
    actor.load_state_dict(torch.load(checkpoint / "actor.pt", map_location=device, weights_only=True))
    critic = build_mlp(wm.representation.rep_state_dim + wm.num_goals + wm.sim_context.output_dim,
                       runner.critic_hidden_dims, output_dim=1).to(device).eval().requires_grad_(False)
    critic.load_state_dict(torch.load(checkpoint / "critic.pt", map_location=device, weights_only=True))
    loss = WorldModelLearner(wm.dynamics, wm.representation, runner.wm, device)
    return env, runner, wm, actor, critic, loss


def original_imagination(env, runner, wm, actor, dynamics):
    return WorldModelEnv(dynamics, wm.representation, env, actor.task_specs[:1],
                         runner.history_length, runner.termination_softness)
