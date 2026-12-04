"""Reset-and-replay on the actual SuperMimic MuJoCo Warp environment."""

import json
from pathlib import Path

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg
from mjlab.utils.torch import configure_torch_backends
import mujoco_warp as mjw
import torch
import warp as wp

import supermimic.tasks
from supermimic.representations import extract_actor_goal
from supermimic.runners.supermimic_runner import SuperMimicRunnerCfg, build_actor, build_world_model
from supermimic.tasks.task_spec import build_actor_obs_td


ROOT = Path(__file__).resolve().parents[2]
SIM_FIELDS = ("qpos", "qvel", "act", "ctrl", "time", "qacc_warmstart",
              "qfrc_applied", "xfrc_applied", "act_dot", "mocap_pos", "mocap_quat",
              "eq_active", "userdata", "nefc", "solver_niter")


class DeterministicReplay:
    def __init__(self, size, paths, seed, deterministic, continuous=False):
        config = json.loads((ROOT / "configs/e00.json").read_text())
        source = Path(config["source"])
        configure_torch_backends()
        torch.manual_seed(seed)
        cfg = load_env_cfg(config["task"], play=True)
        cfg.scene.num_envs = size
        cfg.seed = seed
        cfg.observations["actor"].enable_corruption = False
        cfg.commands["motion"].motion_file = [str((source / p).resolve()) for p in paths]
        self.env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=config["device"]))
        self.base = self.env.unwrapped
        self.cmd = self.base.command_manager.get_term("motion")
        self.ids = torch.arange(size, device=self.env.device)
        if deterministic:
            self.base.sim.wp_model.opt.deterministic = int(mjw.DeterminismType.ALL)
            self.base.sim.create_graph()
        self.continuous = continuous
        self.runner = SuperMimicRunnerCfg(representation="maxcoord", actor_obs="proprio", history_length=10)
        self.wm = build_world_model(self.runner, self.env, self.env.device)
        check = ROOT / "checkpoints"
        self.wm.load_bundle(torch.load(check / "world_model.pt", map_location=self.env.device, weights_only=True))
        self.wm.dynamics.eval().requires_grad_(False)
        self.actor = build_actor(self.runner, self.wm, self.env.device).eval().requires_grad_(False)
        self.actor.load_state_dict(torch.load(check / "actor.pt", map_location=self.env.device, weights_only=True))
        self.contact = self.base.sim.wp_data.contact
        self.slots = torch.arange(len(wp.to_torch(self.contact.worldid)), device=self.env.device)

    def reset(self, frames, seed):
        self.base.common_step_counter = 0
        self.base._sim_step_counter = 0
        self.base.reset(seed=seed)
        times = torch.as_tensor(frames, device=self.env.device, dtype=torch.long)
        self.cmd.set_time_steps(self.ids, times)
        self.cmd._write_reference_state_to_sim(self.ids, self.cmd.body_pos_w[:, 0], self.cmd.body_quat_w[:, 0],
                                              self.cmd.body_lin_vel_w[:, 0], self.cmd.body_ang_vel_w[:, 0],
                                              self.cmd.joint_pos, self.cmd.joint_vel)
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
        key = (torch.minimum(geom[:, 0], geom[:, 1]) + 1)*131 + torch.maximum(geom[:, 0], geom[:, 1]) + 1
        result = []
        for val in (torch.ones_like(key), key, key.square()):
            result.append(torch.zeros_like(self.ids).scatter_add_(0, world, torch.where(active, val, 0)))
        return torch.stack(result, dim=-1)

    def snapshot(self, obs, contacts=True):
        sim = self.base.sim.wp_data
        buffers = {}
        for name in SIM_FIELDS:
            field = getattr(sim, name, None)
            if isinstance(field, wp.array) and field.size:
                buffers[name] = wp.to_torch(field).clone()
        manager = self.base.action_manager
        return buffers | {
            "full": obs["full_state"].clone(), "actor": obs["actor"].clone(),
            "goal": obs["goal"].clone(), "phase": self.cmd.time_steps.clone(),
            "action": manager.action.clone(), "prev_action": manager.prev_action.clone(),
            "prev_prev_action": manager.prev_prev_action.clone(),
            "episode_length": self.base.episode_length_buf.clone(),
        } | ({"contact_signature": self.contacts()} if contacts else {})

    def actor_step(self, obs, history, context):
        rep = self.wm.representation
        sensor = rep.compute_actor_sensor(rep.represent(obs["full_state"]), context, sim_actor_obs=obs["actor"])
        history = (sensor[:, None].repeat(1, self.actor.history_length, 1) if history is None
                   else torch.cat((history[:, 1:], sensor[:, None]), dim=1))
        action = self.actor(build_actor_obs_td({"motion": extract_actor_goal(obs["goal"])}, history))
        return action, history

    def close(self):
        self.env.close()
