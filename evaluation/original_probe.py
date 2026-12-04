"""Common inputs and original actor/critic rollout used for E00 and E01."""

import torch
from tensordict import TensorDict

from adapters.supermimic_adapter import original_imagination


def replay_start(data, samples):
    sensors = data["sensors"][0, :samples]
    history = data["actor_history"][0, :samples]
    return TensorDict(
        state=data["sim_full"][0, :samples],
        prev_action=data["initial_prev_action"][:samples],
        sim_ctx=data["context"][:samples],
        motion_time=data["motion_frames"][0, :samples],
        sensor_window=history,
        pad_mask=torch.arange(history.shape[1], device=sensors.device).expand(samples, -1)
        < history.shape[1] - 1,
        batch_size=[samples],
    )


def actor_probe(env, runner, wm, actor, critic, dynamics, dataset, seed, horizon):
    """Use the native imagined environment and actor-critic return semantics."""
    torch.manual_seed(seed)
    imagined = original_imagination(env, runner, wm, actor, dynamics)
    obs = imagined.reset(replay_start(dataset, 1))
    survival = 1.0
    total = 0.0
    trace = {key: [] for key in
             ("action", "history", "critic_input", "goal", "reward", "term", "rep", "aux")}
    for t in range(horizon):
        trace["history"].append(obs["history"].detach())
        trace["critic_input"].append(obs["critic"].detach())
        trace["goal"].append(obs["goal_motion"].detach())
        with torch.autocast("cuda", torch.bfloat16, enabled=obs.is_cuda):
            action = actor(obs).float()
        obs, reward, term = imagined.step(action)
        total = total + runner.policy.gamma**t * survival * reward
        survival = survival * (1 - term)
        for key, value in (("action", action), ("reward", reward), ("term", term),
                           ("rep", imagined.rep_state), ("aux", imagined.aux_state)):
            trace[key].append(value.detach())
    ceiling = imagined.max_step_reward / (1 - runner.policy.gamma)
    bootstrap = critic(obs["critic"]).clamp(max=ceiling).squeeze(-1)
    objective = (total + runner.policy.gamma**horizon * bootstrap * survival).mean()
    active_parameters = [param for name, param in actor.named_parameters()
                         if not name.startswith("encoders.velocity.")]
    gradients = torch.autograd.grad(objective, active_parameters)
    return {key: torch.stack(values) for key, values in trace.items()} | {
        "objective": objective.detach(), "actor_grad": torch.cat([g.detach().flatten() for g in gradients]),
    }
