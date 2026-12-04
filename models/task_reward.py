"""New E01 team task. Native SuperMimic reward is evaluated separately."""

import torch


def rollout_value(graph, trajectory, actions, previous_action, reference, config, team):
    vel = graph.root_velocity(trajectory)
    speed = vel[1:, ..., :2] - vel.new_tensor((config["target_speed_m_s"], 0.0))
    track = speed.square().sum(-1).mean(-1)
    increments = actions - torch.cat((previous_action.unsqueeze(0), actions[:-1]), dim=0)
    smoothness = increments.square().mean(dim=(-1, -2))
    cost = config["tracking_weight"] * track + config["smoothness_weight"] * smoothness
    if team:
        formation = []
        consensus = []
        for step in range(1, len(trajectory.aux)):
            state = type(trajectory)(trajectory.rep[step], trajectory.aux[step])
            relations = graph(state, reference=reference)
            pair_mass = relations.weight.sum((-2, -1)).clamp_min(1e-12)
            offset_error = relations.edge[..., :3] - relations.edge[..., 8:11]
            velocity_difference = relations.edge[..., 3:6]
            formation.append((relations.weight * offset_error.square().sum(-1)).sum((-2, -1)) / pair_mass)
            consensus.append((relations.weight * velocity_difference.square().sum(-1)).sum((-2, -1)) / pair_mass)
        cost = cost + config["formation_weight"] * torch.stack(formation) + config["consensus_weight"] * torch.stack(consensus)
    discounts = config["discount"] ** torch.arange(len(cost), device=cost.device, dtype=cost.dtype)
    return -(cost*discounts.unsqueeze(-1)).sum(0)

