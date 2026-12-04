"""R2: Revised differentiable team reward with detached graph weights and stability/survival term."""

import torch


def stability_cost_from_aux(aux, ref_root_z, ref_gravity_z, config):
    """Smooth stability cost mirroring SuperMimic's height + torso-tilt soft termination.

    aux: [..., 7] (root_pos_w[3], root_quat_w[4] in wxyz)
    ref_root_z: [...] target pelvis height (m)
    ref_gravity_z: [...] target body-frame gravity z (typically ~ -1.0 for upright)
    """
    pos_thresh = config["anchor_pos_threshold"]
    ori_thresh = config["anchor_ori_threshold"]
    softness = config["termination_softness"]

    root_z = aux[..., 2]
    root_quat = aux[..., 3:7]
    # Smooth L1-like abs so gradient is well-defined at 0
    height_err = torch.sqrt((root_z - ref_root_z).square() + 1e-8)
    # Gravity's z in body frame is 2*(x^2 + y^2) - 1 for unit wxyz quaternion
    root_gravity_z = 2.0 * (root_quat[..., 1:3].square().sum(-1)) - 1.0
    tilt_err = torch.sqrt((root_gravity_z - ref_gravity_z).square() + 1e-8)

    norm_h = height_err / pos_thresh
    norm_t = tilt_err / ori_thresh
    # Smooth quadratic posture penalty + soft-termination survival penalty
    quad_cost = norm_h.square() + norm_t.square()
    # Smooth maximum via logsumexp-like softmax approximation (exact & differentiable everywhere)
    norm_max = 0.5 * (norm_h + norm_t + torch.sqrt((norm_h - norm_t).square() + 1e-6))
    term_prob = torch.sigmoid((norm_max - 1.0) / softness)
    return quad_cost + 2.0 * term_prob, term_prob


def rollout_value_revised(
    graph,
    trajectory,
    actions,
    previous_action,
    reference,
    config,
    team=True,
    stability_lambda=0.5,
    weight_mode="reference",
    ref_root_z=None,
    ref_gravity_z=None,
    return_components=False,
):
    """Compute revised discounted return over trajectory [H+1, B, N, *].

    Fixes over E01 task_reward.py:
    1. Uses fixed reference-formation adjacency weights (weight_mode='reference') so
       formation/consensus cannot be gamed by pushing high-error agents apart, while
       keeping autograd 100% consistent with true objective gradients (no semi-gradient bias).
    2. Adds explicit stability/survival penalty based on SuperMimic's height + tilt rules.
    """
    vel = graph.root_velocity(trajectory)  # [H+1, B, N, 3]
    speed = vel[1:, ..., :2] - vel.new_tensor((config["target_speed_m_s"], 0.0))
    track = speed.square().sum(-1).mean(-1)  # [H, B]

    increments = actions - torch.cat((previous_action.unsqueeze(0), actions[:-1]), dim=0)
    smoothness = increments.square().mean(dim=(-1, -2))  # [H, B]

    # Reference height & uprightness default to initial pelvis height & upright (-1.0)
    if ref_root_z is None:
        ref_root_z = trajectory.aux[0:1, ..., 2].detach()
    if ref_gravity_z is None:
        q0 = trajectory.aux[0:1, ..., 3:7].detach()
        ref_gravity_z = 2.0 * (q0[..., 1:3].square().sum(-1)) - 1.0

    stab_per_agent, term_prob = stability_cost_from_aux(
        trajectory.aux[1:], ref_root_z, ref_gravity_z, config
    )
    stability = stab_per_agent.mean(-1)  # [H, B]

    cost = (
        config["tracking_weight"] * track
        + config["smoothness_weight"] * smoothness
        + stability_lambda * stability
    )

    formation_seq = torch.zeros_like(track)
    consensus_seq = torch.zeros_like(track)
    if team:
        formation = []
        consensus = []
        ref_pos = reference[..., :3]
        ref_diff = ref_pos.unsqueeze(-3) - ref_pos.unsqueeze(-2)
        n_agents = ref_pos.shape[-2]
        off_diag = ~torch.eye(n_agents, dtype=torch.bool, device=ref_pos.device)
        ref_weight = (
            torch.exp(-ref_diff.square().sum(-1) / (graph.sigma**2)) * off_diag
        ).detach()
        for step in range(1, len(trajectory.aux)):
            state = type(trajectory)(trajectory.rep[step], trajectory.aux[step])
            relations = graph(state, reference=reference)
            if weight_mode == "reference":
                w = ref_weight
            elif weight_mode == "detach":
                w = relations.weight.detach()
            else:
                w = relations.weight
            pair_mass = w.sum((-2, -1)).clamp_min(1e-12)
            offset_error = relations.edge[..., :3] - relations.edge[..., 8:11]
            velocity_difference = relations.edge[..., 3:6]
            formation.append((w * offset_error.square().sum(-1)).sum((-2, -1)) / pair_mass)
            consensus.append((w * velocity_difference.square().sum(-1)).sum((-2, -1)) / pair_mass)
        formation_seq = torch.stack(formation)
        consensus_seq = torch.stack(consensus)
        cost = (
            cost
            + config["formation_weight"] * formation_seq
            + config["consensus_weight"] * consensus_seq
        )

    discounts = config["discount"] ** torch.arange(
        len(cost), device=cost.device, dtype=cost.dtype
    )
    total_return = -(cost * discounts.unsqueeze(-1)).sum(0)
    if not return_components:
        return total_return
    return total_return, {
        "track": track,
        "smoothness": smoothness,
        "stability": stability,
        "term_prob": term_prob,
        "formation": formation_seq,
        "consensus": consensus_seq,
    }
