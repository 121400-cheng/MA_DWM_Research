"""R3 & R4: Closed-loop residual parameterization, SNR gate, smooth gradient & real-sim descent validation."""

import csv
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import torch
import warp as wp

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "E02_A"))
sys.path.insert(0, str(HERE))

from models.graph_interaction import GraphInteractionModel
from models.multi_agent_world_model import MultiAgentWorldModel
from models.single_agent_world_model import PhysicalState, SingleAgentWorldModel
from r1_solver_diagnosis import ConfigurableReplay
from revised_reward import rollout_value_revised
from snapshot import SimulatorSnapshot
from supermimic.tasks.task_spec import build_actor_obs_td


def build_team_frames(formal_frames, num_teams=12, num_agents=3):
    """Build B=12 distinct 3-agent teams covering all 16 formal frames."""
    flat = []
    for b in range(num_teams):
        for n in range(num_agents):
            flat.append(formal_frames[(b + n * 5) % len(formal_frames)])
    return flat


def formation_offsets(device, dtype, num_teams, num_agents=3):
    base = torch.tensor(
        [[0.0, 0.0, 0.0], [0.0, 0.8, 0.0], [0.0, 1.6, 0.0]], device=device, dtype=dtype
    )
    return base.unsqueeze(0).expand(num_teams, num_agents, 3)


def advance_motion_times(motion_times, ends):
    nxt = motion_times + 1
    pos = torch.searchsorted(ends, nxt).clamp(max=ends.numel() - 1)
    at_end = ends[pos] == nxt
    return torch.where(at_end, motion_times, nxt)


class ClosedLoopEvaluator:
    """Single-instance snapshot-restored real simulator + differentiable closed-loop world model."""

    def __init__(self, cfg, frames, num_teams=12, num_agents=3, stability_lambda=0.5):
        self.cfg = cfg
        self.frames = frames
        self.num_teams = num_teams
        self.num_agents = num_agents
        self.stability_lambda = stability_lambda
        self.sim = ConfigurableReplay(
            len(frames), cfg["files"], cfg["model_seed"], iterations=10, ls_iterations=20
        )
        self.device = self.sim.env.device
        self.rep_mod = self.sim.wm.representation
        self.graph = GraphInteractionModel(
            self.rep_mod.num_bodies, cfg["task"]["sigma_m"]
        ).to(self.device)
        self.single = SingleAgentWorldModel(
            self.sim.wm.dynamics, self.sim.wm.sim_context.output_dim
        )
        self.multi = MultiAgentWorldModel(self.single, relations=self.graph)
        self.form_off = formation_offsets(self.device, torch.float32, num_teams, num_agents)

        # Warmup prefix (6 steps) and capture post-prefix SimulatorSnapshot
        with torch.no_grad():
            stream = wp.stream_from_torch(torch.cuda.current_stream())
            with wp.ScopedStream(stream):
                obs = self.sim.reset(frames, cfg["formal_seed"])
                self.context_flat = self.sim.wm.sim_context.read(self.sim.base).clone()
                self.context = self.context_flat.reshape(num_teams, num_agents, -1)
                history = None
                last_action = None
                for _ in range(cfg["prefix"]):
                    a, history = self.sim.actor_step(obs, history, self.context_flat)
                    last_action = a.clone()
                    obs, _, _, _ = self.sim.env.step(a)
                    torch.cuda.synchronize()

                self.snapshot = SimulatorSnapshot(self.sim)
                self.history0 = history.clone()
                self.prev_action = last_action.reshape(num_teams, num_agents, -1).clone()
                self.motion_times0 = self.sim.cmd.time_steps.clone()
                self.init_contact = self.sim.contacts().clone()

                self.rep0 = self.rep_mod.represent(obs["full_state"]).reshape(
                    num_teams, num_agents, -1
                ).clone()
                self.aux0_local = self.rep_mod.extract_aux_state(obs["full_state"]).reshape(
                    num_teams, num_agents, 7
                ).clone()
                self.aux0_world = torch.cat(
                    (self.aux0_local[..., :3] + self.form_off, self.aux0_local[..., 3:]), dim=-1
                )
                ref_vel0 = self.sim.cmd.body_lin_vel_w[:, 0].reshape(num_teams, num_agents, 3).clone()
                self.reference = torch.cat((self.aux0_world[..., :3], ref_vel0), dim=-1)
                self.ref_root_z = self.aux0_world[..., 2].unsqueeze(0).clone()
                q0 = self.aux0_world[..., 3:7]
                self.ref_gravity_z = (2.0 * (q0[..., 1:3].square().sum(-1)) - 1.0).unsqueeze(0).clone()

    @torch.no_grad()
    def eval_real_sim(self, max_h, residual=None, horizons=None, team=True, stability_lambda=None):
        """Restore post-prefix snapshot and run closed-loop residual rollout on MuJoCo Warp."""
        if horizons is None:
            horizons = [max_h]
        if stability_lambda is None:
            stability_lambda = self.stability_lambda

        stream = wp.stream_from_torch(torch.cuda.current_stream())
        with wp.ScopedStream(stream):
            obs = self.snapshot.restore()
            history = self.history0.clone()
            prev_contact = self.init_contact.clone()

            traj_rep = [self.rep0]
            traj_aux = [self.aux0_world]
            actions_list = []
            contact_changed = torch.zeros(self.num_teams, max_h, dtype=torch.bool, device=self.device)
            falls = torch.zeros(self.num_teams, max_h, dtype=torch.bool, device=self.device)
            res_dev = residual.to(self.device) if residual is not None else None

            for t in range(max_h):
                a_base, history = self.sim.actor_step(obs, history, self.context_flat)
                if res_dev is not None and t < res_dev.shape[0]:
                    delta_t = res_dev[t].reshape(len(self.frames), -1).clamp(
                        -self.cfg["residual_max_inf"], self.cfg["residual_max_inf"]
                    )
                    a = a_base + delta_t
                else:
                    a = a_base
                actions_list.append(a.reshape(self.num_teams, self.num_agents, -1).clone())
                obs, _, _, _ = self.sim.env.step(a)
                torch.cuda.synchronize()

                cur_contact = self.sim.contacts()
                c_diff = (cur_contact != prev_contact).any(-1).reshape(
                    self.num_teams, self.num_agents
                ).any(-1)
                contact_changed[:, t] = c_diff
                prev_contact = cur_contact

                term_mgr = self.sim.base.termination_manager
                fell = (
                    term_mgr._term_dones["anchor_pos"] | term_mgr._term_dones["anchor_ori"]
                ).reshape(self.num_teams, self.num_agents).any(-1)
                falls[:, t] = fell

                rep_t = self.rep_mod.represent(obs["full_state"]).reshape(
                    self.num_teams, self.num_agents, -1
                )
                aux_local = self.rep_mod.extract_aux_state(obs["full_state"]).reshape(
                    self.num_teams, self.num_agents, 7
                )
                aux_world = torch.cat((aux_local[..., :3] + self.form_off, aux_local[..., 3:]), dim=-1)
                traj_rep.append(rep_t)
                traj_aux.append(aux_world)

            full_rep = torch.stack(traj_rep)
            full_aux = torch.stack(traj_aux)
            full_act = torch.stack(actions_list)

            returns_by_h = {}
            comps_by_h = {}
            contact_by_h = {}
            fall_by_h = {}
            for h in horizons:
                sub_traj = PhysicalState(full_rep[: h + 1], full_aux[: h + 1])
                val, comps = rollout_value_revised(
                    self.graph,
                    sub_traj,
                    full_act[:h],
                    self.prev_action,
                    self.reference,
                    self.cfg["task"],
                    team=team,
                    stability_lambda=stability_lambda,
                    weight_mode="reference",
                    ref_root_z=self.ref_root_z,
                    ref_gravity_z=self.ref_gravity_z,
                    return_components=True,
                )
                returns_by_h[h] = val.cpu()
                comps_by_h[h] = {k: v.cpu() for k, v in comps.items()}
                contact_by_h[h] = contact_changed[:, :h].any(-1).cpu()
                fall_by_h[h] = falls[:, :h].any(-1).cpu()
            return returns_by_h, comps_by_h, contact_by_h, fall_by_h

    def wm_rollout_value(self, delta, team=True, stability_lambda=None):
        """Differentiable closed-loop residual rollout inside MultiAgentWorldModel."""
        if stability_lambda is None:
            stability_lambda = self.stability_lambda
        h = delta.shape[0]
        motion = self.sim.cmd.motion
        ends = motion.motion_ends

        state_local = PhysicalState(self.rep0, self.aux0_local)
        history = self.history0
        m_times = self.motion_times0
        traj_rep = [self.rep0]
        traj_aux_world = [self.aux0_world]
        actions_list = []

        for t in range(h):
            _, actor_goal = self.rep_mod.compute_wm_goal(
                motion, m_times, state_local.aux.reshape(self.num_teams * self.num_agents, 7)
            )
            a_base = self.sim.actor(build_actor_obs_td({"motion": actor_goal}, history))
            a_t = a_base.reshape(self.num_teams, self.num_agents, 29) + delta[t]
            actions_list.append(a_t)

            state_local = self.multi.step(state_local, a_t, self.context)
            aux_w = torch.cat(
                (state_local.aux[..., :3] + self.form_off, state_local.aux[..., 3:]), dim=-1
            )
            traj_rep.append(state_local.rep)
            traj_aux_world.append(aux_w)

            rep_flat = state_local.rep.reshape(self.num_teams * self.num_agents, -1)
            aux_flat = state_local.aux.reshape(self.num_teams * self.num_agents, 7)
            j_state = self.rep_mod.joint_state(rep_flat)
            next_sensor = self.rep_mod.compute_actor_sensor(
                rep_flat,
                self.context_flat,
                aux_state=aux_flat,
                joint_state=j_state,
                last_action=a_t.reshape(self.num_teams * self.num_agents, 29),
                noisy=False,
            )
            history = torch.cat((history[:, 1:], next_sensor.unsqueeze(1)), dim=1)
            m_times = advance_motion_times(m_times, ends)

        traj_w = PhysicalState(torch.stack(traj_rep), torch.stack(traj_aux_world))
        act_seq = torch.stack(actions_list)
        return rollout_value_revised(
            self.graph,
            traj_w,
            act_seq,
            self.prev_action,
            self.reference,
            self.cfg["task"],
            team=team,
            stability_lambda=stability_lambda,
            weight_mode="reference",
            ref_root_z=self.ref_root_z,
            ref_gravity_z=self.ref_gravity_z,
        )

    def close(self):
        self.sim.close()


def main():
    t0 = time.perf_counter()
    cfg = json.loads((HERE / "protocol.json").read_text())
    num_teams = 12
    num_agents = 3
    horizons = cfg["r4_horizons"]
    max_h = max(horizons)
    frames = build_team_frames(cfg["formal_frames"], num_teams=num_teams, num_agents=num_agents)
    stability_lambda = 0.5

    ev = ClosedLoopEvaluator(cfg, frames, num_teams=num_teams, num_agents=num_agents, stability_lambda=stability_lambda)
    try:
        print("=== Step 1: Zero-perturbation baseline (3 repeats for SNR noise floor) ===", flush=True)
        base0, _, contact0, fall0 = ev.eval_real_sim(max_h, residual=None, horizons=horizons)
        base1, _, _, _ = ev.eval_real_sim(max_h, residual=torch.zeros(max_h, num_teams, num_agents, 29), horizons=horizons)
        base2, _, _, _ = ev.eval_real_sim(max_h, residual=torch.zeros(max_h, num_teams, num_agents, 29), horizons=horizons)
        noise_floor = {
            h: float(max((base0[h] - base1[h]).abs().max(), (base0[h] - base2[h]).abs().max()))
            for h in horizons
        }
        print("Zero-perturbation J_sim noise floor:", json.dumps(noise_floor, indent=2), flush=True)

        print("=== Step 2: Closed-loop world-model BPTT gradients G1 ===", flush=True)
        g1_by_h = {}
        j_wm0_by_h = {}
        for h in horizons:
            delta = torch.zeros(h, num_teams, num_agents, 29, device=ev.device, requires_grad=True)
            j_wm = ev.wm_rollout_value(delta, team=True, stability_lambda=stability_lambda)
            (grad_delta,) = torch.autograd.grad(j_wm.sum(), delta)
            g1_by_h[h] = grad_delta.detach().cpu()
            j_wm0_by_h[h] = j_wm.detach().cpu()
            gn = g1_by_h[h].reshape(h, num_teams, -1).norm(dim=(0, 2)).mean().item()
            print(
                f"H={h:2d}: mean J_sim0={base0[h].mean():.4f}, mean J_wm0={j_wm0_by_h[h].mean():.4f}, mean ||G1||={gn:.4f}",
                flush=True,
            )

        print("=== Step 3: SNR Gate + Random Direction Smooth Derivatives ===", flush=True)
        gen = torch.Generator().manual_seed(cfg["formal_seed"] + 101)
        snr_rows = []
        rand_dir_derivs = {h: [] for h in horizons}
        sigmas = [0.01, 0.03, 0.06]
        for sigma in sigmas:
            k_reps = 6 if sigma == 0.03 else 2
            diffs_by_h = {h: [] for h in horizons}
            for _ in range(k_reps):
                xi = torch.randn(max_h, num_teams, num_agents, 29, generator=gen)
                pert = (sigma * xi).clamp(-cfg["residual_max_inf"], cfg["residual_max_inf"])
                jp, _, _, _ = ev.eval_real_sim(max_h, residual=pert, horizons=horizons)
                jm, _, _, _ = ev.eval_real_sim(max_h, residual=-pert, horizons=horizons)
                for h in horizons:
                    diffs_by_h[h].append((jp[h] - jm[h]).abs())
                    if sigma == 0.03:
                        step_norm = pert[:h].reshape(h, num_teams, -1).norm(dim=(0, 2))
                        rand_dir_derivs[h].append((jp[h] - jm[h]) / (2.0 * step_norm))
            for h in horizons:
                sig_mag = float(torch.stack(diffs_by_h[h]).mean())
                nf = max(noise_floor[h], 1e-12)
                snr = sig_mag / nf
                snr_rows.append(
                    {
                        "horizon": h,
                        "sigma": sigma,
                        "zero_pert_noise_max": noise_floor[h],
                        "mean_abs_signal": sig_mag,
                        "snr": snr,
                        "snr_passed": snr >= cfg["snr_min"],
                    }
                )

        print("=== Step 4: Real-Sim Line Search along +G1 vs Random & Directional Smooth Deriv ===", flush=True)
        alphas = [0.01, 0.03, 0.06, 0.10]
        descent_rows = []
        horizon_summary = []

        for h in horizons:
            g1 = g1_by_h[h]
            g1_l2 = g1.reshape(h, num_teams, -1).norm(dim=(0, 2)).clamp_min(1e-12)
            g1_linf = g1.abs().reshape(h, num_teams, -1).amax(dim=(0, 2)).clamp_min(1e-12)
            u_linf = g1 / g1_linf.reshape(1, num_teams, 1, 1)

            # Symmetric smooth directional derivative along +G1 (L_inf = 0.02 rad)
            eps_dir = 0.02
            step_dir = eps_dir * u_linf
            step_l2_norm = step_dir.reshape(h, num_teams, -1).norm(dim=(0, 2))
            jp, _, _, _ = ev.eval_real_sim(h, residual=step_dir, horizons=[h])
            jm, _, _, _ = ev.eval_real_sim(h, residual=-step_dir, horizons=[h])
            d_sim = (jp[h] - jm[h]) / (2.0 * step_l2_norm)
            d_wm = g1_l2
            dir_sign_agree = float((d_sim > 0).float().mean())
            dir_ratio_med = float((d_sim / d_wm.clamp_min(1e-8)).median())
            rand_rms = float(torch.stack(rand_dir_derivs[h]).square().mean().sqrt())
            dim_h = h * num_agents * 29
            est_g_true_norm = math.sqrt(dim_h) * max(rand_rms, 1e-12)
            est_cos = float((d_sim.mean() / est_g_true_norm).clamp(-1.0, 1.0))

            # Line search along +G1
            best_improv_g1 = torch.full((num_teams,), -1e9)
            best_alpha_g1 = torch.zeros(num_teams)
            improv_by_alpha = {}
            fall_by_alpha = {}
            for alpha in alphas:
                j_step, _, _, f_step = ev.eval_real_sim(h, residual=alpha * u_linf, horizons=[h])
                improv = j_step[h] - base0[h]
                improv_by_alpha[alpha] = improv
                fall_by_alpha[alpha] = f_step[h]
                better = improv > best_improv_g1
                best_improv_g1 = torch.where(better, improv, best_improv_g1)
                best_alpha_g1 = torch.where(better, torch.full_like(best_alpha_g1, alpha), best_alpha_g1)

            # Random direction control (matched L_inf = 0.03)
            r_vec = torch.randn(h, num_teams, num_agents, 29, generator=gen)
            r_linf = r_vec.abs().reshape(h, num_teams, -1).amax(dim=(0, 2)).clamp_min(1e-12)
            j_rand, _, _, f_rand = ev.eval_real_sim(
                h, residual=0.03 * (r_vec / r_linf.reshape(1, num_teams, 1, 1)), horizons=[h]
            )
            improv_rand = j_rand[h] - base0[h]

            for b in range(num_teams):
                descent_rows.append(
                    {
                        "horizon": h,
                        "team_id": b,
                        "contact_switch": bool(contact0[h][b].item()),
                        "j_sim_base": float(base0[h][b]),
                        "j_wm_base": float(j_wm0_by_h[h][b]),
                        "d_wm": float(d_wm[b]),
                        "d_sim": float(d_sim[b]),
                        "dir_positive": bool(d_sim[b] > 0),
                        "improv_g1_001": float(improv_by_alpha[0.01][b]),
                        "improv_g1_003": float(improv_by_alpha[0.03][b]),
                        "improv_g1_006": float(improv_by_alpha[0.06][b]),
                        "improv_g1_010": float(improv_by_alpha[0.10][b]),
                        "best_improv_g1": float(best_improv_g1[b]),
                        "best_alpha_g1": float(best_alpha_g1[b]),
                        "improv_rand_003": float(improv_rand[b]),
                        "fall_g1_003": bool(fall_by_alpha[0.03][b]),
                        "fall_g1_010": bool(fall_by_alpha[0.10][b]),
                        "fall_rand_003": bool(f_rand[h][b]),
                    }
                )

            c_mask = contact0[h]
            nc_mask = ~c_mask
            h_sum = {
                "horizon": h,
                "zero_pert_noise": noise_floor[h],
                "snr_at_003": next(r["snr"] for r in snr_rows if r["horizon"] == h and r["sigma"] == 0.03),
                "dir_sign_agreement": dir_sign_agree,
                "dir_deriv_ratio_median": dir_ratio_med,
                "est_smooth_cosine": est_cos,
                "g1_linesearch_improve_rate": float((best_improv_g1 > 0).float().mean()),
                "g1_alpha003_improve_rate": float((improv_by_alpha[0.03] > 0).float().mean()),
                "rand_alpha003_improve_rate": float((improv_rand > 0).float().mean()),
                "g1_best_mean_improv": float(best_improv_g1.mean()),
                "g1_alpha003_mean_improv": float(improv_by_alpha[0.03].mean()),
                "rand_alpha003_mean_improv": float(improv_rand.mean()),
                "contact_switch_teams": int(c_mask.sum()),
                "g1_ls_rate_contact": float((best_improv_g1[c_mask] > 0).float().mean()) if c_mask.any() else None,
                "g1_ls_rate_no_contact": float((best_improv_g1[nc_mask] > 0).float().mean()) if nc_mask.any() else None,
                "fall_rate_g1_003": float(fall_by_alpha[0.03].float().mean()),
                "fall_rate_g1_010": float(fall_by_alpha[0.10].float().mean()),
            }
            horizon_summary.append(h_sum)
            print(f"H={h:2d} summary: {json.dumps(h_sum)}", flush=True)

        with (HERE / "r4_snr_gate.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(snr_rows[0].keys()))
            w.writeheader()
            w.writerows(snr_rows)
        with (HERE / "r4_descent_by_team.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(descent_rows[0].keys()))
            w.writeheader()
            w.writerows(descent_rows)

        trusted = [
            r["horizon"]
            for r in horizon_summary
            if r["g1_linesearch_improve_rate"] >= 0.75 and r["dir_sign_agreement"] >= 0.75
        ]
        summary = {
            "protocol_sha256": hashlib.sha256((HERE / "protocol.json").read_bytes()).hexdigest(),
            "num_teams": num_teams,
            "num_agents": num_agents,
            "stability_lambda": stability_lambda,
            "all_snr_passed": all(r["snr_passed"] for r in snr_rows),
            "trusted_horizons": trusted,
            "max_trusted_horizon": max(trusted) if trusted else 0,
            "horizon_summary": horizon_summary,
            "elapsed_seconds": time.perf_counter() - t0,
        }
        (HERE / "r4_summary.json").write_text(json.dumps(summary, indent=2))
        print("=== R3-R4 COMPLETE ===", flush=True)
        print(json.dumps(summary, indent=2), flush=True)
    finally:
        ev.close()


if __name__ == "__main__":
    main()
