"""Calibrate replay repeatability on pilot scenes, then verify held-out scenes."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import time

import torch
import warp as wp

from replay import DeterministicReplay


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


@torch.no_grad()
def run(sim, frames, seed, cfg, prior=None):
    obs = sim.reset(frames, seed)
    context = sim.wm.sim_context.read(sim.base)
    history = None
    trace = []
    actions = []
    torch.cuda.synchronize(); start = sim.snapshot(obs)
    for t in range(cfg["prefix"] + max(cfg["horizons"])):
        if prior is None:
            a, history = sim.actor_step(obs, history, context)
        else:
            a = prior[t]
        actions.append(a.clone())
        obs, reward, done, _ = sim.env.step(a)
        if sim.serialized:
            torch.cuda.synchronize()
        trace.append(sim.snapshot(obs) | {"reward": reward.clone(), "done": done.clone(), "input": a.clone()})
    return start, trace, torch.stack(actions), context


def compare(base, other, cfg, repeat):
    astart, atrace, _, actx = base
    bstart, btrace, _, bctx = other
    rows = []
    field_groups = {"state": ("qpos", "qvel", "act", "act_dot", "ctrl", "qfrc_applied", "xfrc_applied",
                              "time", "full", "actor", "goal", "mocap_pos", "mocap_quat", "userdata"),
                    "warmstart": ("qacc_warmstart",), "reward": ("reward",)}
    initial = {key: (int((astart[key] != bstart[key]).sum().item()) if not astart[key].is_floating_point()
                     else (astart[key] - bstart[key]).abs().max().item())
               for key in astart}
    initial["sim_context"] = (actx-bctx).abs().max().item()
    for h in cfg["horizons"]:
        for lane in range(len(actx)):
            left = atrace[: cfg["prefix"]+h]
            right = btrace[: cfg["prefix"]+h]
            row = {"repeat": repeat, "lane": lane, "horizon": h}
            for group, keys in field_groups.items():
                row[group] = max((torch.stack([v[k][lane] for v in left]) -
                                  torch.stack([v[k][lane] for v in right])).abs().max().item()
                                 for k in keys if k in left[0])
            for k in ("contact_signature", "phase", "episode_length", "done", "input", "action", "prev_action",
                      "prev_prev_action", "nefc", "solver_niter", "eq_active"):
                if k in left[0]:
                    a = torch.stack([v[k][lane] for v in left])
                    b = torch.stack([v[k][lane] for v in right])
                    row[k + "_mismatch"] = int((a != b).any().item())
            sig = torch.stack([astart['contact_signature'][lane]] + [v['contact_signature'][lane] for v in left])[cfg['prefix']:]
            phases = torch.stack([astart['phase'][lane]] + [v['phase'][lane] for v in left])[cfg['prefix']:]
            row["contact_changed"] = bool((sig[1:] != sig[:-1]).any().item())
            row["phase_reset"] = bool((phases[1:] != phases[:-1] + 1).any().item())
            rows.append(row)
    return rows, initial


def replay_bank(sim, frames, seed, cfg, new_sim=None):
    base = run(sim, frames, seed, cfg)
    rows, initials = [], []
    for index in range(cfg["repeats"]):
        if new_sim is None:
            other = run(sim, frames, seed, cfg, base[2])
        else:
            branch = new_sim()
            try:
                other = run(branch, frames, seed, cfg, base[2])
            finally:
                branch.close()
        for lane in range(len(frames)):
            for t, (a, b) in enumerate(zip(base[1], other[1]), 1):
                q = float((a['qvel'][lane] - b['qvel'][lane]).abs().max())
                contact = bool((a['contact_signature'][lane] != b['contact_signature'][lane]).any())
                phase = bool(a['phase'][lane] != b['phase'][lane])
                if q > 1e-6 or contact or phase:
                    print('first_branch_divergence', index+1, lane, frames[lane], t, q, contact, phase, flush=True)
                    break
        data, initial = compare(base, other, cfg, index + 1)
        rows.extend(data)
        initials.append(initial)
    return rows, initials, base


def stats(rows, initial):
    return {k: max(r[k] for r in rows) for k in ("state", "warmstart", "reward")} | {
        "discrete_mismatches": sum(int(v) for r in rows for k, v in r.items() if k.endswith("_mismatch")),
        "initial_max": max(v for run in initial for v in run.values()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument('--fresh', action='store_true')
    parser.add_argument('--eager', action='store_true')
    args = parser.parse_args()
    cfg = json.loads((HERE / "protocol.json").read_text())
    def factory():
        env = DeterministicReplay(cfg['lanes'], cfg['files'], cfg['model_seed'], args.deterministic)
        env.serialized = args.fresh or args.eager
        if args.eager:
            env.base.sim.use_cuda_graph = False
        return env
    sim = factory()
    domain = 'eager_aligned_stream' if args.eager else ('fresh_deterministic' if args.fresh else ('deterministic' if args.deterministic else 'native'))
    try:
        pilot_frames = (cfg["pilot_frames"] * cfg["lanes"])[:cfg["lanes"]]
        stream = wp.stream_from_torch(torch.cuda.current_stream())
        with wp.ScopedStream(stream):
            pilot, initial, _ = replay_bank(sim, pilot_frames, cfg['pilot_seed'], cfg, factory if args.fresh else None)
        with (HERE / f'pilot_{domain}_by_horizon.csv').open('w', newline='') as handle:
            writer = csv.DictWriter(handle, list(pilot[0]))
            writer.writeheader()
            writer.writerows(pilot)
        noise = stats(pilot, initial)
        thresholds = {k: max(cfg["floor"][k], noise[k]*cfg["noise_multiplier"]) for k in cfg["floor"]}
        gate = {"domain": domain, "pilot": noise, "thresholds": thresholds,
                "warp_determinism": int(sim.base.sim.wp_model.opt.deterministic),
                "fields": sorted(initial[0]), "protocol_sha256": hashlib.sha256((HERE/"protocol.json").read_bytes()).hexdigest()}
        (HERE / f"pilot_{domain}.json").write_text(json.dumps(gate, indent=2))
        if (noise["discrete_mismatches"] or noise["initial_max"] > cfg["cap"]["state"]
                or any(thresholds[k] > cfg["cap"][k] for k in thresholds)):
            raise RuntimeError(f"Independent {domain} replay pilot failed: {gate}")
        path = HERE / "frozen_acceptance.json"
        if path.exists() and json.loads(path.read_text()) != gate:
            raise RuntimeError("Formal replay protocol was already frozen with different calibration")
        if not path.exists():
            path.write_text(json.dumps(gate, indent=2))
        with wp.ScopedStream(stream):
            formal, initials, base = replay_bank(sim, cfg['formal_frames'], cfg['formal_seed'], cfg, factory if args.fresh else None)
        for row in formal:
            row["frame"] = cfg["formal_frames"][row["lane"]]
            row["passed"] = (all(row[group] <= value for group, value in thresholds.items())
                             and not any(v for k, v in row.items() if k.endswith("_mismatch")))
        with (ROOT / "reports/E02_A_replay_validation.csv").open("w", newline="") as out:
            writer = csv.DictWriter(out, list(formal[0]))
            writer.writeheader()
            writer.writerows(formal)
        torch.save({"start": {k:v.cpu() for k,v in base[0].items()}, "actions": base[2].cpu(),
                    "context": base[3].cpu(), "seed": cfg["formal_seed"], "frames": cfg["formal_frames"],
                    "full_trace": torch.stack([step["full"] for step in base[1]]).cpu(),
                    "contact_trace": torch.stack([step["contact_signature"] for step in base[1]]).cpu(),
                    "reward_trace": torch.stack([step["reward"] for step in base[1]]).cpu()},
                   HERE / "replay_trace.pt")
        measured = stats(formal, initials)
        passed = (all(row["passed"] for row in formal) and measured["initial_max"] <= thresholds["state"]
                  and any(r["contact_changed"] for r in formal) and any(r["phase_reset"] for r in formal)
                  and any(not r["contact_changed"] for r in formal))
        summary = gate | {"formal": measured, "rows": len(formal), "passed": passed,
                          "contact_switch_rows": sum(r["contact_changed"] for r in formal),
                          "reference_switch_rows": sum(r["phase_reset"] for r in formal),
                          "initial_field_errors": initials}
        (HERE / "status.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=2))
        if not passed:
            raise RuntimeError("E02-A formal repeatability gate failed")
    finally:
        sim.close()


if __name__ == "__main__":
    started = time.perf_counter()
    main()
    print("seconds", time.perf_counter()-started)

