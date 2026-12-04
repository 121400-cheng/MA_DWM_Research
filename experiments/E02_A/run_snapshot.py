"""Test explicit snapshot/restore after the original six-step prefix."""

import csv
import hashlib
import json
from pathlib import Path
import torch

from replay import DeterministicReplay
from run_replay import compare, stats
from snapshot import SimulatorSnapshot


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


@torch.no_grad()
def bank(sim, frames, seed, cfg):
    obs = sim.reset(frames, seed)
    context = sim.wm.sim_context.read(sim.base)
    history = None
    prefix = []
    for _ in range(cfg["prefix"]):
        a, history = sim.actor_step(obs, history, context)
        obs, *_ = sim.env.step(a)
        prefix.append(a.clone())
    snapshot = SimulatorSnapshot(sim)
    protocol = cfg | {"prefix":0}
    traces = []
    frozen_actions = []
    for repeat in range(cfg["repeats"]+1):
        obs = snapshot.restore()
        start = sim.snapshot(obs)
        trace = []
        local_history = history
        for t in range(max(cfg["horizons"])):
            if repeat == 0:
                action, local_history = sim.actor_step(obs, local_history, context)
                frozen_actions.append(action.clone())
            else:
                action = frozen_actions[t]
            obs, reward, done, _ = sim.env.step(action)
            torch.cuda.synchronize()
            trace.append(sim.snapshot(obs) | {"reward":reward.clone(),"done":done.clone(),"input":action.clone()})
        traces.append((start,trace,None,context))
    rows, initials = [], []
    for i, trajectory in enumerate(traces[1:],1):
        checks, initial = compare(traces[0], trajectory, protocol, i)
        rows.extend(row | {"frame": frames[row["lane"]]} for row in checks)
        initials.append(initial)
    scope = {"warp_arrays":[name for name,_,_ in snapshot.warp],
             "manager_arrays":[entry[0] for entry in snapshot.tensor],
             "scalar_names":[name for _,name,_ in snapshot.scalars]}
    return rows, initials, traces[0], scope, torch.stack(prefix+frozen_actions)


def csv_write(path, rows):
    with path.open("w",newline="") as file:
        writer = csv.DictWriter(file,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    cfg = json.loads((HERE/"protocol.json").read_text())
    sim = DeterministicReplay(cfg["lanes"], cfg["files"], cfg["model_seed"], True)
    try:
        pilot_frames=(cfg["pilot_frames"] * cfg["lanes"])[:cfg["lanes"]]
        pilot, initials, _, scope, _ = bank(sim,pilot_frames,cfg["pilot_seed"],cfg)
        noise = stats(pilot,initials)
        (HERE/'snapshot_initial_field_errors.json').write_text(json.dumps(initials,indent=2))
        thresholds={k:max(cfg["floor"][k],noise[k]*cfg["noise_multiplier"]) for k in cfg["floor"]}
        gate={"domain":"snapshot_deterministic","pilot":noise,"thresholds":thresholds,
              "warp_determinism":int(sim.base.sim.wp_model.opt.deterministic),
              "protocol_sha256":hashlib.sha256((HERE/"protocol.json").read_bytes()).hexdigest()}
        csv_write(HERE/"pilot_snapshot_by_horizon.csv",pilot)
        (HERE/"snapshot_scope.json").write_text(json.dumps(scope,indent=2))
        (HERE/"pilot_snapshot_deterministic.json").write_text(json.dumps(gate,indent=2))
        print(gate,flush=True)
        if noise["discrete_mismatches"] or noise["initial_max"]>cfg["cap"]["state"] or any(
                thresholds[k]>cfg["cap"][k] for k in thresholds):
            raise RuntimeError("Full-device-array snapshot pilot did not meet replay caps")
        path=HERE/"frozen_acceptance.json"
        if path.exists():
            raise RuntimeError("A formal replay protocol is already frozen")
        path.write_text(json.dumps(gate,indent=2))
        formal, initials, base, _, actions = bank(sim,cfg["formal_frames"],cfg["formal_seed"],cfg)
        measured=stats(formal,initials)
        for row in formal:
            row["passed"]=all(row[k]<=thresholds[k] for k in thresholds) and not any(
                v for k,v in row.items() if k.endswith("_mismatch"))
        csv_write(ROOT/"reports/E02_A_replay_validation.csv",formal)
        coverage=all(any(r[k] for r in formal) for k in ("contact_changed","phase_reset")) and any(
            not r["contact_changed"] for r in formal)
        passed=coverage and all(r["passed"] for r in formal) and measured["initial_max"]<=thresholds["state"]
        torch.save({"start":{k:v.cpu() for k,v in base[0].items()},"actions":actions.cpu(),
                    "full_trace":torch.stack([step["full"] for step in base[1]]).cpu(),
                    "frames":cfg["formal_frames"]},HERE/"replay_trace.pt")
        (HERE/"status.json").write_text(json.dumps(gate|{"formal":measured,"passed":passed,
             "rows":len(formal),"contact_switch_rows":sum(r["contact_changed"] for r in formal),
             "reference_switch_rows":sum(r["phase_reset"] for r in formal)},indent=2))
        if not passed:
            raise RuntimeError("Formal snapshot replay failed")
    finally:
        sim.close()


if __name__=="__main__":
    main()
