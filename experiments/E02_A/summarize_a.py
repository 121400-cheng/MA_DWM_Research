"""Consolidate real replay measurements without representing pilot rows as formal data."""
from collections import defaultdict
import csv
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
REPORT=ROOT/"reports/E02_A_replay_validation.csv"
cfg=json.loads((HERE/"protocol.json").read_text())
pilot_rows=[]
horizon_rows=[]
for source in sorted(p for p in HERE.glob("pilot_*.json") if p.name != "pilot_consolidated.json"):
    item=json.loads(source.read_text())
    pilot_rows.append({
        "stage":"pilot_summary","mode":item["domain"],"state":item["pilot"]["state"],
        "warmstart":item["pilot"]["warmstart"],"reward":item["pilot"]["reward"],
        "initial_max":item["pilot"]["initial_max"],
        "discrete_mismatches":item["pilot"]["discrete_mismatches"],
        "predeclared_state_cap":cfg["cap"]["state"],"predeclared_warmstart_cap":cfg["cap"]["warmstart"],
        "predeclared_reward_cap":cfg["cap"]["reward"],
        "pilot_passed": all(item["thresholds"][k]<=cfg["cap"][k] for k in cfg["cap"])
         and item["pilot"]["discrete_mismatches"]==0 and item["pilot"]["initial_max"]<=cfg["cap"]["state"],
    })
    per_horizon=HERE/f"pilot_{item['domain']}_by_horizon.csv"
    if item["domain"]=="snapshot_deterministic":
        per_horizon=HERE/"pilot_snapshot_by_horizon.csv"
    if not per_horizon.exists():
        continue
    groups=defaultdict(list)
    with per_horizon.open(newline="") as handle:
        for row in csv.DictReader(handle):
            groups[int(row["horizon"])].append(row)
    for h,cases in sorted(groups.items()):
        horizon_rows.append({
            "stage":"pilot_horizon","mode":item["domain"],"horizon":h,"comparisons":len(cases),
            **{key:max(float(r[key]) for r in cases) for key in ("state","warmstart","reward")},
            "contact_mismatches":sum(int(r["contact_signature_mismatch"]) for r in cases),
            "solver_iteration_mismatches":sum(int(r["solver_niter_mismatch"]) for r in cases),
            "contact_switch_rows":sum(r["contact_changed"]=="True" for r in cases),
            "reference_switch_rows":sum(r["phase_reset"]=="True" for r in cases),
        })
if not REPORT.exists():
    rows=pilot_rows+horizon_rows
    with REPORT.open("w",newline="") as handle:
        writer=csv.DictWriter(handle, list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)
print(json.dumps({"pilot":pilot_rows,"horizons":horizon_rows},indent=2))
