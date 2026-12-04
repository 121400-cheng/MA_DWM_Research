"""Plot available measured replay results, including prerequisite failures."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
pilots = [(path.stem.removeprefix("pilot_"), json.loads(path.read_text()))
          for path in sorted(p for p in HERE.glob("pilot_*.json") if p.name != "pilot_consolidated.json")]
formal_csv = ROOT / "reports/E02_A_replay_validation.csv"
if not pilots:
    raise RuntimeError("No observed pilot data")
protocol = json.loads((HERE / 'protocol.json').read_text())
pilot_rows = []
for name, record in pilots:
    for group, value in record["pilot"].items():
        pilot_rows.append({"stage":"independent_pilot","mode":name,"metric":group,
                           "value":value,"pilot_implied_threshold":record.get("thresholds",{}).get(group,""),"predeclared_cap":protocol["cap"].get(group,"")})
with (HERE / "pilot_measurements.csv").open("w", newline="") as output:
    writer = csv.DictWriter(output,list(pilot_rows[0]))
    writer.writeheader()
    writer.writerows(pilot_rows)
fig, axes = plt.subplots(1,3,figsize=(11.2,4.2),layout="constrained")
for ax, channel, unit in zip(axes,("state","warmstart","reward"),
                              ("native mixed units","acceleration units","reward units"),strict=True):
    data = [entry["pilot"][channel] for _,entry in pilots]
    cap = json.loads((HERE / "protocol.json").read_text())["cap"][channel]
    exponent_floor=cap*1e-3
    ax.bar(np.arange(len(pilots)),[max(v,exponent_floor) for v in data],color="#396791")
    ax.axhline(cap,color="#9c3b2c",linestyle="--",label="Predeclared cap")
    ax.set_xticks(range(len(pilots)),[name.replace("_","\n") for name,_ in pilots],fontsize=8)
    ax.set_title(channel.replace("warmstart","Solver warm-start").capitalize())
    ax.set_ylabel(f"Maximum absolute difference ({unit})")
    ax.set_yscale("log")
    ax.grid(axis="y",alpha=0.2)
    for i,v in enumerate(data):
        if v==0:
            ax.annotate("exact zero",(i,exponent_floor),ha="center",xytext=(0,6),textcoords="offset points",fontsize=7)
axes[-1].legend(loc="upper right")
fig.suptitle("E02-A | Independent reset/replay pilots on MuJoCo Warp")
fig.savefig(HERE / "01_replay_consistency.png",dpi=175)
plt.close(fig)
