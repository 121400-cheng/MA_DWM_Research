"""Screen native C MuJoCo as a candidate reference without assuming parity."""

import copy
import csv
import json
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
import warp as wp
from replay import DeterministicReplay


HERE = Path(__file__).resolve().parent


@torch.no_grad()
def main():
    cfg = json.loads((HERE/"protocol.json").read_text())
    frames = (400, 4200, 15000, 6000)
    limits = {"qpos":cfg["cap"]["state"],"qvel":cfg["cap"]["state"]}
    candidate = {"initial_frames":frames,"limits_absolute":limits,"horizons":cfg["horizons"],
                 "settings":"single native C MuJoCo; same XML and mapped physical DR; direct actuator ctrl tape"}
    (HERE/"backend_parity_protocol.json").write_text(json.dumps(candidate,indent=2))
    probe = DeterministicReplay(len(frames),cfg["files"],cfg["model_seed"],True)
    try:
        env=probe.base
        sim=env.sim
        obs=probe.reset(frames,cfg["pilot_seed"])
        history=None
        context=probe.wm.sim_context.read(env)
        for _ in range(cfg["prefix"]):
            action, history=probe.actor_step(obs,history,context)
            obs,*_=probe.env.step(action)
        torch.cuda.synchronize()
        before=probe.snapshot(obs)
        tape=[]
        for _ in range(max(cfg["horizons"])):
            action,history=probe.actor_step(obs,history,context)
            obs,_,done,_=probe.env.step(action)
            torch.cuda.synchronize()
            tape.append(probe.snapshot(obs)|{"done":done.clone()})
        models=[]
        for lane in range(len(frames)):
            model=copy.copy(sim.mj_model)
            for name in ("geom_friction","body_ipos"):
                array=wp.to_torch(getattr(sim.wp_model,name))
                values=array[lane if len(array)>1 else 0].detach().cpu().numpy()
                np.copyto(getattr(model,name),values)
            data=mj.MjData(model)
            mj.mj_setConst(model,data)
            for name in ("qpos","qvel","act","ctrl","qacc_warmstart","qfrc_applied","xfrc_applied","mocap_pos","mocap_quat","eq_active","userdata"):
                if name in before:
                    np.copyto(getattr(data,name),before[name][lane].detach().cpu().numpy(),casting="unsafe")
            data.time=before["time"][lane].item()
            state_flag=mj.mjtState.mjSTATE_INTEGRATION
            size=mj.mj_stateSize(model,state_flag)
            state=np.zeros(size)
            mj.mj_getState(model,data,state,state_flag)
            models.append((model,data,state))
        rows=[]
        for lane,(model,data,state) in enumerate(models):
            repeats=[]
            for _ in range(2):
                mj.mj_setState(model,data,state,state_flag)
                outputs=[]
                for record in tape:
                    np.copyto(data.ctrl,record["ctrl"][lane].detach().cpu().numpy())
                    for _ in range(env.cfg.decimation):
                        mj.mj_step(model,data)
                    mj.mj_forward(model,data)
                    outputs.append((data.qpos.copy(),data.qvel.copy(),data.ncon))
                repeats.append(outputs)
            for h in cfg["horizons"]:
                q, v, contacts=repeats[0][h-1]
                q2,v2,n2=repeats[1][h-1]
                gp=tape[h-1]["qpos"][lane].detach().cpu().numpy()
                gv=tape[h-1]["qvel"][lane].detach().cpu().numpy()
                qp=float(np.max(np.abs(q-gp)))
                qv=float(np.max(np.abs(v-gv)))
                rows.append(dict(lane=lane,frame=frames[lane],horizon=h,qpos_warp_cpu_max_abs=qp,
                                 qvel_warp_cpu_max_abs=qv,c_repeat_qpos_max_abs=float(np.max(np.abs(q-q2))),
                                 c_repeat_qvel_max_abs=float(np.max(np.abs(v-v2))),c_repeat_contacts_match=contacts==n2,
                                 warp_reset_detected=any(bool(r["done"][lane]) for r in tape[:h]),
                                 within_physics_limits=qp<=limits["qpos"] and qv<=limits["qvel"]))
        with (HERE/"backend_parity.csv").open("w",newline="") as f:
            writer=csv.DictWriter(f,list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        one=[row for row in rows if row["horizon"]==1]
        output={"one_step_qpos_worst":max(row["qpos_warp_cpu_max_abs"] for row in one),
                "one_step_qvel_worst":max(row["qvel_warp_cpu_max_abs"] for row in one),
                "cpu_exact_repeat": all(row["c_repeat_qpos_max_abs"]==0 and row["c_repeat_qvel_max_abs"]==0
                                        and row["c_repeat_contacts_match"] for row in rows),
                "one_step_valid":sum(row["within_physics_limits"] and not row["warp_reset_detected"] for row in one),
                "one_step_cases":len(one)}
        (HERE/"backend_parity_summary.json").write_text(json.dumps(output,indent=2))
        print(output)
    finally:
        probe.close()


if __name__=="__main__":
    main()
