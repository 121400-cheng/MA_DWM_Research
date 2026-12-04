"""E08 (Route 4 / Stage 2): Shared-World 2-G1 + Heavy Co-Pushed Box MuJoCo Environment.

Builds a single unified MuJoCo MjModel containing:
  - robot0 (Unitree G1, left side y = -0.42 m)
  - robot1 (Unitree G1, right side y = +0.42 m)
  - shared_box (free-joint 16 kg crate, 0.42m x 1.50m x 0.76m, asymmetric COM y = +0.18m)
All three bodies interact via genuine MuJoCo contact forces inside one MjData!
Both G1s are stabilized by the frozen SuperMimic omnidirectional velocity controller
(joint_motion_vel_g1/actor_rl_vel.pt), taking 3D commands [vx, vy, wz].
"""

import copy
import json
import math
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, "/mnt/d/supermimic")

from mjlab.scene import Scene
from mjlab.tasks.registry import load_env_cfg
import supermimic.tasks  # noqa: F401
from supermimic.runners.supermimic_runner import SuperMimicRunnerCfg, build_world_model
from supermimic.tasks.task_spec import build_actor_obs_td
from rl_velocity import RLVelocityMultiEncoderAE, make_rl_velocity_task_specs


def quat_rotate_inverse_np(q_wxyz: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate 3D vector v by inverse of unit quaternion q_wxyz."""
    w, x, y, z = q_wxyz
    q_vec = np.array([x, y, z], dtype=np.float64)
    # v' = v + 2 * (-q_vec x (-q_vec x v + w * v)) -> standard inverse quat rotation
    t = 2.0 * np.cross(-q_vec, v)
    return v + w * t + np.cross(-q_vec, t)


def quat_to_yaw(q_wxyz: np.ndarray) -> float:
    w, x, y, z = q_wxyz
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


class SharedBox2G1Env:
    """True shared-world MuJoCo environment: 2 Unitree G1 humanoids co-pushing a heavy crate."""

    def __init__(self, device: str = "cuda:0", box_mass: float = 7.5, box_com_y: float = 0.22):
        self.device = device
        self.box_mass = box_mass
        self.box_com_y = box_com_y

        e00_cfg = json.loads((ROOT / "configs/e00.json").read_text())
        source = Path(e00_cfg["source"])
        ckpt_dir = source / "logs/SuperMimic-MaxCoord-G1/joint_motion_vel_g1"

        # 1) Build a 1-robot template env briefly to extract exact action_scale/offset & load frozen velocity actor
        cfg1 = load_env_cfg(e00_cfg["task"], play=True)
        cfg1.scene.num_envs = 1
        cfg1.commands["motion"].motion_file = [str((source / "../motions/walk1_subject1.npz").resolve())]
        from mjlab.envs import ManagerBasedRlEnv
        from mjlab.rl import RslRlVecEnvWrapper
        tmp_env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg1, device=device))
        try:
            base = tmp_env.unwrapped
            robot_ent = base.scene["robot"]
            self.joint_names = list(robot_ent.joint_names)
            self.default_joint_pos = robot_ent.data.default_joint_pos[0].detach().cpu().numpy().astype(np.float64)
            act_term = base.action_manager.get_term("joint_pos")
            self.action_scale = act_term._scale[0].detach().cpu().numpy().astype(np.float64)
            self.action_offset = act_term._offset[0].detach().cpu().numpy().astype(np.float64)
            self.sim_dt = float(base.physics_dt)
            self.decimation = int(base.cfg.decimation)
            self.step_dt = float(base.step_dt)

            runner = SuperMimicRunnerCfg(representation="maxcoord", actor_obs="proprio", history_length=10)
            self.wm = build_world_model(runner, tmp_env, device)
            self.wm.load_bundle(torch.load(ckpt_dir / "world_model.pt", map_location=device, weights_only=True))
            self.wm.dynamics.eval().requires_grad_(False)

            obs_dim = self.wm.representation.proprio_obs_dim(self.wm.num_actions)
            specs = make_rl_velocity_task_specs(self.wm.representation, self.wm.num_goals)
            self.vel_actor = RLVelocityMultiEncoderAE(
                obs_dim=obs_dim,
                action_dim=self.wm.num_actions,
                task_specs=specs,
                slot_mix={"motion": 0.0, "velocity": 1.0},
                history_length=10,
            ).to(device)
            self.vel_actor.load_state_dict(
                torch.load(ckpt_dir / "actor_rl_vel.pt", map_location=device, weights_only=True)
            )
            self.vel_actor.eval().requires_grad_(False)
        finally:
            tmp_env.close()

        # 2) Build a unified 2-G1 + Shared Heavy Box MjSpec!
        cfg2 = load_env_cfg(e00_cfg["task"], play=True)
        cfg2.scene.num_envs = 1
        robot_cfg = cfg2.scene.entities["robot"]
        r0_cfg = copy.deepcopy(robot_cfg)
        r1_cfg = copy.deepcopy(robot_cfg)
        r0_cfg.init_state.pos = (0.0, -0.42, 0.78)
        r1_cfg.init_state.pos = (0.0, +0.42, 0.78)
        cfg2.scene.entities = {"robot0": r0_cfg, "robot1": r1_cfg}
        cfg2.scene.sensors = ()

        scene2 = Scene(cfg2.scene, device="cpu")
        spec = scene2.spec
        spec.option.timestep = self.sim_dt
        spec.option.iterations = 50
        spec.option.ls_iterations = 50

        # Add the shared heavy co-pushed crate directly to spec.worldbody!
        # Wide-base non-tipping crate (0.84m deep x 1.56m wide x 0.70m tall)
        box_body = spec.worldbody.add_body(
            name="shared_box",
            pos=[0.74, 0.0, 0.35],
        )
        box_body.add_freejoint(name="shared_box_free")
        box_geom = box_body.add_geom(
            name="shared_box_geom",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[0.42, 0.78, 0.35],
            mass=box_mass,
            friction=[0.13, 0.005, 0.0005],
            rgba=[0.82, 0.56, 0.24, 1.0],
        )
        # Visual stripe on top so box yaw rotation is unmistakable in video!
        box_body.add_geom(
            name="shared_box_stripe",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.0, 0.0, 0.355],
            size=[0.38, 0.06, 0.01],
            mass=0.01,
            contype=0,
            conaffinity=0,
            rgba=[0.15, 0.25, 0.85, 1.0],
        )
        # Low-CG asymmetric ballast on +y side (causes real yawing without tipping!)
        box_body.add_geom(
            name="shared_box_ballast",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.0, box_com_y * 2.4, -0.22],
            size=[0.20, 0.20, 0.10],
            mass=box_mass * 0.45,
            contype=0,
            conaffinity=0,
            rgba=[0.25, 0.28, 0.32, 1.0],
        )

        self.mj_model = spec.compile()
        self.mj_data = mujoco.MjData(self.mj_model)

        # Index per-robot qpos, qvel, ctrl, and root body IDs
        self.robots = []
        for idx, prefix in enumerate(("robot0", "robot1")):
            root_jnt = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}/floating_base_joint")
            if root_jnt < 0:
                # Find the freejoint belonging to this robot prefix
                for j in range(self.mj_model.njnt):
                    if self.mj_model.joint(j).name.startswith(f"{prefix}/") and self.mj_model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                        root_jnt = j
                        break
            root_body = int(self.mj_model.jnt_bodyid[root_jnt])
            root_qpos_adr = int(self.mj_model.jnt_qposadr[root_jnt])
            root_dof_adr = int(self.mj_model.jnt_dofadr[root_jnt])

            qpos_idx, qvel_idx, ctrl_idx = [], [], []
            act_map = {
                self.mj_model.actuator(a).name: a
                for a in range(self.mj_model.nu)
                if self.mj_model.actuator(a).name.startswith(f"{prefix}/")
            }
            for jname in self.joint_names:
                full_j = f"{prefix}/{jname}"
                jid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_JOINT, full_j)
                qpos_idx.append(int(self.mj_model.jnt_qposadr[jid]))
                qvel_idx.append(int(self.mj_model.jnt_dofadr[jid]))
                # Match actuator ending with /jname
                aid = act_map[full_j]
                ctrl_idx.append(int(aid))

            self.robots.append({
                "prefix": prefix,
                "root_body": root_body,
                "root_qpos_adr": root_qpos_adr,
                "root_dof_adr": root_dof_adr,
                "qpos_idx": np.array(qpos_idx, dtype=np.int64),
                "qvel_idx": np.array(qvel_idx, dtype=np.int64),
                "ctrl_idx": np.array(ctrl_idx, dtype=np.int64),
            })

        box_jnt = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_JOINT, "shared_box_free")
        self.box_body_id = int(self.mj_model.jnt_bodyid[box_jnt])
        self.box_qpos_adr = int(self.mj_model.jnt_qposadr[box_jnt])
        self.box_dof_adr = int(self.mj_model.jnt_dofadr[box_jnt])
        self.box_geom_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_GEOM, "shared_box_geom")

        self.last_actions = np.zeros((2, 29), dtype=np.float32)
        self.histories = None

    def _get_proprio(self, i: int) -> np.ndarray:
        """93-dim SuperMimic proprio: [projected_gravity(3), base_ang_vel(3), qpos_rel(29), qvel(29), last_act(29)]."""
        r = self.robots[i]
        qa = r["root_qpos_adr"]
        da = r["root_dof_adr"]
        quat = self.mj_data.qpos[qa + 3 : qa + 7]
        # Gravity in world is [0, 0, -1]
        proj_grav = quat_rotate_inverse_np(quat, np.array([0.0, 0.0, -1.0]))
        # Freejoint qvel[3:6] in MuJoCo is ALREADY angular velocity in body frame!
        base_ang_vel = self.mj_data.qvel[da + 3 : da + 6]
        jpos_rel = self.mj_data.qpos[r["qpos_idx"]] - self.default_joint_pos
        jvel = self.mj_data.qvel[r["qvel_idx"]]
        return np.concatenate([proj_grav, base_ang_vel, jpos_rel, jvel, self.last_actions[i]]).astype(np.float32)

    def get_state_dict(self):
        """Compact physical state of both robots + shared box + active robot-box contact count."""
        r_pos, r_quat, r_vel, r_yaw = [], [], [], []
        for i in range(2):
            r = self.robots[i]
            qa, da = r["root_qpos_adr"], r["root_dof_adr"]
            p = self.mj_data.qpos[qa : qa + 3].copy()
            q = self.mj_data.qpos[qa + 3 : qa + 7].copy()
            v = self.mj_data.qvel[da : da + 3].copy()
            r_pos.append(p)
            r_quat.append(q)
            r_vel.append(v)
            r_yaw.append(quat_to_yaw(q))

        bp = self.mj_data.qpos[self.box_qpos_adr : self.box_qpos_adr + 3].copy()
        bq = self.mj_data.qpos[self.box_qpos_adr + 3 : self.box_qpos_adr + 7].copy()
        bv = self.mj_data.qvel[self.box_dof_adr : self.box_dof_adr + 3].copy()
        bw = self.mj_data.qvel[self.box_dof_adr + 3 : self.box_dof_adr + 6].copy()

        # Count real MuJoCo contacts involving shared_box_geom (excluding floor geom 0)
        box_contacts = 0
        for c in range(self.mj_data.ncon):
            g1, g2 = self.mj_data.contact[c].geom1, self.mj_data.contact[c].geom2
            if (g1 == self.box_geom_id and g2 > 0) or (g2 == self.box_geom_id and g1 > 0):
                box_contacts += 1

        # Check fall (Table A.6: h_root < 0.35 or 1 + u_z > 0.7)
        fell = False
        for i in range(2):
            pg = quat_rotate_inverse_np(r_quat[i], np.array([0.0, 0.0, -1.0]))
            if r_pos[i][2] < 0.35 or (1.0 + pg[2]) > 0.7:
                fell = True

        return {
            "robot_pos": np.stack(r_pos),        # [2, 3]
            "robot_quat": np.stack(r_quat),      # [2, 4]
            "robot_vel": np.stack(r_vel),        # [2, 3]
            "robot_yaw": np.array(r_yaw),        # [2]
            "box_pos": bp,                       # [3]
            "box_quat": bq,                      # [4]
            "box_yaw": quat_to_yaw(bq),          # float
            "box_vel": bv,                       # [3]
            "box_angvel": bw,                    # [3]
            "box_contacts": box_contacts,        # int
            "fell": fell,
        }

    def reset(self, box_x: float = 0.74, box_yaw_init: float = 0.0, robot_y_sep: float = 0.44):
        mujoco.mj_resetData(self.mj_model, self.mj_data)
        y_pos = (-robot_y_sep, +robot_y_sep)
        for i, r in enumerate(self.robots):
            qa = r["root_qpos_adr"]
            self.mj_data.qpos[qa : qa + 3] = [0.0, y_pos[i], 0.78]
            self.mj_data.qpos[qa + 3 : qa + 7] = [1.0, 0.0, 0.0, 0.0]
            self.mj_data.qpos[r["qpos_idx"]] = self.default_joint_pos
        self.mj_data.qpos[self.box_qpos_adr : self.box_qpos_adr + 3] = [box_x, 0.0, 0.35]
        self.mj_data.qpos[self.box_qpos_adr + 3 : self.box_qpos_adr + 7] = [
            math.cos(0.5 * box_yaw_init), 0.0, 0.0, math.sin(0.5 * box_yaw_init)
        ]
        self.mj_data.qvel[:] = 0.0
        mujoco.mj_forward(self.mj_model, self.mj_data)

        self.last_actions[:] = 0.0
        obs0 = np.stack([self._get_proprio(0), self._get_proprio(1)], axis=0)  # [2, 93]
        self.histories = torch.from_numpy(obs0).to(self.device).unsqueeze(1).repeat(1, 10, 1)

        # 15-step standing warmup so feet settle cleanly on floor before pushing
        zero_cmd = np.zeros((2, 3), dtype=np.float32)
        for _ in range(15):
            self.step(zero_cmd)
        return self.get_state_dict()

    @torch.no_grad()
    def step(self, cmd_2x3: np.ndarray):
        """Step BOTH G1s + Shared Box together in one MuJoCo physics step (decimation substeps)."""
        cmd_t = torch.as_tensor(cmd_2x3, device=self.device, dtype=torch.float32)
        act_t = self.vel_actor(build_actor_obs_td({"velocity": cmd_t}, self.histories))
        act_np = act_t.detach().cpu().numpy()
        self.last_actions = act_np.astype(np.float32)

        for i, r in enumerate(self.robots):
            self.mj_data.ctrl[r["ctrl_idx"]] = act_np[i] * self.action_scale + self.action_offset

        for _ in range(self.decimation):
            mujoco.mj_step(self.mj_model, self.mj_data)

        obs_new = np.stack([self._get_proprio(0), self._get_proprio(1)], axis=0)
        obs_t = torch.from_numpy(obs_new).to(self.device).unsqueeze(1)
        self.histories = torch.cat((self.histories[:, 1:], obs_t), dim=1)
        return self.get_state_dict()


def smoke_test():
    env = SharedBox2G1Env(device="cuda:0")
    st = env.reset(box_x=0.56, box_yaw_init=0.05)
    print("Init:", f"box_x={st['box_pos'][0]:.3f}, box_yaw={st['box_yaw']:.3f}, fell={st['fell']}")
    cmd = np.array([[0.65, 0.0, 0.0], [0.65, 0.0, 0.0]], dtype=np.float32)
    max_contacts = 0
    for t in range(1, 151):
        st = env.step(cmd)
        max_contacts = max(max_contacts, st["box_contacts"])
        if t in (30, 60, 100, 150):
            print(
                f"t={t:3d} ({t*0.02:.2f}s): box_x={st['box_pos'][0]:.3f}m, box_y={st['box_pos'][1]:+.3f}m, "
                f"box_yaw={math.degrees(st['box_yaw']):+5.1f}deg, r0_x={st['robot_pos'][0,0]:.2f}, "
                f"r1_x={st['robot_pos'][1,0]:.2f}, box_contacts={st['box_contacts']}, fell={st['fell']}"
            )
    print(f"Smoke test done! max_robot_box_contacts={max_contacts}")


if __name__ == "__main__":
    smoke_test()
