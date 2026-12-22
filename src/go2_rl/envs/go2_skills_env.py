"""Multi-Skill RL Motion-Imitation Environment for Unitree Go2 Dance & Interactive Tricks.

Trains a single phase- and skill-conditioned RL policy (`go2_dance_skills`) that physically
balances and executes 6 expressive skills using the EXACT same PD gains (`kp=28, kd=0.6,
action_scale=0.35`) as `Go2ParkourEnv` for zero-glitch runtime switching inside `scripts/play.py`:
  0: hopturn        (online mocap: AMP_for_hardware/hopturn.txt)
  1: runningman     (online mocap: motion_imitation/runningman.txt)
  2: sidestep_dance (online mocap: motion_imitation/sidesteps.txt)
  3: wave           (3-legged tripod balance + waving right front paw)
  4: bow            (classic dog play-bow / stretch)
  5: sit            (obedient upright sit)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import genesis as gs
import numpy as np
import torch
from genesis.utils.geom import inv_quat, quat_to_xyz, transform_by_quat, transform_quat_by_quat
from rsl_rl.env import VecEnv
from tensordict import TensorDict


class Go2SkillsEnv(VecEnv):
    """DeepMimic-style multi-skill imitation env for Unitree Go2 dances and tricks."""

    def __init__(
        self,
        num_envs: int,
        env_cfg: dict[str, Any],
        show_viewer: bool = False,
        device: str = "cuda",
        eval_mode: bool = False,
    ) -> None:
        self.num_envs = num_envs
        self.cfg = env_cfg
        self.eval_mode = eval_mode
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        self.dt = float(env_cfg["dt"])
        self.max_episode_length = math.ceil(float(env_cfg["episode_length_s"]) / self.dt)

        self.joint_names: list[str] = list(env_cfg["joint_names"])
        self.num_actions = len(self.joint_names)
        self.obs_scales = env_cfg["obs_scales"]
        self.reward_cfg = env_cfg["rewards"]
        self.simulate_action_latency = bool(env_cfg.get("simulate_action_latency", True))
        self.rsi_prob = float(env_cfg.get("rsi_prob", 0.5))

        # Load all Go2 skill reference trajectories onto GPU (padded to max_frames)
        self._load_skill_library(env_cfg["skill_motion_dir"])

        # Single obs = ang_vel(3) + gravity(3) + skill_onehot(K) + phase_sc(2) + dof_pos(12) + dof_vel(12) + actions(12)
        self.single_obs_dim = 3 + 3 + self.num_skills + 2 + self.num_actions * 3
        self.obs_history_len = int(env_cfg.get("obs_history_len", 3))
        self.num_obs = self.single_obs_dim * self.obs_history_len
        self.num_privileged_obs = 3 + 1 + 4 + 12  # lin_vel(3) + rel_z(1) + feet_clr(4) + ref_dof_err(12)

        self.kp = float(env_cfg["kp"])
        self.kd = float(env_cfg["kd"])
        self.torque_limits = torch.tensor([23.7, 23.7, 35.55] * 4, device=self.device, dtype=gs.tc_float).view(1, 12)

        self.scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=self.dt, substeps=int(env_cfg.get("substeps", 2))),
            viewer_options=gs.options.ViewerOptions(
                refresh_rate=int(0.5 / self.dt),
                camera_pos=(1.55, -1.25, 0.85),
                camera_lookat=(0.0, 0.0, 0.30),
                camera_fov=45,
            ),
            vis_options=gs.options.VisOptions(rendered_envs_idx=[0]),
            rigid_options=gs.options.RigidOptions(
                constraint_solver=gs.constraint_solver.Newton,
                enable_collision=True,
                enable_joint_limit=True,
            ),
            show_viewer=show_viewer,
        )
        self.scene.add_entity(gs.morphs.URDF(file="urdf/plane/plane.urdf", fixed=True))

        self.base_init_pos = torch.tensor(env_cfg["base_init_pos"], dtype=gs.tc_float, device=self.device)
        self.base_init_quat = torch.tensor(env_cfg["base_init_quat"], dtype=gs.tc_float, device=self.device)
        self.inv_base_init_quat = inv_quat(self.base_init_quat)

        self.robot = self.scene.add_entity(
            gs.morphs.URDF(
                file=env_cfg["urdf_path"],
                pos=self.base_init_pos.cpu().numpy(),
                quat=self.base_init_quat.cpu().numpy(),
            )
        )
        self.scene.build(n_envs=num_envs)

        self.motors_dof_idx = [self.robot.get_joint(name).dof_start for name in self.joint_names]
        self.robot.set_dofs_kp([self.kp] * self.num_actions, self.motors_dof_idx)
        self.robot.set_dofs_kv([self.kd] * self.num_actions, self.motors_dof_idx)

        calf_names = env_cfg.get("calf_names", ["FR_calf", "FL_calf", "RR_calf", "RL_calf"])
        self.calf_link_indices = [self.robot.get_link(name).idx_local for name in calf_names]
        self.foot_offset_local = torch.tensor([0.0, 0.0, -0.213], device=self.device, dtype=gs.tc_float).view(1, 1, 3)
        self.foot_radius = 0.022

        self.reward_scales = {k: float(v) * self.dt for k, v in self.reward_cfg["scales"].items()}
        self.reward_functions = {name: getattr(self, f"_reward_{name}") for name in self.reward_scales}
        self.episode_sums = {
            name: torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_float)
            for name in self.reward_scales
        }

        # State buffers
        self.skill_ids = torch.zeros((self.num_envs,), device=self.device, dtype=torch.long)
        self.skill_frame = torch.zeros((self.num_envs,), device=self.device, dtype=torch.long)
        self.fixed_skill_id: int | None = None

        self.base_pos = torch.zeros((self.num_envs, 3), device=self.device, dtype=gs.tc_float)
        self.base_quat = torch.zeros((self.num_envs, 4), device=self.device, dtype=gs.tc_float)
        self.base_euler = torch.zeros((self.num_envs, 3), device=self.device, dtype=gs.tc_float)
        self.base_lin_vel = torch.zeros((self.num_envs, 3), device=self.device, dtype=gs.tc_float)
        self.base_ang_vel = torch.zeros((self.num_envs, 3), device=self.device, dtype=gs.tc_float)
        self.projected_gravity = torch.zeros((self.num_envs, 3), device=self.device, dtype=gs.tc_float)
        self.global_gravity = torch.tensor([0.0, 0.0, -1.0], device=self.device, dtype=gs.tc_float).repeat(
            self.num_envs, 1
        )
        self.actions = torch.zeros((self.num_envs, self.num_actions), device=self.device, dtype=gs.tc_float)
        self.last_actions = torch.zeros_like(self.actions)
        self.dof_pos = torch.zeros_like(self.actions)
        self.dof_vel = torch.zeros_like(self.actions)
        self.last_dof_vel = torch.zeros_like(self.actions)
        self.torques = torch.zeros_like(self.actions)
        self.feet_pos = torch.zeros((self.num_envs, 4, 3), device=self.device, dtype=gs.tc_float)
        self.feet_pos_base = torch.zeros((self.num_envs, 12), device=self.device, dtype=gs.tc_float)
        self.feet_clearance = torch.zeros((self.num_envs, 4), device=self.device, dtype=gs.tc_float)

        # Current frame's reference targets
        self.ref_dof_pos = torch.zeros((self.num_envs, 12), device=self.device, dtype=gs.tc_float)
        self.ref_dof_vel = torch.zeros((self.num_envs, 12), device=self.device, dtype=gs.tc_float)
        self.ref_feet_base = torch.zeros((self.num_envs, 12), device=self.device, dtype=gs.tc_float)
        self.ref_pitch = torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_float)
        self.ref_z = torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_float)

        self.obs_history_buf = torch.zeros(
            (self.num_envs, self.obs_history_len, self.single_obs_dim), device=self.device, dtype=gs.tc_float
        )
        self.obs_buf = torch.zeros((self.num_envs, self.num_obs), device=self.device, dtype=gs.tc_float)
        self.privileged_obs_buf = torch.zeros(
            (self.num_envs, self.num_privileged_obs), device=self.device, dtype=gs.tc_float
        )
        self.rew_buf = torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_float)
        self.reset_buf = torch.ones((self.num_envs,), device=self.device, dtype=gs.tc_int)
        self.episode_length_buf = torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_int)
        self.default_dof_pos = torch.tensor(
            [env_cfg["default_joint_angles"][name] for name in self.joint_names],
            device=self.device,
            dtype=gs.tc_float,
        )
        self.extras: dict[str, Any] = {"log": {}}
        self.reset()

    def _load_skill_library(self, skill_dir: str | Path) -> None:
        sdir = Path(skill_dir)
        manifest = json.loads((sdir / "manifest.json").read_text())
        entries = manifest["skills"]
        self.skill_names: list[str] = [e["name"] for e in entries]
        self.num_skills = len(entries)
        lengths = [int(e["num_frames"]) for e in entries]
        max_t = max(lengths)

        self.skill_lengths = torch.tensor(lengths, device=self.device, dtype=torch.long)
        self.lib_dof_pos = torch.zeros((self.num_skills, max_t, 12), device=self.device, dtype=gs.tc_float)
        self.lib_dof_vel = torch.zeros((self.num_skills, max_t, 12), device=self.device, dtype=gs.tc_float)
        self.lib_feet_base = torch.zeros((self.num_skills, max_t, 12), device=self.device, dtype=gs.tc_float)
        self.lib_ref_pitch = torch.zeros((self.num_skills, max_t), device=self.device, dtype=gs.tc_float)
        self.lib_ref_z = torch.zeros((self.num_skills, max_t), device=self.device, dtype=gs.tc_float)

        for sid, entry in enumerate(entries):
            data = np.load(sdir / entry["file"])
            t_len = int(data["dof_pos"].shape[0])
            self.lib_dof_pos[sid, :t_len] = torch.as_tensor(data["dof_pos"], device=self.device, dtype=gs.tc_float)
            self.lib_dof_vel[sid, :t_len] = torch.as_tensor(data["dof_vel"], device=self.device, dtype=gs.tc_float)
            self.lib_feet_base[sid, :t_len] = torch.as_tensor(data["feet_pos_base"], device=self.device, dtype=gs.tc_float)
            self.lib_ref_pitch[sid, :t_len] = torch.as_tensor(data["ref_pitch"], device=self.device, dtype=gs.tc_float)
            self.lib_ref_z[sid, :t_len] = torch.as_tensor(data["ref_z"], device=self.device, dtype=gs.tc_float)

    def set_fixed_skill(self, skill_id: int) -> None:
        self.fixed_skill_id = int(skill_id) % self.num_skills
        self.skill_ids[:] = self.fixed_skill_id
        self.skill_frame[:] = 0
        self._refresh_reference_targets()

    def _refresh_reference_targets(self) -> None:
        sid = self.skill_ids
        f = self.skill_frame % self.skill_lengths[sid]
        self.ref_dof_pos[:] = self.lib_dof_pos[sid, f]
        self.ref_dof_vel[:] = self.lib_dof_vel[sid, f]
        self.ref_feet_base[:] = self.lib_feet_base[sid, f]
        self.ref_pitch[:] = self.lib_ref_pitch[sid, f]
        self.ref_z[:] = self.lib_ref_z[sid, f]

    def _update_feet_state(self) -> None:
        links_pos = self.robot.get_links_pos()[:, self.calf_link_indices, :]
        links_quat = self.robot.get_links_quat()[:, self.calf_link_indices, :]
        offsets = self.foot_offset_local.expand(self.num_envs, 4, 3)
        self.feet_pos[:] = links_pos + transform_by_quat(offsets, links_quat)
        self.feet_clearance[:] = (self.feet_pos[:, :, 2] - self.foot_radius).clamp(min=0.0)
        inv_q = inv_quat(self.base_quat).unsqueeze(1).expand(-1, 4, -1)
        self.feet_pos_base[:] = transform_by_quat(self.feet_pos - self.base_pos.unsqueeze(1), inv_q).reshape(
            self.num_envs, 12
        )

    def _build_single_obs(self) -> torch.Tensor:
        onehot = torch.nn.functional.one_hot(self.skill_ids, num_classes=self.num_skills).to(gs.tc_float)
        lens = self.skill_lengths[self.skill_ids].to(gs.tc_float).clamp(min=1.0)
        phase = (self.skill_frame.to(gs.tc_float) % lens) / lens
        ang = 2.0 * math.pi * phase
        phase_sc = torch.stack([torch.sin(ang), torch.cos(ang)], dim=-1)
        return torch.cat(
            [
                self.base_ang_vel * self.obs_scales["ang_vel"],
                self.projected_gravity,
                onehot,
                phase_sc,
                (self.dof_pos - self.default_dof_pos) * self.obs_scales["dof_pos"],
                self.dof_vel * self.obs_scales["dof_vel"],
                self.actions,
            ],
            dim=-1,
        )

    def _compute_observations(self, reset_ids: torch.Tensor | None = None) -> TensorDict:
        single_obs = self._build_single_obs()
        self.obs_history_buf = torch.roll(self.obs_history_buf, shifts=-1, dims=1)
        self.obs_history_buf[:, -1, :] = single_obs
        if reset_ids is not None and len(reset_ids) > 0:
            self.obs_history_buf[reset_ids] = single_obs[reset_ids].unsqueeze(1).expand(-1, self.obs_history_len, -1)
        self.obs_buf = self.obs_history_buf.reshape(self.num_envs, self.num_obs)

        self.privileged_obs_buf = torch.cat(
            [
                self.base_lin_vel * self.obs_scales["lin_vel"],
                self.base_pos[:, 2:3],
                self.feet_clearance,
                self.dof_pos - self.ref_dof_pos,
            ],
            dim=-1,
        )
        return TensorDict(
            {"policy": self.obs_buf.clone(), "privileged": self.privileged_obs_buf.clone()},
            batch_size=[self.num_envs],
            device=self.device,
        )

    def get_observations(self) -> TensorDict:
        return TensorDict(
            {"policy": self.obs_buf.clone(), "privileged": self.privileged_obs_buf.clone()},
            batch_size=[self.num_envs],
            device=self.device,
        )

    def reset_idx(self, envs_idx: torch.Tensor) -> None:
        if len(envs_idx) == 0:
            return
        n = len(envs_idx)

        if self.fixed_skill_id is not None:
            self.skill_ids[envs_idx] = self.fixed_skill_id
        else:
            self.skill_ids[envs_idx] = torch.randint(0, self.num_skills, (n,), device=self.device)

        # 50% start cleanly at frame 0 (default stand -> seamless handoff), 50% RSI mid-clip
        if self.eval_mode:
            self.skill_frame[envs_idx] = 0
            use_rsi = torch.zeros((n,), device=self.device, dtype=torch.bool)
        else:
            use_rsi = torch.rand((n,), device=self.device) < self.rsi_prob
            rand_f = (torch.rand((n,), device=self.device) * self.skill_lengths[self.skill_ids[envs_idx]].float()).long()
            self.skill_frame[envs_idx] = torch.where(use_rsi, rand_f, torch.zeros_like(rand_f))

        sid = self.skill_ids[envs_idx]
        f = self.skill_frame[envs_idx] % self.skill_lengths[sid]
        init_dp = torch.where(use_rsi.unsqueeze(-1), self.lib_dof_pos[sid, f], self.default_dof_pos.unsqueeze(0).expand(n, -1))
        init_dv = torch.where(use_rsi.unsqueeze(-1), self.lib_dof_vel[sid, f], torch.zeros((n, 12), device=self.device))

        self.dof_pos[envs_idx] = init_dp
        self.dof_vel[envs_idx] = init_dv
        self.base_pos[envs_idx] = self.base_init_pos
        self.base_pos[envs_idx, 2] = torch.where(
            use_rsi,
            self.lib_ref_z[sid, f].clamp(0.30, 0.42) + 0.02,
            torch.full((n,), float(self.base_init_pos[2].item()), device=self.device),
        )
        self.base_quat[envs_idx] = self.base_init_quat.reshape(1, -1)
        self.base_euler[envs_idx] = 0.0
        self.base_lin_vel[envs_idx] = 0.0
        self.base_ang_vel[envs_idx] = 0.0

        self.robot.set_pos(self.base_pos[envs_idx], zero_velocity=False, envs_idx=envs_idx)
        self.robot.set_quat(self.base_quat[envs_idx], zero_velocity=False, envs_idx=envs_idx)
        self.robot.zero_all_dofs_velocity(envs_idx)
        self.robot.set_dofs_position(init_dp, dofs_idx_local=self.motors_dof_idx, zero_velocity=False, envs_idx=envs_idx)
        self.robot.set_dofs_velocity(init_dv, dofs_idx_local=self.motors_dof_idx, envs_idx=envs_idx)

        self.actions[envs_idx] = 0.0
        self.last_actions[envs_idx] = 0.0
        self.last_dof_vel[envs_idx] = 0.0
        self.torques[envs_idx] = 0.0
        self.projected_gravity[envs_idx] = self.global_gravity[envs_idx]
        self.episode_length_buf[envs_idx] = 0
        self.reset_buf[envs_idx] = 1

        log_dict: dict[str, torch.Tensor] = {}
        for key, buf in self.episode_sums.items():
            log_dict[f"Episode_Reward/{key}"] = torch.mean(buf[envs_idx]) / float(self.cfg["episode_length_s"])
            buf[envs_idx] = 0.0
        self.extras["log"] = log_dict

    def reset(self) -> TensorDict:
        all_ids = torch.arange(self.num_envs, device=self.device)
        self.reset_buf[:] = 1
        self.reset_idx(all_ids)
        self.base_pos[:] = self.robot.get_pos()
        self.base_quat[:] = self.robot.get_quat()
        self.projected_gravity = transform_by_quat(self.global_gravity, inv_quat(self.base_quat))
        self._update_feet_state()
        self._refresh_reference_targets()
        return self._compute_observations(reset_ids=all_ids)

    def step(self, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict[str, Any]]:
        clip = float(self.cfg["clip_actions"])
        self.actions = torch.clip(actions, -clip, clip)
        exec_actions = self.last_actions if self.simulate_action_latency else self.actions
        target_dof_pos = exec_actions * float(self.cfg["action_scale"]) + self.default_dof_pos
        self.robot.control_dofs_position(target_dof_pos, self.motors_dof_idx)

        raw_tau = self.kp * (target_dof_pos - self.dof_pos) - self.kd * self.dof_vel
        self.torques = torch.clamp(raw_tau, -self.torque_limits, self.torque_limits)

        self.scene.step()

        self.episode_length_buf += 1
        self.skill_frame += 1
        self._refresh_reference_targets()

        self.base_pos[:] = self.robot.get_pos()
        self.base_quat[:] = self.robot.get_quat()
        self.base_euler = quat_to_xyz(
            transform_quat_by_quat(torch.ones_like(self.base_quat) * self.inv_base_init_quat, self.base_quat),
            rpy=True,
            degrees=True,
        )
        inv_q = inv_quat(self.base_quat)
        self.base_lin_vel[:] = transform_by_quat(self.robot.get_vel(), inv_q)
        self.base_ang_vel[:] = transform_by_quat(self.robot.get_ang(), inv_q)
        self.projected_gravity = transform_by_quat(self.global_gravity, inv_q)
        self.dof_pos[:] = self.robot.get_dofs_position(self.motors_dof_idx)
        self.dof_vel[:] = self.robot.get_dofs_velocity(self.motors_dof_idx)
        self._update_feet_state()

        if self.eval_mode:
            time_outs = torch.zeros((self.num_envs,), device=self.device, dtype=torch.bool)
        else:
            time_outs = self.episode_length_buf > self.max_episode_length
        self.reset_buf = time_outs.clone()
        self.reset_buf |= torch.abs(self.base_euler[:, 0]) > float(self.cfg["termination_if_roll_greater_than"])
        self.reset_buf |= torch.abs(self.base_euler[:, 1]) > float(self.cfg["termination_if_pitch_greater_than"])
        self.reset_buf |= self.base_pos[:, 2] < 0.13

        self.extras = {"time_outs": time_outs, "log": {}}
        self.rew_buf[:] = 0.0
        for name, fn in self.reward_functions.items():
            rew = fn() * self.reward_scales[name]
            self.rew_buf += rew
            self.episode_sums[name] += rew
        if self.reward_cfg.get("only_positive_rewards", False):
            self.rew_buf.clamp_(min=0.0)

        done_ids = self.reset_buf.nonzero(as_tuple=False).flatten()
        self.reset_idx(done_ids)
        if len(done_ids) > 0:
            self._refresh_reference_targets()

        obs_td = self._compute_observations(reset_ids=done_ids)
        self.last_actions[:] = self.actions[:]
        self.last_dof_vel[:] = self.dof_vel[:]
        return obs_td, self.rew_buf.clone(), self.reset_buf.to(torch.bool).clone(), self.extras

    # ------------ Imitation & Balance Rewards ------------
    def _reward_imitation_dof_pos(self) -> torch.Tensor:
        err = torch.sum(torch.square(self.dof_pos - self.ref_dof_pos), dim=-1)
        return torch.exp(-err / 0.70)

    def _reward_imitation_dof_vel(self) -> torch.Tensor:
        err = torch.sum(torch.square(self.dof_vel - self.ref_dof_vel), dim=-1)
        return torch.exp(-err / 20.0)

    def _reward_imitation_feet_pos(self) -> torch.Tensor:
        err = torch.sum(torch.square(self.feet_pos_base - self.ref_feet_base), dim=-1)
        return torch.exp(-err / 0.045)

    def _reward_imitation_root_z(self) -> torch.Tensor:
        err = torch.square(self.base_pos[:, 2] - self.ref_z)
        return torch.exp(-err / 0.012)

    def _reward_imitation_orientation(self) -> torch.Tensor:
        roll_rad = torch.deg2rad(self.base_euler[:, 0])
        pitch_rad = torch.deg2rad(self.base_euler[:, 1])
        err = torch.square(roll_rad) + torch.square(pitch_rad - self.ref_pitch)
        return torch.exp(-err / 0.08)

    def _reward_alive(self) -> torch.Tensor:
        return (~self.reset_buf).float()

    def _reward_action_rate(self) -> torch.Tensor:
        return torch.sum(torch.square(self.last_actions - self.actions), dim=-1)

    def _reward_dof_acc(self) -> torch.Tensor:
        return torch.sum(torch.square((self.dof_vel - self.last_dof_vel) / self.dt), dim=-1)

    def _reward_torques(self) -> torch.Tensor:
        return torch.sum(torch.square(self.torques), dim=-1)
