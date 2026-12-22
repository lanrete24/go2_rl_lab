"""Unitree Go2 rhythmic & command-conditioned jumping environment on Genesis + rsl-rl-lib 6.x."""

from __future__ import annotations

import math
from typing import Any

import genesis as gs
import torch
from genesis.utils.geom import inv_quat, quat_to_xyz, transform_by_quat, transform_quat_by_quat
from rsl_rl.env import VecEnv
from tensordict import TensorDict


def _gs_rand_float(lower: float, upper: float, shape: tuple[int, ...], device: torch.device) -> torch.Tensor:
    return (upper - lower) * torch.rand(size=shape, device=device) + lower


class Go2JumpEnv(VecEnv):
    """GPU-parallel Go2 jumping environment: crouch -> explosive 4-foot takeoff -> soft landing."""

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
        self.jump_period_s = float(env_cfg.get("jump_period_s", 1.4))

        self.joint_names: list[str] = list(env_cfg["joint_names"])
        self.num_actions = len(self.joint_names)
        # commands: [vx_cmd, target_apex_z]
        self.num_commands = 2
        # single obs: ang_vel(3) + gravity(3) + phase_sin_cos(2) + commands(2) + dof_pos(12) + dof_vel(12) + actions(12) = 46
        self.single_obs_dim = 3 + 3 + 2 + self.num_commands + self.num_actions * 3
        self.obs_history_len = int(env_cfg.get("obs_history_len", 3))
        self.num_obs = self.single_obs_dim * self.obs_history_len
        # privileged: base_lin_vel(3) + base_z(1) + 4 foot clearances(4) = 8
        self.num_privileged_obs = 8

        self.obs_scales = env_cfg["obs_scales"]
        self.reward_cfg = env_cfg["rewards"]
        self.command_cfg = env_cfg["commands"]
        self.simulate_action_latency = bool(env_cfg.get("simulate_action_latency", True))

        self.scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=self.dt, substeps=int(env_cfg.get("substeps", 2))),
            viewer_options=gs.options.ViewerOptions(
                refresh_rate=int(0.5 / self.dt),
                camera_pos=(-1.85, 0.0, 1.15),
                camera_lookat=(0.40, 0.0, 0.45),
                camera_fov=48,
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
            ),
        )
        self.scene.build(n_envs=num_envs)

        self.motors_dof_idx = [self.robot.get_joint(name).dof_start for name in self.joint_names]
        self.robot.set_dofs_kp([float(env_cfg["kp"])] * self.num_actions, self.motors_dof_idx)
        self.robot.set_dofs_kv([float(env_cfg["kd"])] * self.num_actions, self.motors_dof_idx)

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
        self.base_lin_vel = torch.zeros((self.num_envs, 3), device=self.device, dtype=gs.tc_float)
        self.base_ang_vel = torch.zeros((self.num_envs, 3), device=self.device, dtype=gs.tc_float)
        self.world_lin_vel = torch.zeros((self.num_envs, 3), device=self.device, dtype=gs.tc_float)
        self.projected_gravity = torch.zeros((self.num_envs, 3), device=self.device, dtype=gs.tc_float)
        self.global_gravity = torch.tensor([0.0, 0.0, -1.0], device=self.device, dtype=gs.tc_float).repeat(
            self.num_envs, 1
        )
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
        self.phase = torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_float)
        self.commands = torch.zeros((self.num_envs, self.num_commands), device=self.device, dtype=gs.tc_float)
        self.actions = torch.zeros((self.num_envs, self.num_actions), device=self.device, dtype=gs.tc_float)
        self.last_actions = torch.zeros_like(self.actions)
        self.dof_pos = torch.zeros_like(self.actions)
        self.dof_vel = torch.zeros_like(self.actions)
        self.last_dof_vel = torch.zeros_like(self.actions)
        self.base_pos = torch.zeros((self.num_envs, 3), device=self.device, dtype=gs.tc_float)
        self.base_quat = torch.zeros((self.num_envs, 4), device=self.device, dtype=gs.tc_float)
        self.base_euler = torch.zeros((self.num_envs, 3), device=self.device, dtype=gs.tc_float)
        self.ground_height = torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_float)
        self.feet_clearance = torch.zeros((self.num_envs, 4), device=self.device, dtype=gs.tc_float)
        self.default_dof_pos = torch.tensor(
            [env_cfg["default_joint_angles"][name] for name in self.joint_names],
            device=self.device,
            dtype=gs.tc_float,
        )
        self.extras: dict[str, Any] = {"log": {}}
        self.fixed_vx: float | None = None
        self.fixed_jump_h: float | None = None

        self.reset()

    def set_fixed_command(self, vx: float | None = 0.0, jump_height: float | None = None) -> None:
        self.fixed_vx = float(vx) if vx is not None else 0.0
        self.fixed_jump_h = (
            float(jump_height)
            if jump_height is not None
            else float(sum(self.command_cfg["target_apex_z"]) * 0.5)
        )
        self.commands[:, 0] = self.fixed_vx
        self.commands[:, 1] = self.fixed_jump_h

    def _resample_commands(self, envs_idx: torch.Tensor) -> None:
        if len(envs_idx) == 0:
            return
        if self.fixed_vx is not None and self.fixed_jump_h is not None:
            self.commands[envs_idx, 0] = self.fixed_vx
            self.commands[envs_idx, 1] = self.fixed_jump_h
            return
        n = len(envs_idx)
        vx = _gs_rand_float(*self.command_cfg["lin_vel_x"], (n,), self.device)
        # 40% in-place vertical jumps, 60% forward leaps
        inplace = torch.rand((n,), device=self.device) < 0.4
        vx = torch.where(inplace, torch.zeros_like(vx), vx)
        apex_z = _gs_rand_float(*self.command_cfg["target_apex_z"], (n,), self.device)
        self.commands[envs_idx, 0] = vx
        self.commands[envs_idx, 1] = apex_z

    def _update_feet_clearance(self) -> None:
        links_pos = self.robot.get_links_pos()[:, self.calf_link_indices, :]
        links_quat = self.robot.get_links_quat()[:, self.calf_link_indices, :]
        offsets = self.foot_offset_local.expand(self.num_envs, 4, 3)
        feet_pos = links_pos + transform_by_quat(offsets, links_quat)
        self.feet_clearance[:] = (feet_pos[:, :, 2] - self.foot_radius).clamp(min=0.0)

    def _build_single_obs(self) -> torch.Tensor:
        phase_rad = 2.0 * math.pi * self.phase
        phase_sc = torch.stack([torch.sin(phase_rad), torch.cos(phase_rad)], dim=-1)
        cmd_scaled = torch.stack(
            [self.commands[:, 0] * self.obs_scales["lin_vel"], self.commands[:, 1]], dim=-1
        )
        return torch.cat(
            [
                self.base_ang_vel * self.obs_scales["ang_vel"],
                self.projected_gravity,
                phase_sc,
                cmd_scaled,
                (self.dof_pos - self.default_dof_pos) * self.obs_scales["dof_pos"],
                self.dof_vel * self.obs_scales["dof_vel"],
                self.actions,
            ],
            dim=-1,
        )

    def _compute_observations(self, reset_ids: torch.Tensor | None = None) -> TensorDict:
        single_obs = self._build_single_obs()
        if self.obs_history_len == 1:
            self.obs_buf = single_obs
        else:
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
        self.dof_pos[envs_idx] = self.default_dof_pos
        self.dof_vel[envs_idx] = 0.0
        self.robot.set_dofs_position(
            position=self.dof_pos[envs_idx],
            dofs_idx_local=self.motors_dof_idx,
            zero_velocity=True,
            envs_idx=envs_idx,
        )

        self.base_pos[envs_idx] = self.base_init_pos
        self.base_quat[envs_idx] = self.base_init_quat.reshape(1, -1)
        self.base_euler[envs_idx] = 0.0
        self.robot.set_pos(self.base_pos[envs_idx], zero_velocity=False, envs_idx=envs_idx)
        self.robot.set_quat(self.base_quat[envs_idx], zero_velocity=False, envs_idx=envs_idx)
        self.base_lin_vel[envs_idx] = 0.0
        self.world_lin_vel[envs_idx] = 0.0
        self.base_ang_vel[envs_idx] = 0.0
        self.robot.zero_all_dofs_velocity(envs_idx)

        self.actions[envs_idx] = 0.0
        self.last_actions[envs_idx] = 0.0
        self.last_dof_vel[envs_idx] = 0.0
        self.projected_gravity[envs_idx] = self.global_gravity[envs_idx]
        self.episode_length_buf[envs_idx] = 0
        self.reset_buf[envs_idx] = 1
        # Start from phase 0.0 in eval (clean crouch->jump cycle), small random phase in training
        if self.eval_mode:
            self.phase[envs_idx] = 0.0
        else:
            self.phase[envs_idx] = _gs_rand_float(0.0, 0.25, (len(envs_idx),), self.device)

        log_dict: dict[str, torch.Tensor] = {}
        for key, buf in self.episode_sums.items():
            log_dict[f"Episode_Reward/{key}"] = torch.mean(buf[envs_idx]) / float(self.cfg["episode_length_s"])
            buf[envs_idx] = 0.0
        self.extras["log"] = log_dict

        self._resample_commands(envs_idx)

    def reset(self) -> TensorDict:
        all_ids = torch.arange(self.num_envs, device=self.device)
        self.reset_buf[:] = 1
        self.reset_idx(all_ids)
        self.base_pos[:] = self.robot.get_pos()
        self.base_quat[:] = self.robot.get_quat()
        inv_base_quat = inv_quat(self.base_quat)
        self.projected_gravity = transform_by_quat(self.global_gravity, inv_base_quat)
        self._update_feet_clearance()
        return self._compute_observations(reset_ids=all_ids)

    def step(self, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict[str, Any]]:
        clip = float(self.cfg["clip_actions"])
        self.actions = torch.clip(actions, -clip, clip)
        exec_actions = self.last_actions if self.simulate_action_latency else self.actions
        target_dof_pos = exec_actions * float(self.cfg["action_scale"]) + self.default_dof_pos
        self.robot.control_dofs_position(target_dof_pos, self.motors_dof_idx)
        self.scene.step()

        self.episode_length_buf += 1
        self.phase = torch.remainder(self.phase + self.dt / self.jump_period_s, 1.0)

        self.base_pos[:] = self.robot.get_pos()
        self.base_quat[:] = self.robot.get_quat()
        self.base_euler = quat_to_xyz(
            transform_quat_by_quat(torch.ones_like(self.base_quat) * self.inv_base_init_quat, self.base_quat),
            rpy=True,
            degrees=True,
        )
        inv_base_quat = inv_quat(self.base_quat)
        self.world_lin_vel[:] = self.robot.get_vel()
        self.base_lin_vel[:] = transform_by_quat(self.world_lin_vel, inv_base_quat)
        self.base_ang_vel[:] = transform_by_quat(self.robot.get_ang(), inv_base_quat)
        self.projected_gravity = transform_by_quat(self.global_gravity, inv_base_quat)
        self.dof_pos[:] = self.robot.get_dofs_position(self.motors_dof_idx)
        self.dof_vel[:] = self.robot.get_dofs_velocity(self.motors_dof_idx)
        self._update_feet_clearance()

        # Resample jump command every ~3 jump cycles
        resample_steps = max(1, int(float(self.cfg["resampling_time_s"]) / self.dt))
        envs_idx = (self.episode_length_buf % resample_steps == 0).nonzero(as_tuple=False).flatten()
        self._resample_commands(envs_idx)

        if self.eval_mode:
            time_outs = torch.zeros((self.num_envs,), device=self.device, dtype=torch.bool)
        else:
            time_outs = self.episode_length_buf > self.max_episode_length
        self.reset_buf = time_outs.clone()
        self.reset_buf |= torch.abs(self.base_euler[:, 1]) > float(self.cfg["termination_if_pitch_greater_than"])
        self.reset_buf |= torch.abs(self.base_euler[:, 0]) > float(self.cfg["termination_if_roll_greater_than"])
        self.reset_buf |= self.base_pos[:, 2] < 0.12

        self.extras = {"time_outs": time_outs, "log": {}}

        self.rew_buf[:] = 0.0
        for name, reward_fn in self.reward_functions.items():
            rew = reward_fn() * self.reward_scales[name]
            self.rew_buf += rew
            self.episode_sums[name] += rew
        if self.reward_cfg.get("only_positive_rewards", False):
            self.rew_buf.clamp_(min=0.0)

        done_ids = self.reset_buf.nonzero(as_tuple=False).flatten()
        self.reset_idx(done_ids)

        obs_td = self._compute_observations(reset_ids=done_ids)
        self.last_actions[:] = self.actions[:]
        self.last_dof_vel[:] = self.dof_vel[:]

        return obs_td, self.rew_buf.clone(), self.reset_buf.to(torch.bool).clone(), self.extras

    # ------------ Phase-guided Jump Rewards ------------
    def _is_crouch(self) -> torch.Tensor:
        return (self.phase < 0.35).float()

    def _is_flight(self) -> torch.Tensor:
        return ((self.phase >= 0.35) & (self.phase < 0.70)).float()

    def _is_takeoff(self) -> torch.Tensor:
        return ((self.phase >= 0.35) & (self.phase < 0.50)).float()

    def _is_landing(self) -> torch.Tensor:
        return (self.phase >= 0.70).float()

    def _reward_crouch_height(self) -> torch.Tensor:
        """Phase [0.0, 0.35): crouch low (~0.21m) to load leg springs."""
        target = float(self.reward_cfg.get("crouch_height_target", 0.21))
        err = torch.square(self.base_pos[:, 2] - target)
        return self._is_crouch() * torch.exp(-err / 0.008)

    def _reward_takeoff_vel_z(self) -> torch.Tensor:
        """Phase [0.35, 0.50): explosive upward push-off velocity."""
        return self._is_takeoff() * self.world_lin_vel[:, 2].clamp(0.0, 3.0)

    def _reward_airborne_all_feet(self) -> torch.Tensor:
        """Phase [0.35, 0.70): reward all 4 feet simultaneously off the ground (min clearance)."""
        min_foot_h = torch.min(self.feet_clearance, dim=-1).values
        airborne = (min_foot_h > 0.025).float()
        height_bonus = (min_foot_h / 0.25).clamp(0.0, 1.5)
        return self._is_flight() * airborne * (0.5 + height_bonus)

    def _reward_apex_height(self) -> torch.Tensor:
        """Phase [0.35, 0.70): reach target jump height (e.g. 0.55 - 0.70m)."""
        target_z = self.commands[:, 1]
        # Reward rising toward target_z (and peak near target_z)
        progress = ((self.base_pos[:, 2] - 0.32) / (target_z - 0.32).clamp(min=0.1)).clamp(0.0, 1.2)
        err = torch.square(self.base_pos[:, 2] - target_z)
        return self._is_flight() * (0.5 * progress + 0.5 * torch.exp(-err / 0.02))

    def _reward_landing_stand(self) -> torch.Tensor:
        """Phase [0.70, 1.0): absorb landing smoothly back to nominal height ~0.32m."""
        target = float(self.reward_cfg.get("stand_height_target", 0.32))
        err = torch.square(self.base_pos[:, 2] - target)
        all_touch = (torch.max(self.feet_clearance, dim=-1).values < 0.04).float()
        return self._is_landing() * (0.7 * torch.exp(-err / 0.008) + 0.3 * all_touch)

    def _reward_tracking_vx(self) -> torch.Tensor:
        err = torch.square(self.commands[:, 0] - self.base_lin_vel[:, 0])
        return torch.exp(-err / 0.20)

    def _reward_lateral_yaw_stability(self) -> torch.Tensor:
        return torch.square(self.base_lin_vel[:, 1]) + 0.5 * torch.square(self.base_ang_vel[:, 2])

    def _reward_orientation(self) -> torch.Tensor:
        return torch.sum(torch.square(self.projected_gravity[:, :2]), dim=1)

    def _reward_ang_vel_xy(self) -> torch.Tensor:
        return torch.sum(torch.square(self.base_ang_vel[:, :2]), dim=1)

    def _reward_action_rate(self) -> torch.Tensor:
        return torch.sum(torch.square(self.last_actions - self.actions), dim=1)

    def _reward_dof_acc(self) -> torch.Tensor:
        return torch.sum(torch.square((self.dof_vel - self.last_dof_vel) / self.dt), dim=1)

    def _reward_symmetry_legs(self) -> torch.Tensor:
        """Encourage left-right leg symmetry during symmetric crouch & jump."""
        # FR(0,1,2) vs FL(3,4,5) and RR(6,7,8) vs RL(9,10,11); hip sign is opposite
        front_diff = (
            torch.square(self.dof_pos[:, 0] + self.dof_pos[:, 3])
            + torch.square(self.dof_pos[:, 1] - self.dof_pos[:, 4])
            + torch.square(self.dof_pos[:, 2] - self.dof_pos[:, 5])
        )
        rear_diff = (
            torch.square(self.dof_pos[:, 6] + self.dof_pos[:, 9])
            + torch.square(self.dof_pos[:, 7] - self.dof_pos[:, 10])
            + torch.square(self.dof_pos[:, 8] - self.dof_pos[:, 11])
        )
        return front_diff + rear_diff
