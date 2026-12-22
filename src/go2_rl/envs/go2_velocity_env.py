"""Unitree Go2 velocity tracking environment (flat & undulating terrain) on Genesis + rsl-rl-lib 6.x."""

from __future__ import annotations

import math
from typing import Any

import genesis as gs
import torch
from genesis.utils.geom import inv_quat, quat_to_xyz, transform_by_quat, transform_quat_by_quat
from rsl_rl.env import VecEnv
from tensordict import TensorDict

from .terrain import UndulatingTerrain


def _gs_rand_float(lower: float, upper: float, shape: tuple[int, ...], device: torch.device) -> torch.Tensor:
    return (upper - lower) * torch.rand(size=shape, device=device) + lower


def _yaw_to_quat(yaw: torch.Tensor) -> torch.Tensor:
    """Convert yaw angle (rad) to (w, x, y, z) quaternion."""
    half = 0.5 * yaw
    zeros = torch.zeros_like(half)
    return torch.stack([torch.cos(half), zeros, zeros, torch.sin(half)], dim=-1)


class Go2VelocityEnv(VecEnv):
    """GPU-parallel Unitree Go2 velocity tracking environment with optional undulating terrain."""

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
        self.num_commands = 3

        # Single-step proprioceptive obs dim = 45; optional history stacking for blind rough-terrain locomotion
        self.single_obs_dim = 3 + 3 + self.num_commands + self.num_actions * 3
        self.obs_history_len = int(env_cfg.get("obs_history_len", 1))
        self.num_obs = self.single_obs_dim * self.obs_history_len

        self.obs_scales = env_cfg["obs_scales"]
        self.reward_cfg = env_cfg["rewards"]
        self.command_cfg = env_cfg["commands"]
        self.terrain_cfg = env_cfg.get("terrain", {})
        self.use_terrain = bool(self.terrain_cfg.get("enabled", False))
        self.simulate_action_latency = bool(env_cfg.get("simulate_action_latency", True))

        # Domain randomization / external push
        push_cfg = env_cfg.get("push_robots", {})
        self.push_enabled = bool(push_cfg.get("enabled", False)) and not eval_mode
        self.push_interval_steps = max(1, int(float(push_cfg.get("interval_s", 8.0)) / self.dt))
        self.push_max_vel_xy = float(push_cfg.get("max_vel_xy", 0.35))

        # Create Genesis scene
        self.scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=self.dt, substeps=int(env_cfg.get("substeps", 2))),
            viewer_options=gs.options.ViewerOptions(
                refresh_rate=int(0.5 / self.dt),
                camera_pos=(-1.85, 0.0, 1.15),
                camera_lookat=(0.45, 0.0, 0.35),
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

        # Ground: flat plane or procedural undulating terrain
        self.terrain: UndulatingTerrain | None = None
        if self.use_terrain:
            self.terrain = UndulatingTerrain(self.terrain_cfg, device=self.device)
            self.scene.add_entity(
                gs.morphs.Terrain(
                    pos=self.terrain.pos,
                    horizontal_scale=self.terrain.horizontal_scale,
                    vertical_scale=self.terrain.vertical_scale,
                    height_field=self.terrain.height_field_np,
                )
            )
            self.num_privileged_obs = 3 + self.terrain.num_scan_points
        else:
            self.scene.add_entity(gs.morphs.URDF(file="urdf/plane/plane.urdf", fixed=True))
            self.num_privileged_obs = 3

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

        # Joint DOF indices & PD gains
        self.motors_dof_idx = [self.robot.get_joint(name).dof_start for name in self.joint_names]
        self.robot.set_dofs_kp([float(env_cfg["kp"])] * self.num_actions, self.motors_dof_idx)
        self.robot.set_dofs_kv([float(env_cfg["kd"])] * self.num_actions, self.motors_dof_idx)

        # Calf link indices + exact URDF foot offset (0, 0, -0.213) for fast foot position queries
        calf_names = env_cfg.get("calf_names", ["FR_calf", "FL_calf", "RR_calf", "RL_calf"])
        self.calf_link_indices = [self.robot.get_link(name).idx_local for name in calf_names]
        self.foot_offset_local = torch.tensor(
            [0.0, 0.0, -0.213], device=self.device, dtype=gs.tc_float
        ).view(1, 1, 3)
        self.feet_pos = torch.zeros((self.num_envs, len(self.calf_link_indices), 3), device=self.device, dtype=gs.tc_float)
        self.last_feet_pos = torch.zeros_like(self.feet_pos)
        self.feet_vel = torch.zeros_like(self.feet_pos)

        # Reward functions
        self.reward_scales = {k: float(v) * self.dt for k, v in self.reward_cfg["scales"].items()}
        self.reward_functions = {name: getattr(self, f"_reward_{name}") for name in self.reward_scales}
        self.episode_sums = {
            name: torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_float)
            for name in self.reward_scales
        }

        # State buffers
        self.base_lin_vel = torch.zeros((self.num_envs, 3), device=self.device, dtype=gs.tc_float)
        self.base_ang_vel = torch.zeros((self.num_envs, 3), device=self.device, dtype=gs.tc_float)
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
        self.commands = torch.zeros((self.num_envs, self.num_commands), device=self.device, dtype=gs.tc_float)
        self.commands_scale = torch.tensor(
            [self.obs_scales["lin_vel"], self.obs_scales["lin_vel"], self.obs_scales["ang_vel"]],
            device=self.device,
            dtype=gs.tc_float,
        )
        self.actions = torch.zeros((self.num_envs, self.num_actions), device=self.device, dtype=gs.tc_float)
        self.last_actions = torch.zeros_like(self.actions)
        self.dof_pos = torch.zeros_like(self.actions)
        self.dof_vel = torch.zeros_like(self.actions)
        self.last_dof_vel = torch.zeros_like(self.actions)
        self.base_pos = torch.zeros((self.num_envs, 3), device=self.device, dtype=gs.tc_float)
        self.base_quat = torch.zeros((self.num_envs, 4), device=self.device, dtype=gs.tc_float)
        self.base_euler = torch.zeros((self.num_envs, 3), device=self.device, dtype=gs.tc_float)
        self.ground_height = torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_float)
        self.default_dof_pos = torch.tensor(
            [env_cfg["default_joint_angles"][name] for name in self.joint_names],
            device=self.device,
            dtype=gs.tc_float,
        )
        self.extras: dict[str, Any] = {"log": {}}
        self.fixed_command: torch.Tensor | None = None
        self.global_step_counter = 0

        self.reset()

    def set_fixed_command(self, vx: float, vy: float, wz: float) -> None:
        """Lock velocity command for evaluation / interactive playback."""
        self.fixed_command = torch.tensor([vx, vy, wz], device=self.device, dtype=gs.tc_float)
        self.commands[:] = self.fixed_command

    def _resample_commands(self, envs_idx: torch.Tensor) -> None:
        if len(envs_idx) == 0:
            return
        if self.fixed_command is not None:
            self.commands[envs_idx] = self.fixed_command
            return
        n = len(envs_idx)
        vx = _gs_rand_float(*self.command_cfg["lin_vel_x"], (n,), self.device)
        vy = _gs_rand_float(*self.command_cfg["lin_vel_y"], (n,), self.device)
        wz = _gs_rand_float(*self.command_cfg["ang_vel_z"], (n,), self.device)

        # Avoid too many near-zero commands that create a standing-still local optimum
        min_lin = float(self.command_cfg.get("min_lin_vel_norm", 0.0))
        if min_lin > 0.0:
            speed = torch.sqrt(vx * vx + vy * vy)
            too_slow = (speed < min_lin) & (torch.abs(wz) < 0.25)
            # Keep ~10% explicit zero-command envs so robot still learns to stand cleanly when asked
            keep_stand = torch.rand((n,), device=self.device) < float(self.command_cfg.get("standing_prob", 0.08))
            boost = too_slow & (~keep_stand)
            vx = torch.where(boost, torch.where(vx >= 0, torch.full_like(vx, min_lin), torch.full_like(vx, -min_lin)), vx)
            vx = torch.where(keep_stand, torch.zeros_like(vx), vx)
            vy = torch.where(keep_stand, torch.zeros_like(vy), vy)
            wz = torch.where(keep_stand, torch.zeros_like(wz), wz)

        self.commands[envs_idx, 0] = vx
        self.commands[envs_idx, 1] = vy
        self.commands[envs_idx, 2] = wz

    def _build_single_obs(self) -> torch.Tensor:
        return torch.cat(
            [
                self.base_ang_vel * self.obs_scales["ang_vel"],
                self.projected_gravity,
                self.commands * self.commands_scale,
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
            # Shift history left and append latest frame
            self.obs_history_buf = torch.roll(self.obs_history_buf, shifts=-1, dims=1)
            self.obs_history_buf[:, -1, :] = single_obs
            if reset_ids is not None and len(reset_ids) > 0:
                self.obs_history_buf[reset_ids] = single_obs[reset_ids].unsqueeze(1).expand(-1, self.obs_history_len, -1)
            self.obs_buf = self.obs_history_buf.reshape(self.num_envs, self.num_obs)

        lin_vel_scaled = self.base_lin_vel * self.obs_scales["lin_vel"]
        if self.terrain is not None:
            yaw_rad = torch.deg2rad(self.base_euler[:, 2])
            height_scan = self.terrain.query_local_height_scan(self.base_pos, yaw_rad)
            self.privileged_obs_buf = torch.cat([lin_vel_scaled, height_scan], dim=-1)
        else:
            self.privileged_obs_buf = lin_vel_scaled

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

        # Reset DOFs
        self.dof_pos[envs_idx] = self.default_dof_pos
        self.dof_vel[envs_idx] = 0.0
        self.robot.set_dofs_position(
            position=self.dof_pos[envs_idx],
            dofs_idx_local=self.motors_dof_idx,
            zero_velocity=True,
            envs_idx=envs_idx,
        )

        # Reset base pose (terrain-aware spawn height & scattered xy during training)
        if self.terrain is not None:
            if self.eval_mode:
                spawn_x = torch.full((n,), float(self.base_init_pos[0].item()), device=self.device, dtype=gs.tc_float)
                spawn_y = torch.full((n,), float(self.base_init_pos[1].item()), device=self.device, dtype=gs.tc_float)
                yaw = torch.zeros((n,), device=self.device, dtype=gs.tc_float)
            else:
                spawn_x = _gs_rand_float(*self.terrain.spawn_x_range, (n,), self.device)
                spawn_y = _gs_rand_float(*self.terrain.spawn_y_range, (n,), self.device)
                yaw = _gs_rand_float(-math.pi, math.pi, (n,), self.device)
            ground_z = self.terrain.query_height(spawn_x, spawn_y)
            self.ground_height[envs_idx] = ground_z
            self.base_pos[envs_idx, 0] = spawn_x
            self.base_pos[envs_idx, 1] = spawn_y
            self.base_pos[envs_idx, 2] = ground_z + self.base_init_pos[2]
            self.base_quat[envs_idx] = _yaw_to_quat(yaw)
            self.base_euler[envs_idx, 0] = 0.0
            self.base_euler[envs_idx, 1] = 0.0
            self.base_euler[envs_idx, 2] = torch.rad2deg(yaw)
        else:
            self.ground_height[envs_idx] = 0.0
            self.base_pos[envs_idx] = self.base_init_pos
            self.base_quat[envs_idx] = self.base_init_quat.reshape(1, -1)
            self.base_euler[envs_idx] = 0.0

        self.robot.set_pos(self.base_pos[envs_idx], zero_velocity=False, envs_idx=envs_idx)
        self.robot.set_quat(self.base_quat[envs_idx], zero_velocity=False, envs_idx=envs_idx)
        self.base_lin_vel[envs_idx] = 0.0
        self.base_ang_vel[envs_idx] = 0.0
        self.robot.zero_all_dofs_velocity(envs_idx)

        # Reset buffers
        self.actions[envs_idx] = 0.0
        self.last_actions[envs_idx] = 0.0
        self.last_dof_vel[envs_idx] = 0.0
        self.projected_gravity[envs_idx] = self.global_gravity[envs_idx]
        self.episode_length_buf[envs_idx] = 0
        self.reset_buf[envs_idx] = 1

        # Log episode reward means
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
        return self._compute_observations(reset_ids=all_ids)

    def _push_robots(self) -> None:
        """Apply random horizontal velocity impulses to improve rough-terrain recovery."""
        vel = self.robot.get_dofs_velocity([0, 1])
        dv = _gs_rand_float(-self.push_max_vel_xy, self.push_max_vel_xy, (self.num_envs, 2), self.device)
        self.robot.set_dofs_velocity(vel + dv, dofs_idx_local=[0, 1])

    def step(self, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict[str, Any]]:
        clip = float(self.cfg["clip_actions"])
        self.actions = torch.clip(actions, -clip, clip)
        exec_actions = self.last_actions if self.simulate_action_latency else self.actions
        target_dof_pos = exec_actions * float(self.cfg["action_scale"]) + self.default_dof_pos
        self.robot.control_dofs_position(target_dof_pos, self.motors_dof_idx)

        self.global_step_counter += 1
        if self.push_enabled and (self.global_step_counter % self.push_interval_steps == 0):
            self._push_robots()

        self.scene.step()

        # Update kinematic state
        self.episode_length_buf += 1
        self.base_pos[:] = self.robot.get_pos()
        self.base_quat[:] = self.robot.get_quat()
        self.base_euler = quat_to_xyz(
            transform_quat_by_quat(torch.ones_like(self.base_quat) * self.inv_base_init_quat, self.base_quat),
            rpy=True,
            degrees=True,
        )
        inv_base_quat = inv_quat(self.base_quat)
        self.base_lin_vel[:] = transform_by_quat(self.robot.get_vel(), inv_base_quat)
        self.base_ang_vel[:] = transform_by_quat(self.robot.get_ang(), inv_base_quat)
        self.projected_gravity = transform_by_quat(self.global_gravity, inv_base_quat)
        self.dof_pos[:] = self.robot.get_dofs_position(self.motors_dof_idx)
        self.dof_vel[:] = self.robot.get_dofs_velocity(self.motors_dof_idx)

        if self.terrain is not None:
            self.ground_height[:] = self.terrain.query_height(self.base_pos[:, 0], self.base_pos[:, 1])
        else:
            self.ground_height[:] = 0.0

        # Foot positions & velocities (world frame via calf pose + URDF foot offset)
        if "foot_clearance" in self.reward_scales:
            links_pos = self.robot.get_links_pos()[:, self.calf_link_indices, :]
            links_quat = self.robot.get_links_quat()[:, self.calf_link_indices, :]
            offsets = self.foot_offset_local.expand(self.num_envs, len(self.calf_link_indices), 3)
            new_feet_pos = links_pos + transform_by_quat(offsets, links_quat)
            self.feet_vel[:] = (new_feet_pos - self.feet_pos) / self.dt
            self.feet_pos[:] = new_feet_pos

        # Periodic command resampling
        resample_steps = max(1, int(float(self.cfg["resampling_time_s"]) / self.dt))
        envs_idx = (self.episode_length_buf % resample_steps == 0).nonzero(as_tuple=False).flatten()
        self._resample_commands(envs_idx)

        # Termination & timeouts (disable periodic timeout reset during interactive eval/playback)
        if self.eval_mode:
            time_outs = torch.zeros((self.num_envs,), device=self.device, dtype=torch.bool)
        else:
            time_outs = self.episode_length_buf > self.max_episode_length
        self.reset_buf = time_outs.clone()
        self.reset_buf |= torch.abs(self.base_euler[:, 1]) > float(self.cfg["termination_if_pitch_greater_than"])
        self.reset_buf |= torch.abs(self.base_euler[:, 0]) > float(self.cfg["termination_if_roll_greater_than"])
        # Out-of-bounds safety reset on finite terrain
        if self.terrain is not None:
            margin = 2.0
            self.reset_buf |= self.base_pos[:, 0] < (self.terrain.origin_x + margin)
            self.reset_buf |= self.base_pos[:, 0] > (self.terrain.origin_x + self.terrain.size_x - margin)
            self.reset_buf |= self.base_pos[:, 1] < (self.terrain.origin_y + margin)
            self.reset_buf |= self.base_pos[:, 1] > (self.terrain.origin_y + self.terrain.size_y - margin)

        self.extras = {"time_outs": time_outs, "log": {}}

        # Compute rewards
        self.rew_buf[:] = 0.0
        for name, reward_fn in self.reward_functions.items():
            rew = reward_fn() * self.reward_scales[name]
            self.rew_buf += rew
            self.episode_sums[name] += rew
        if self.reward_cfg.get("only_positive_rewards", False):
            self.rew_buf.clamp_(min=0.0)

        # Reset terminated envs
        done_ids = self.reset_buf.nonzero(as_tuple=False).flatten()
        self.reset_idx(done_ids)

        obs_td = self._compute_observations(reset_ids=done_ids)
        self.last_actions[:] = self.actions[:]
        self.last_dof_vel[:] = self.dof_vel[:]

        return obs_td, self.rew_buf.clone(), self.reset_buf.to(torch.bool).clone(), self.extras

    # ------------ Reward functions ------------
    def _reward_tracking_lin_vel(self) -> torch.Tensor:
        lin_vel_error = torch.sum(torch.square(self.commands[:, :2] - self.base_lin_vel[:, :2]), dim=1)
        return torch.exp(-lin_vel_error / float(self.reward_cfg["tracking_sigma"]))

    def _reward_tracking_ang_vel(self) -> torch.Tensor:
        ang_vel_error = torch.square(self.commands[:, 2] - self.base_ang_vel[:, 2])
        return torch.exp(-ang_vel_error / float(self.reward_cfg["tracking_sigma"]))

    def _reward_lin_vel_z(self) -> torch.Tensor:
        return torch.square(self.base_lin_vel[:, 2])

    def _reward_ang_vel_xy(self) -> torch.Tensor:
        return torch.sum(torch.square(self.base_ang_vel[:, :2]), dim=1)

    def _reward_orientation(self) -> torch.Tensor:
        return torch.sum(torch.square(self.projected_gravity[:, :2]), dim=1)

    def _reward_action_rate(self) -> torch.Tensor:
        return torch.sum(torch.square(self.last_actions - self.actions), dim=1)

    def _reward_dof_acc(self) -> torch.Tensor:
        return torch.sum(torch.square((self.dof_vel - self.last_dof_vel) / self.dt), dim=1)

    def _reward_dof_vel(self) -> torch.Tensor:
        return torch.sum(torch.square(self.dof_vel), dim=1)

    def _reward_similar_to_default(self) -> torch.Tensor:
        return torch.sum(torch.abs(self.dof_pos - self.default_dof_pos), dim=1)

    def _reward_base_height(self) -> torch.Tensor:
        rel_height = self.base_pos[:, 2] - self.ground_height
        return torch.square(rel_height - float(self.reward_cfg["base_height_target"]))

    def _reward_foot_clearance(self) -> torch.Tensor:
        """Encourage lifting swing feet above local ground to clear stairs and discrete blocks."""
        target_h = float(self.reward_cfg.get("foot_clearance_target", 0.11))
        if self.terrain is not None:
            foot_gnd = self.terrain.query_height(self.feet_pos[:, :, 0], self.feet_pos[:, :, 1])
        else:
            foot_gnd = torch.zeros_like(self.feet_pos[:, :, 2])
        foot_h = (self.feet_pos[:, :, 2] - foot_gnd).clamp(min=0.0)
        foot_speed_xy = torch.norm(self.feet_vel[:, :, :2], dim=-1)
        # Reward feet moving horizontally (swing phase) for approaching target clearance height
        err = torch.square(foot_h - target_h)
        return torch.sum(torch.exp(-err / 0.004) * foot_speed_xy.clamp(max=1.5), dim=-1)
