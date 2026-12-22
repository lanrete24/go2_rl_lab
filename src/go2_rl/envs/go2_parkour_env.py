"""Unified Unitree Go2 parkour environment: locomotion (up to 2.0 m/s) + on-demand jumping + optional Trot gait & energy regularization."""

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
    half = 0.5 * yaw
    zeros = torch.zeros_like(half)
    return torch.stack([torch.cos(half), zeros, zeros, torch.sin(half)], dim=-1)


class Go2ParkourEnv(VecEnv):
    """Unified Go2 locomotion (up to 2.0 m/s on stairs/blocks) + on-demand spacebar jumping.

    When `env_cfg["gait"]["enabled"]` is True (Method 1+2), adds a diagonal trot phase clock
    to the observation space, diagonal contact/swing tracking rewards, alternating feet air-time,
    stance slip penalty, and mechanical power / torque minimization for realistic dog-like trotting.
    Backward-compatible with existing checkpoints trained with `gait.enabled = False`.
    """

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

        # Jump state machine timing
        jump_cfg = env_cfg.get("jump", {})
        self.jump_duration_s = float(jump_cfg.get("duration_s", 1.0))
        self.jump_cooldown_s = float(jump_cfg.get("cooldown_s", 0.35))
        self.jump_interval_range = tuple(jump_cfg.get("random_interval_s", [5.0, 9.0]))
        self.jump_target_rel_z = float(jump_cfg.get("target_rel_apex_z", 0.62))

        # Optional diagonal trot gait clock (Method 1)
        gait_cfg = env_cfg.get("gait", {})
        self.use_gait_clock = bool(gait_cfg.get("enabled", False))
        self.gait_base_freq = float(gait_cfg.get("base_freq_hz", 2.0))
        self.gait_freq_speed_gain = float(gait_cfg.get("freq_speed_gain", 0.55))
        self.gait_swing_height = float(gait_cfg.get("swing_height", 0.11))
        self.gait_contact_thresh = float(gait_cfg.get("contact_thresh", 0.025))
        self.gait_phase_offsets = torch.tensor(
            gait_cfg.get("phase_offsets", [0.0, 0.5, 0.5, 0.0]),  # FR, FL, RR, RL -> (FR+RL) vs (FL+RR)
            device=self.device,
            dtype=gs.tc_float,
        ).view(1, 4)

        # Single obs = ang_vel(3) + gravity(3) + commands(3) + jump_signal(3) [+ gait_sc(2)] + dof_pos(12) + dof_vel(12) + actions(12)
        gait_obs_dim = 2 if self.use_gait_clock else 0
        self.single_obs_dim = 3 + 3 + self.num_commands + 3 + gait_obs_dim + self.num_actions * 3
        self.obs_history_len = int(env_cfg.get("obs_history_len", 5))
        self.num_obs = self.single_obs_dim * self.obs_history_len

        self.obs_scales = env_cfg["obs_scales"]
        self.reward_cfg = env_cfg["rewards"]
        self.command_cfg = env_cfg["commands"]
        self.terrain_cfg = env_cfg.get("terrain", {})
        self.use_terrain = bool(self.terrain_cfg.get("enabled", True))
        self.simulate_action_latency = bool(env_cfg.get("simulate_action_latency", True))

        push_cfg = env_cfg.get("push_robots", {})
        self.push_enabled = bool(push_cfg.get("enabled", True)) and not eval_mode
        self.push_interval_steps = max(1, int(float(push_cfg.get("interval_s", 8.0)) / self.dt))
        self.push_max_vel_xy = float(push_cfg.get("max_vel_xy", 0.35))

        self.kp = float(env_cfg["kp"])
        self.kd = float(env_cfg["kd"])
        # Go2 motor torque limits (hip/thigh: 23.7 Nm, calf: 35.55 Nm)
        self.torque_limits = torch.tensor(
            [23.7, 23.7, 35.55] * 4, device=self.device, dtype=gs.tc_float
        ).view(1, 12)

        self.scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=self.dt, substeps=int(env_cfg.get("substeps", 2))),
            viewer_options=gs.options.ViewerOptions(
                refresh_rate=int(0.5 / self.dt),
                camera_pos=(-1.95, 0.0, 1.15),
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
            self.num_privileged_obs = 8 + self.terrain.num_scan_points
        else:
            self.scene.add_entity(gs.morphs.URDF(file="urdf/plane/plane.urdf", fixed=True))
            self.num_privileged_obs = 8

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
        self.robot.set_dofs_kp([self.kp] * self.num_actions, self.motors_dof_idx)
        self.robot.set_dofs_kv([self.kd] * self.num_actions, self.motors_dof_idx)

        self.hip_indices = [0, 3, 6, 9]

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
        self.world_lin_vel = torch.zeros((self.num_envs, 3), device=self.device, dtype=gs.tc_float)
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

        # Commands, gait phase & jump state buffers
        self.commands = torch.zeros((self.num_envs, self.num_commands), device=self.device, dtype=gs.tc_float)
        self.commands_scale = torch.tensor(
            [self.obs_scales["lin_vel"], self.obs_scales["lin_vel"], self.obs_scales["ang_vel"]],
            device=self.device,
            dtype=gs.tc_float,
        )
        self.gait_phase = torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_float)
        self.jump_timer = torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_float)
        self.jump_cooldown = torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_float)
        self.next_auto_jump_s = torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_float)

        self.actions = torch.zeros((self.num_envs, self.num_actions), device=self.device, dtype=gs.tc_float)
        self.last_actions = torch.zeros_like(self.actions)
        self.dof_pos = torch.zeros_like(self.actions)
        self.dof_vel = torch.zeros_like(self.actions)
        self.last_dof_vel = torch.zeros_like(self.actions)
        self.torques = torch.zeros_like(self.actions)
        self.base_pos = torch.zeros((self.num_envs, 3), device=self.device, dtype=gs.tc_float)
        self.base_quat = torch.zeros((self.num_envs, 4), device=self.device, dtype=gs.tc_float)
        self.base_euler = torch.zeros((self.num_envs, 3), device=self.device, dtype=gs.tc_float)
        self.ground_height = torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_float)
        self.feet_pos = torch.zeros((self.num_envs, 4, 3), device=self.device, dtype=gs.tc_float)
        self.feet_vel = torch.zeros_like(self.feet_pos)
        self.feet_clearance = torch.zeros((self.num_envs, 4), device=self.device, dtype=gs.tc_float)
        self.feet_air_time = torch.zeros((self.num_envs, 4), device=self.device, dtype=gs.tc_float)
        self.last_feet_contacts = torch.ones((self.num_envs, 4), device=self.device, dtype=torch.bool)
        self.first_contact_air_time = torch.zeros((self.num_envs, 4), device=self.device, dtype=gs.tc_float)
        self.default_dof_pos = torch.tensor(
            [env_cfg["default_joint_angles"][name] for name in self.joint_names],
            device=self.device,
            dtype=gs.tc_float,
        )
        self.extras: dict[str, Any] = {"log": {}}
        self.fixed_command: torch.Tensor | None = None
        self.global_step_counter = 0
        self.amp_trainer: Any | None = None
        self.amp_obs_buf: torch.Tensor | None = None

        self.reset()

    def attach_amp_trainer(self, amp_trainer: Any) -> None:
        """Attach an AMPTrainer (Method 3) so step() computes adversarial style rewards & collects transitions."""
        self.amp_trainer = amp_trainer
        self.amp_rsi_prob = float(amp_trainer.cfg.get("rsi_prob", 0.0))
        self.episode_sums["amp_style"] = torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_float)
        self.amp_obs_buf = self._compute_amp_obs()

    def _compute_amp_obs(self) -> torch.Tensor:
        """Compute 24-dim terrain-invariant, non-saturating AMP limb state matching `assets/motions/amp_dog`."""
        inv_q = inv_quat(self.base_quat).unsqueeze(1).expand(-1, 4, -1)
        feet_pos_base = transform_by_quat(self.feet_pos - self.base_pos.unsqueeze(1), inv_q).reshape(self.num_envs, 12)
        return torch.cat([self.dof_pos, feet_pos_base], dim=-1)

    def set_fixed_command(self, vx: float, vy: float, wz: float) -> None:
        self.fixed_command = torch.tensor([vx, vy, wz], device=self.device, dtype=gs.tc_float)
        self.commands[:] = self.fixed_command

    def trigger_jump(self, envs_idx: torch.Tensor | None = None) -> bool:
        """Trigger a single on-demand jump pulse (e.g. from Spacebar). Returns True if accepted."""
        if envs_idx is None:
            can_jump = (self.jump_timer <= 0.0) & (self.jump_cooldown <= 0.0)
            if not bool(can_jump.any().item()):
                return False
            self.jump_timer = torch.where(can_jump, torch.full_like(self.jump_timer, self.jump_duration_s), self.jump_timer)
            return True
        if len(envs_idx) == 0:
            return False
        can = (self.jump_timer[envs_idx] <= 0.0) & (self.jump_cooldown[envs_idx] <= 0.0)
        valid = envs_idx[can]
        if len(valid) == 0:
            return False
        self.jump_timer[valid] = self.jump_duration_s
        return True

    @property
    def is_jumping(self) -> torch.Tensor:
        return self.jump_timer > 0.0

    @property
    def jump_progress(self) -> torch.Tensor:
        active = self.jump_timer > 0.0
        prog = (1.0 - self.jump_timer / self.jump_duration_s).clamp(0.0, 1.0)
        return torch.where(active, prog, torch.zeros_like(prog))

    def _is_moving_cmd(self) -> torch.Tensor:
        cmd_norm = torch.norm(self.commands[:, :2], dim=-1) + torch.abs(self.commands[:, 2])
        return cmd_norm >= 0.05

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

        u = torch.rand((n,), device=self.device)
        straight_prob = float(self.command_cfg.get("straight_line_prob", 0.35))
        stand_prob = float(self.command_cfg.get("standing_prob", 0.15))
        strafe_prob = float(self.command_cfg.get("strafe_prob", 0.0))
        spin_prob = float(self.command_cfg.get("spin_prob", 0.0))

        c1 = straight_prob
        c2 = c1 + stand_prob
        c3 = c2 + strafe_prob
        c4 = c3 + spin_prob

        is_straight = u < c1
        is_stand = (u >= c1) & (u < c2)
        is_strafe = (u >= c2) & (u < c3)
        is_spin = (u >= c3) & (u < c4)

        vx_straight = _gs_rand_float(0.4, float(self.command_cfg["lin_vel_x"][1]), (n,), self.device)
        vx = torch.where(is_straight, vx_straight, vx)
        vy = torch.where(is_straight | is_stand | is_spin, torch.zeros_like(vy), vy)
        wz = torch.where(is_straight | is_stand | is_strafe, torch.zeros_like(wz), wz)
        vx = torch.where(is_stand | is_strafe | is_spin, torch.zeros_like(vx), vx)

        if strafe_prob > 0.0:
            vy_sign = torch.where(torch.rand((n,), device=self.device) < 0.5, -1.0, 1.0)
            vy_mag = _gs_rand_float(0.25, float(self.command_cfg["lin_vel_y"][1]), (n,), self.device)
            vy = torch.where(is_strafe, vy_sign * vy_mag, vy)

        if spin_prob > 0.0:
            wz_sign = torch.where(torch.rand((n,), device=self.device) < 0.5, -1.0, 1.0)
            wz_mag = _gs_rand_float(0.55, float(self.command_cfg["ang_vel_z"][1]), (n,), self.device)
            wz = torch.where(is_spin, wz_sign * wz_mag, wz)

        min_lin = float(self.command_cfg.get("min_lin_vel_norm", 0.25))
        if min_lin > 0.0:
            speed = torch.sqrt(vx * vx + vy * vy)
            too_slow = (~is_stand) & (~is_strafe) & (~is_spin) & (speed < min_lin) & (torch.abs(wz) < 0.25)
            vx = torch.where(too_slow, torch.where(vx >= 0, torch.full_like(vx, min_lin), torch.full_like(vx, -min_lin)), vx)

        self.commands[envs_idx, 0] = vx
        self.commands[envs_idx, 1] = vy
        self.commands[envs_idx, 2] = wz

    def _update_feet_state(self) -> None:
        links_pos = self.robot.get_links_pos()[:, self.calf_link_indices, :]
        links_quat = self.robot.get_links_quat()[:, self.calf_link_indices, :]
        offsets = self.foot_offset_local.expand(self.num_envs, 4, 3)
        new_feet_pos = links_pos + transform_by_quat(offsets, links_quat)
        self.feet_vel[:] = (new_feet_pos - self.feet_pos) / self.dt
        self.feet_pos[:] = new_feet_pos
        if self.terrain is not None:
            foot_gnd = self.terrain.query_height(self.feet_pos[:, :, 0], self.feet_pos[:, :, 1])
        else:
            foot_gnd = torch.zeros_like(self.feet_pos[:, :, 2])
        self.feet_clearance[:] = (self.feet_pos[:, :, 2] - foot_gnd - self.foot_radius).clamp(min=0.0)

        # Track per-foot air time and detect touchdown events
        in_contact = self.feet_clearance < self.gait_contact_thresh
        first_contact = in_contact & (~self.last_feet_contacts)
        self.feet_air_time += self.dt
        self.first_contact_air_time[:] = torch.where(
            first_contact, self.feet_air_time, torch.zeros_like(self.feet_air_time)
        )
        self.feet_air_time *= (~in_contact).float()
        self.last_feet_contacts[:] = in_contact

    def _build_single_obs(self) -> torch.Tensor:
        active = self.is_jumping.float()
        prog = self.jump_progress
        jump_sig = torch.stack(
            [active, active * torch.sin(math.pi * prog), active * torch.cos(math.pi * prog)], dim=-1
        )
        parts = [
            self.base_ang_vel * self.obs_scales["ang_vel"],
            self.projected_gravity,
            self.commands * self.commands_scale,
            jump_sig,
        ]
        if self.use_gait_clock:
            moving = (self._is_moving_cmd() & (~self.is_jumping)).float()
            ang = 2.0 * math.pi * self.gait_phase
            parts.append(torch.stack([moving * torch.sin(ang), moving * torch.cos(ang)], dim=-1))
        parts.extend(
            [
                (self.dof_pos - self.default_dof_pos) * self.obs_scales["dof_pos"],
                self.dof_vel * self.obs_scales["dof_vel"],
                self.actions,
            ]
        )
        return torch.cat(parts, dim=-1)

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

        rel_z = (self.base_pos[:, 2] - self.ground_height).unsqueeze(-1)
        priv_parts = [
            self.base_lin_vel * self.obs_scales["lin_vel"],
            rel_z,
            self.feet_clearance,
        ]
        if self.terrain is not None:
            yaw_rad = torch.deg2rad(self.base_euler[:, 2])
            priv_parts.append(self.terrain.query_local_height_scan(self.base_pos, yaw_rad))
        self.privileged_obs_buf = torch.cat(priv_parts, dim=-1)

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

        self.dof_pos[envs_idx] = self.default_dof_pos
        self.dof_vel[envs_idx] = 0.0
        self.robot.set_dofs_position(
            position=self.dof_pos[envs_idx],
            dofs_idx_local=self.motors_dof_idx,
            zero_velocity=True,
            envs_idx=envs_idx,
        )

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
        self.world_lin_vel[envs_idx] = 0.0
        self.base_ang_vel[envs_idx] = 0.0
        self.robot.zero_all_dofs_velocity(envs_idx)

        self.actions[envs_idx] = 0.0
        self.last_actions[envs_idx] = 0.0
        self.last_dof_vel[envs_idx] = 0.0
        self.torques[envs_idx] = 0.0
        self.projected_gravity[envs_idx] = self.global_gravity[envs_idx]
        self.episode_length_buf[envs_idx] = 0
        self.reset_buf[envs_idx] = 1
        self.feet_air_time[envs_idx] = 0.0
        self.first_contact_air_time[envs_idx] = 0.0
        self.last_feet_contacts[envs_idx] = True
        self.gait_phase[envs_idx] = 0.0 if self.eval_mode else torch.rand((n,), device=self.device)
        self.jump_timer[envs_idx] = 0.0
        self.jump_cooldown[envs_idx] = 0.0
        self.next_auto_jump_s[envs_idx] = _gs_rand_float(
            float(self.jump_interval_range[0]), float(self.jump_interval_range[1]), (n,), self.device
        )

        log_dict: dict[str, torch.Tensor] = {}
        for key, buf in self.episode_sums.items():
            log_dict[f"Episode_Reward/{key}"] = torch.mean(buf[envs_idx]) / float(self.cfg["episode_length_s"])
            buf[envs_idx] = 0.0
        self.extras["log"] = log_dict

        self._resample_commands(envs_idx)

        # Reference State Initialization (RSI) for Method 3 (AMP): spawn a fraction of forward-moving resets
        # directly mid-stride in an authentic real-dog trot pose + velocity so AMP immediately explores
        # dynamic trotting instead of getting trapped in a standing-still local optimum.
        if (
            not self.eval_mode
            and self.amp_trainer is not None
            and getattr(self, "amp_rsi_prob", 0.0) > 0.0
        ):
            fwd_cmd = self.commands[envs_idx, 0] > 0.35
            rsi_mask = fwd_cmd & (torch.rand((n,), device=self.device) < self.amp_rsi_prob)
            rsi_ids = envs_idx[rsi_mask]
            if len(rsi_ids) > 0:
                dp, dv, lv, rz = self.amp_trainer.motion_loader.sample_rsi_states(len(rsi_ids))
                self.dof_pos[rsi_ids] = dp
                self.dof_vel[rsi_ids] = dv
                self.base_pos[rsi_ids, 2] = self.ground_height[rsi_ids] + rz.clamp(0.34, 0.40)
                world_vel = transform_by_quat(lv, self.base_quat[rsi_ids])
                self.base_lin_vel[rsi_ids] = lv
                self.world_lin_vel[rsi_ids] = world_vel
                self.robot.set_pos(self.base_pos[rsi_ids], zero_velocity=False, envs_idx=rsi_ids)
                self.robot.set_dofs_position(
                    position=dp,
                    dofs_idx_local=self.motors_dof_idx,
                    zero_velocity=False,
                    envs_idx=rsi_ids,
                )
                self.robot.set_dofs_velocity(
                    velocity=dv,
                    dofs_idx_local=self.motors_dof_idx,
                    envs_idx=rsi_ids,
                )
                self.robot.set_dofs_velocity(
                    velocity=world_vel,
                    dofs_idx_local=[0, 1, 2],
                    envs_idx=rsi_ids,
                )

    def reset(self) -> TensorDict:
        all_ids = torch.arange(self.num_envs, device=self.device)
        self.reset_buf[:] = 1
        self.reset_idx(all_ids)
        self.base_pos[:] = self.robot.get_pos()
        self.base_quat[:] = self.robot.get_quat()
        inv_base_quat = inv_quat(self.base_quat)
        self.projected_gravity = transform_by_quat(self.global_gravity, inv_base_quat)
        self._update_feet_state()
        self.feet_vel[:] = 0.0
        self.feet_air_time[:] = 0.0
        self.first_contact_air_time[:] = 0.0
        self.last_feet_contacts[:] = True
        if self.amp_trainer is not None:
            self.amp_obs_buf = self._compute_amp_obs()
        return self._compute_observations(reset_ids=all_ids)

    def _push_robots(self) -> None:
        grounded = ~self.is_jumping
        vel = self.robot.get_dofs_velocity([0, 1])
        dv = _gs_rand_float(-self.push_max_vel_xy, self.push_max_vel_xy, (self.num_envs, 2), self.device)
        dv = dv * grounded.unsqueeze(-1).float()
        self.robot.set_dofs_velocity(vel + dv, dofs_idx_local=[0, 1])

    def step(self, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict[str, Any]]:
        prev_amp_obs: torch.Tensor | None = None
        prev_amp_valid: torch.Tensor | None = None
        if self.amp_trainer is not None:
            if self.amp_obs_buf is None:
                self.amp_obs_buf = self._compute_amp_obs()
            prev_amp_obs = self.amp_obs_buf.clone()
            prev_amp_valid = self._moving_walk_mask() > 0.5

        clip = float(self.cfg["clip_actions"])
        self.actions = torch.clip(actions, -clip, clip)
        exec_actions = self.last_actions if self.simulate_action_latency else self.actions
        target_dof_pos = exec_actions * float(self.cfg["action_scale"]) + self.default_dof_pos
        self.robot.control_dofs_position(target_dof_pos, self.motors_dof_idx)

        # Estimate PD motor torques (clamped to Go2 actuator limits) for energy/torque rewards
        raw_tau = self.kp * (target_dof_pos - self.dof_pos) - self.kd * self.dof_vel
        self.torques = torch.clamp(raw_tau, -self.torque_limits, self.torque_limits)

        self.global_step_counter += 1
        if self.push_enabled and (self.global_step_counter % self.push_interval_steps == 0):
            self._push_robots()

        self.scene.step()

        # Advance gait clock (speed-adaptive cadence when moving, frozen at 0 when standing still)
        if self.use_gait_clock:
            cmd_speed = torch.norm(self.commands[:, :2], dim=-1) + 0.5 * torch.abs(self.commands[:, 2])
            freq = self.gait_base_freq + self.gait_freq_speed_gain * cmd_speed.clamp(0.0, 2.0)
            moving = self._is_moving_cmd() & (~self.is_jumping)
            self.gait_phase = torch.where(
                moving,
                torch.remainder(self.gait_phase + self.dt * freq, 1.0),
                torch.zeros_like(self.gait_phase),
            )

        # Advance jump timers and trigger random on-demand jumps during training
        was_jumping = self.jump_timer > 0.0
        self.jump_timer = (self.jump_timer - self.dt).clamp(min=0.0)
        just_finished = was_jumping & (self.jump_timer <= 0.0)
        self.jump_cooldown = (self.jump_cooldown - self.dt).clamp(min=0.0)
        self.jump_cooldown = torch.where(
            just_finished, torch.full_like(self.jump_cooldown, self.jump_cooldown_s), self.jump_cooldown
        )
        if not self.eval_mode:
            self.next_auto_jump_s -= self.dt
            auto_ids = ((self.next_auto_jump_s <= 0.0) & (self.jump_timer <= 0.0) & (self.jump_cooldown <= 0.0)).nonzero(
                as_tuple=False
            ).flatten()
            if len(auto_ids) > 0:
                self.trigger_jump(auto_ids)
                self.next_auto_jump_s[auto_ids] = _gs_rand_float(
                    float(self.jump_interval_range[0]), float(self.jump_interval_range[1]), (len(auto_ids),), self.device
                )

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
        self.world_lin_vel[:] = self.robot.get_vel()
        self.base_lin_vel[:] = transform_by_quat(self.world_lin_vel, inv_base_quat)
        self.base_ang_vel[:] = transform_by_quat(self.robot.get_ang(), inv_base_quat)
        self.projected_gravity = transform_by_quat(self.global_gravity, inv_base_quat)
        self.dof_pos[:] = self.robot.get_dofs_position(self.motors_dof_idx)
        self.dof_vel[:] = self.robot.get_dofs_velocity(self.motors_dof_idx)

        if self.terrain is not None:
            self.ground_height[:] = self.terrain.query_height(self.base_pos[:, 0], self.base_pos[:, 1])
        else:
            self.ground_height[:] = 0.0
        self._update_feet_state()

        resample_steps = max(1, int(float(self.cfg["resampling_time_s"]) / self.dt))
        envs_idx = ((self.episode_length_buf % resample_steps == 0) & (~self.is_jumping)).nonzero(as_tuple=False).flatten()
        self._resample_commands(envs_idx)

        # Termination & timeouts (disable periodic timeout reset during interactive eval/playback)
        if self.eval_mode:
            time_outs = torch.zeros((self.num_envs,), device=self.device, dtype=torch.bool)
        else:
            time_outs = self.episode_length_buf > self.max_episode_length
        self.reset_buf = time_outs.clone()
        self.reset_buf |= torch.abs(self.base_euler[:, 1]) > float(self.cfg["termination_if_pitch_greater_than"])
        self.reset_buf |= torch.abs(self.base_euler[:, 0]) > float(self.cfg["termination_if_roll_greater_than"])
        self.reset_buf |= (self.base_pos[:, 2] - self.ground_height) < 0.11
        if self.terrain is not None:
            margin = 2.0
            self.reset_buf |= self.base_pos[:, 0] < (self.terrain.origin_x + margin)
            self.reset_buf |= self.base_pos[:, 0] > (self.terrain.origin_x + self.terrain.size_x - margin)
            self.reset_buf |= self.base_pos[:, 1] < (self.terrain.origin_y + margin)
            self.reset_buf |= self.base_pos[:, 1] > (self.terrain.origin_y + self.terrain.size_y - margin)

        self.extras = {"time_outs": time_outs, "log": {}}

        self.rew_buf[:] = 0.0
        for name, reward_fn in self.reward_functions.items():
            rew = reward_fn() * self.reward_scales[name]
            self.rew_buf += rew
            self.episode_sums[name] += rew

        if self.amp_trainer is not None and prev_amp_obs is not None and prev_amp_valid is not None:
            next_amp_obs = self._compute_amp_obs()
            # Apply forward-trot AMP style strictly to forward locomotion (never distort pure lateral strafing,
            # reverse, in-place spin, idle standing, or jump!)
            amp_mask = prev_amp_valid & (self.commands[:, 0] >= 0.25) & (~self.is_jumping)
            r_style = self.amp_trainer.predict_style_reward(prev_amp_obs, next_amp_obs)
            # Couple style reward strictly to actual velocity tracking so standing still earns ~0 AMP reward
            vel_err = torch.sum(torch.square(self.commands[:, :2] - self.base_lin_vel[:, :2]), dim=-1)
            vel_gate = torch.exp(-vel_err / 0.60)
            amp_rew = amp_mask.float() * vel_gate * r_style * self.amp_trainer.style_reward_scale * self.dt
            self.rew_buf += amp_rew
            self.episode_sums["amp_style"] += amp_rew
            if not self.eval_mode:
                record_mask = amp_mask & (~self.reset_buf)
                if bool(record_mask.any().item()):
                    self.amp_trainer.record_transitions(prev_amp_obs[record_mask], next_amp_obs[record_mask])
            self.amp_obs_buf = next_amp_obs

        if self.reward_cfg.get("only_positive_rewards", False):
            self.rew_buf.clamp_(min=0.0)

        done_ids = self.reset_buf.nonzero(as_tuple=False).flatten()
        self.reset_idx(done_ids)

        # Reset feet_pos cache for reset envs so next finite-difference feet_vel has no teleport spike
        if len(done_ids) > 0:
            links_pos = self.robot.get_links_pos()[:, self.calf_link_indices, :]
            links_quat = self.robot.get_links_quat()[:, self.calf_link_indices, :]
            offsets = self.foot_offset_local.expand(self.num_envs, 4, 3)
            cur_feet = links_pos + transform_by_quat(offsets, links_quat)
            self.feet_pos[done_ids] = cur_feet[done_ids]
            self.feet_vel[done_ids] = 0.0
            if self.amp_trainer is not None and self.amp_obs_buf is not None:
                self.amp_obs_buf[done_ids] = self._compute_amp_obs()[done_ids]

        obs_td = self._compute_observations(reset_ids=done_ids)
        self.last_actions[:] = self.actions[:]
        self.last_dof_vel[:] = self.dof_vel[:]

        return obs_td, self.rew_buf.clone(), self.reset_buf.to(torch.bool).clone(), self.extras

    # ------------ Masks ------------
    def _walk_mask(self) -> torch.Tensor:
        return (~self.is_jumping).float()

    def _moving_walk_mask(self) -> torch.Tensor:
        return (self._is_moving_cmd() & (~self.is_jumping)).float()

    def _crouch_mask(self) -> torch.Tensor:
        return (self.is_jumping & (self.jump_progress < 0.28)).float()

    def _takeoff_mask(self) -> torch.Tensor:
        return (self.is_jumping & (self.jump_progress >= 0.28) & (self.jump_progress < 0.48)).float()

    def _flight_mask(self) -> torch.Tensor:
        return (self.is_jumping & (self.jump_progress >= 0.28) & (self.jump_progress < 0.72)).float()

    def _landing_mask(self) -> torch.Tensor:
        return (self.is_jumping & (self.jump_progress >= 0.72)).float()

    # ------------ Locomotion + Anti-Drift Rewards ------------
    def _reward_tracking_lin_vel(self) -> torch.Tensor:
        err = torch.sum(torch.square(self.commands[:, :2] - self.base_lin_vel[:, :2]), dim=1)
        sigma = float(self.reward_cfg.get("tracking_sigma", 0.25))
        return torch.exp(-err / sigma)

    def _reward_tracking_ang_vel(self) -> torch.Tensor:
        err = torch.square(self.commands[:, 2] - self.base_ang_vel[:, 2])
        sigma = float(self.reward_cfg.get("ang_vel_sigma", 0.08))
        return torch.exp(-err / sigma)

    def _reward_straight_line_drift(self) -> torch.Tensor:
        is_straight = (torch.abs(self.commands[:, 1]) < 1e-3) & (torch.abs(self.commands[:, 2]) < 1e-3)
        drift = torch.square(self.base_lin_vel[:, 1]) + 2.0 * torch.square(self.base_ang_vel[:, 2])
        return is_straight.float() * self._walk_mask() * drift

    def _reward_strafe_posture(self) -> torch.Tensor:
        """Keep torso level and heading locked during pure lateral strafing (Q/E) without suppressing leg lift."""
        is_strafe = (torch.abs(self.commands[:, 1]) >= 0.15) & (torch.abs(self.commands[:, 0]) < 0.20)
        yaw_twist = 2.0 * torch.square(self.base_ang_vel[:, 2] - self.commands[:, 2])
        vx_drift = 1.5 * torch.square(self.base_lin_vel[:, 0])
        tilt = 2.5 * torch.sum(torch.square(self.projected_gravity[:, :2]), dim=-1)
        # Penalize asymmetric front/rear leg tucking (prevents cocking RR leg up during strafe)
        thigh_asym = torch.square(self.dof_pos[:, 1] - self.dof_pos[:, 4]) + torch.square(
            self.dof_pos[:, 7] - self.dof_pos[:, 10]
        )
        return is_strafe.float() * self._walk_mask() * (yaw_twist + vx_drift + tilt + 0.25 * thigh_asym)

    def _non_forward_move_mask(self) -> torch.Tensor:
        """Active during pure lateral strafing (Q/E), in-place spinning (Left/Right), or reverse (vx < 0.25)."""
        non_fwd_cmd = (self.commands[:, 0] < 0.25) & (
            (torch.abs(self.commands[:, 1]) >= 0.15)
            | (torch.abs(self.commands[:, 2]) >= 0.25)
            | (self.commands[:, 0] <= -0.15)
        )
        return (non_fwd_cmd & (~self.is_jumping)).float()

    def _reward_non_fwd_foot_clearance(self) -> torch.Tensor:
        """Encourage crisp, symmetric 4-leg foot lifting (~9 cm) during strafing, spinning, and reverse."""
        target_h = float(self.reward_cfg.get("foot_clearance_target", 0.095))
        foot_speed_xy = torch.norm(self.feet_vel[:, :, :2], dim=-1)
        err = torch.square(self.feet_clearance - target_h)
        return self._non_forward_move_mask() * torch.sum(torch.exp(-err / 0.0035) * foot_speed_xy.clamp(max=1.5), dim=-1)

    def _reward_non_fwd_feet_air_time(self) -> torch.Tensor:
        """Encourage clean alternating 4-leg stepping (~0.18s) on touchdown during strafe/spin/reverse."""
        target_air = float(self.reward_cfg.get("target_air_time", 0.18))
        touchdown = self.first_contact_air_time > 0.0
        rew = torch.sum(((self.first_contact_air_time - target_air).clamp(-0.18, 0.18) + 0.18) * touchdown.float(), dim=-1)
        return self._non_forward_move_mask() * rew

    def _reward_leg_air_timeout(self) -> torch.Tensor:
        """Penalize any foot hovering continuously > 0.32s during non-jump states (kills cocked RR leg permanently)."""
        excess = (self.feet_air_time - 0.32).clamp(min=0.0)
        return self._walk_mask() * torch.sum(excess + 4.0 * torch.square(excess), dim=-1)

    def _reward_non_fwd_posture(self) -> torch.Tensor:
        """Keep torso level and all 4 thighs symmetrical & within normal range during BOTH strafe and in-place spin."""
        mask = self._non_forward_move_mask()
        is_strafe = ((torch.abs(self.commands[:, 1]) >= 0.15) & (torch.abs(self.commands[:, 0]) < 0.20)).float()
        is_spin = ((torch.abs(self.commands[:, 2]) >= 0.25) & (torch.abs(self.commands[:, 0]) < 0.20) & (torch.abs(self.commands[:, 1]) < 0.10)).float()
        # Prevent yaw twist during strafe & unwanted XY drift during spin
        yaw_twist = is_strafe * 2.0 * torch.square(self.base_ang_vel[:, 2] - self.commands[:, 2])
        lin_drift = is_strafe * 1.5 * torch.square(self.base_lin_vel[:, 0]) + is_spin * 1.5 * torch.sum(
            torch.square(self.base_lin_vel[:, :2]), dim=-1
        )
        tilt = 2.0 * torch.sum(torch.square(self.projected_gravity[:, :2]), dim=-1)
        # Penalize excessive thigh deviation (>17 deg from default) & left-right thigh asymmetry during spin/strafe
        thigh_idx = [1, 4, 7, 10]
        thigh_dev = (torch.abs(self.dof_pos[:, thigh_idx] - self.default_dof_pos[thigh_idx]) - 0.30).clamp(min=0.0)
        thigh_excess = 2.5 * torch.sum(torch.square(thigh_dev), dim=-1)
        thigh_asym = 0.4 * (
            torch.square(self.dof_pos[:, 1] - self.dof_pos[:, 4])
            + torch.square(self.dof_pos[:, 7] - self.dof_pos[:, 10])
        )
        return mask * (yaw_twist + lin_drift + tilt + thigh_excess + thigh_asym)

    def _reward_hip_pos(self) -> torch.Tensor:
        no_strafe = (torch.abs(self.commands[:, 1]) < 0.05).float()
        hip_err = torch.sum(torch.square(self.dof_pos[:, self.hip_indices]), dim=1)
        return no_strafe * hip_err

    def _reward_lin_vel_z(self) -> torch.Tensor:
        return self._walk_mask() * torch.square(self.base_lin_vel[:, 2])

    def _reward_ang_vel_xy(self) -> torch.Tensor:
        return torch.sum(torch.square(self.base_ang_vel[:, :2]), dim=1)

    def _reward_orientation(self) -> torch.Tensor:
        return torch.sum(torch.square(self.projected_gravity[:, :2]), dim=1)

    def _reward_base_height(self) -> torch.Tensor:
        rel_h = self.base_pos[:, 2] - self.ground_height
        return self._walk_mask() * torch.square(rel_h - float(self.reward_cfg["base_height_target"]))

    def _reward_foot_clearance(self) -> torch.Tensor:
        target_h = float(self.reward_cfg.get("foot_clearance_target", 0.11))
        foot_speed_xy = torch.norm(self.feet_vel[:, :, :2], dim=-1)
        err = torch.square(self.feet_clearance - target_h)
        return self._moving_walk_mask() * torch.sum(torch.exp(-err / 0.004) * foot_speed_xy.clamp(max=2.0), dim=-1)

    # ------------ Method 1: Diagonal Trot Gait Phase & Contact Rewards ------------
    def _reward_trot_gait_phase(self) -> torch.Tensor:
        """Reward diagonal pair (FR+RL) and (FL+RR) alternating cleanly between stance and swing."""
        leg_phase = torch.remainder(self.gait_phase.unsqueeze(1) + self.gait_phase_offsets, 1.0)  # (N, 4)
        is_stance = (leg_phase < 0.5).float()
        is_swing = 1.0 - is_stance

        # Stance legs: stay planted on ground with minimal horizontal slip
        foot_vxy_sq = torch.sum(torch.square(self.feet_vel[:, :, :2]), dim=-1)
        r_stance = torch.exp(-self.feet_clearance / 0.025) * torch.exp(-foot_vxy_sq / 0.20)

        # Swing legs: follow smooth half-sine clearance arc peaking at self.gait_swing_height
        swing_prog = ((leg_phase - 0.5) * 2.0).clamp(0.0, 1.0)
        target_h = self.gait_swing_height * torch.sin(math.pi * swing_prog)
        r_swing = torch.exp(-torch.square(self.feet_clearance - target_h) / 0.0025)

        per_leg = is_stance * r_stance + is_swing * r_swing
        return self._moving_walk_mask() * torch.mean(per_leg, dim=-1)

    def _reward_no_all_feet_air_walk(self) -> torch.Tensor:
        """Penalize all 4 feet simultaneously airborne during normal walking/trotting (kills pronking)."""
        all_air = (torch.min(self.feet_clearance, dim=-1).values > self.gait_contact_thresh).float()
        return self._moving_walk_mask() * all_air

    def _reward_feet_air_time(self) -> torch.Tensor:
        """Reward crisp alternating swing duration (~0.20s) upon touchdown."""
        target_air = float(self.reward_cfg.get("target_air_time", 0.20))
        touchdown = self.first_contact_air_time > 0.0
        rew = torch.sum(((self.first_contact_air_time - target_air).clamp(-0.20, 0.20) + 0.20) * touchdown.float(), dim=-1)
        return self._moving_walk_mask() * rew

    def _reward_feet_slip(self) -> torch.Tensor:
        """Penalize horizontal foot sliding while in ground contact."""
        in_contact = (self.feet_clearance < self.gait_contact_thresh).float()
        foot_vxy_sq = torch.sum(torch.square(self.feet_vel[:, :, :2]), dim=-1)
        return self._walk_mask() * torch.sum(in_contact * foot_vxy_sq, dim=-1)

    # ------------ Method 2: Physical Energy & Torque Regularization ------------
    def _reward_dof_power(self) -> torch.Tensor:
        """Penalize mechanical power |tau * q_dot| (pronking uses ~3x more power than trotting)."""
        return self._walk_mask() * torch.sum(torch.abs(self.torques * self.dof_vel), dim=-1)

    def _reward_torques(self) -> torch.Tensor:
        """Penalize squared motor torques for relaxed, natural locomotion."""
        return self._walk_mask() * torch.sum(torch.square(self.torques), dim=-1)

    # ------------ Stand-Still & Smoothness ------------
    def _stand_symmetry_err(self) -> torch.Tensor:
        """Left-right symmetry error across front (FR/FL) and rear (RR/RL) leg pairs."""
        # Hips should mirror (FR_hip + FL_hip = 0, RR_hip + RL_hip = 0); thighs & calves should match
        hip_sym = torch.square(self.dof_pos[:, 0] + self.dof_pos[:, 3]) + torch.square(
            self.dof_pos[:, 6] + self.dof_pos[:, 9]
        )
        thigh_sym = torch.square(self.dof_pos[:, 1] - self.dof_pos[:, 4]) + torch.square(
            self.dof_pos[:, 7] - self.dof_pos[:, 10]
        )
        calf_sym = torch.square(self.dof_pos[:, 2] - self.dof_pos[:, 5]) + torch.square(
            self.dof_pos[:, 8] - self.dof_pos[:, 11]
        )
        return hip_sym + thigh_sym + calf_sym

    def _reward_stand_pose(self) -> torch.Tensor:
        cmd_norm = torch.norm(self.commands[:, :2], dim=-1) + torch.abs(self.commands[:, 2])
        is_idle = (cmd_norm < 0.05).float() * self._walk_mask()
        rel_h = self.base_pos[:, 2] - self.ground_height
        pose_err = torch.sum(torch.square(self.dof_pos - self.default_dof_pos), dim=-1)
        sym_err = self._stand_symmetry_err()
        # Dual-funnel pull + strict left-right symmetry so all 4 legs square up symmetrically after stopping
        r_pose = 0.40 * torch.exp(-pose_err / 1.0) + 0.60 * torch.exp(-pose_err / 0.08)
        r_sym = torch.exp(-sym_err / 0.05)
        r_level = torch.exp(-torch.sum(torch.square(self.projected_gravity[:, :2]), dim=-1) / 0.0025)
        r_height = torch.exp(-torch.square(rel_h - float(self.reward_cfg["base_height_target"])) / 0.002)
        # Gate stillness bonus so Go2 is free to take 1 quick corrective step if legs are still staggered,
        # then locks all 4 feet statue-still once squared up near default_dof_pos!
        near_default = (pose_err < 0.14).float()
        r_still = (
            near_default
            * torch.exp(-torch.sum(torch.square(self.dof_vel), dim=-1) / 0.35)
            * torch.exp(-torch.sum(self.feet_clearance, dim=-1) / 0.015)
            * torch.exp(-torch.sum(torch.square(self.base_lin_vel[:, :2]), dim=-1) / 0.02)
        )
        return is_idle * (0.35 * r_pose + 0.20 * r_sym + 0.15 * r_level + 0.10 * r_height + 0.20 * r_still)

    def _reward_stand_still(self) -> torch.Tensor:
        cmd_norm = torch.norm(self.commands[:, :2], dim=-1) + torch.abs(self.commands[:, 2])
        is_idle = (cmd_norm < 0.05).float() * self._walk_mask()
        pose_err = torch.sum(torch.square(self.dof_pos - self.default_dof_pos), dim=-1)
        sym_err = self._stand_symmetry_err()
        # Only penalize lifting feet once legs are already near default_dof_pos (allows 1 corrective square-up step!)
        near_default = (pose_err < 0.14).float()
        pose_pen = 1.4 * pose_err + 1.4 * sym_err
        vel_pen = near_default * (0.2 * torch.sum(torch.square(self.dof_vel), dim=-1)) + 0.4 * torch.sum(
            torch.square(self.base_lin_vel[:, :2]), dim=-1
        )
        foot_lift = near_default * (5.0 * torch.sum(self.feet_clearance, dim=-1))
        return is_idle * (pose_pen + vel_pen + foot_lift)

    def _reward_action_rate(self) -> torch.Tensor:
        return torch.sum(torch.square(self.last_actions - self.actions), dim=1)

    def _reward_dof_acc(self) -> torch.Tensor:
        return torch.sum(torch.square((self.dof_vel - self.last_dof_vel) / self.dt), dim=1)

    def _reward_dof_vel(self) -> torch.Tensor:
        return torch.sum(torch.square(self.dof_vel), dim=1)

    def _reward_similar_to_default(self) -> torch.Tensor:
        return self._walk_mask() * torch.sum(torch.abs(self.dof_pos - self.default_dof_pos), dim=1)

    # ------------ On-Demand Jump Rewards ------------
    def _reward_jump_crouch(self) -> torch.Tensor:
        rel_h = self.base_pos[:, 2] - self.ground_height
        return self._crouch_mask() * torch.exp(-torch.square(rel_h - 0.21) / 0.008)

    def _reward_jump_takeoff_vel(self) -> torch.Tensor:
        return self._takeoff_mask() * self.world_lin_vel[:, 2].clamp(0.0, 3.0)

    def _reward_jump_airborne(self) -> torch.Tensor:
        min_foot_h = torch.min(self.feet_clearance, dim=-1).values
        airborne = (min_foot_h > 0.03).float()
        bonus = (min_foot_h / 0.25).clamp(0.0, 1.5)
        return self._flight_mask() * airborne * (0.6 + bonus)

    def _reward_jump_apex(self) -> torch.Tensor:
        rel_h = self.base_pos[:, 2] - self.ground_height
        progress = ((rel_h - 0.33) / max(self.jump_target_rel_z - 0.33, 0.1)).clamp(0.0, 1.2)
        err = torch.square(rel_h - self.jump_target_rel_z)
        return self._flight_mask() * (0.5 * progress + 0.5 * torch.exp(-err / 0.02))

    def _reward_jump_landing(self) -> torch.Tensor:
        rel_h = self.base_pos[:, 2] - self.ground_height
        return self._landing_mask() * torch.exp(-torch.square(rel_h - float(self.reward_cfg["base_height_target"])) / 0.01)
