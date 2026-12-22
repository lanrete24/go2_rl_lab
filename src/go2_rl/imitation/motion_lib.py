"""Phase 2 scaffold: reference motion library and DeepMimic-style imitation rewards.

Expected `.npz` motion clip format (aligned with Go2 12-DOF joint order in config):
- fps: float scalar
- root_pos: (T, 3) float32
- root_quat: (T, 4) float32 (w, x, y, z)
- root_lin_vel: (T, 3) float32
- root_ang_vel: (T, 3) float32
- dof_pos: (T, 12) float32
- dof_vel: (T, 12) float32
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


@dataclass
class MotionClip:
    fps: float
    root_pos: torch.Tensor
    root_quat: torch.Tensor
    root_lin_vel: torch.Tensor
    root_ang_vel: torch.Tensor
    dof_pos: torch.Tensor
    dof_vel: torch.Tensor

    @property
    def num_frames(self) -> int:
        return int(self.dof_pos.shape[0])

    @property
    def duration_s(self) -> float:
        return (self.num_frames - 1) / self.fps


class MotionLib:
    """Loads `.npz` reference trajectories and supports batched time-indexed queries (for RSI & tracking)."""

    def __init__(self, npz_path: str | Path, device: str | torch.device = "cuda") -> None:
        self.device = torch.device(device)
        data = np.load(npz_path)
        self.clip = MotionClip(
            fps=float(data["fps"]),
            root_pos=torch.as_tensor(data["root_pos"], dtype=torch.float32, device=self.device),
            root_quat=torch.as_tensor(data["root_quat"], dtype=torch.float32, device=self.device),
            root_lin_vel=torch.as_tensor(data["root_lin_vel"], dtype=torch.float32, device=self.device),
            root_ang_vel=torch.as_tensor(data["root_ang_vel"], dtype=torch.float32, device=self.device),
            dof_pos=torch.as_tensor(data["dof_pos"], dtype=torch.float32, device=self.device),
            dof_vel=torch.as_tensor(data["dof_vel"], dtype=torch.float32, device=self.device),
        )

    def sample_times(self, num_envs: int) -> torch.Tensor:
        """Sample random reference times for Reference State Initialization (RSI)."""
        return torch.rand((num_envs,), device=self.device) * max(self.clip.duration_s, 1e-6)

    def query(self, times: torch.Tensor) -> dict[str, torch.Tensor]:
        """Linearly interpolate reference pose and velocity at given timestamps."""
        phase = torch.remainder(times, max(self.clip.duration_s, 1e-6))
        frame_f = phase * self.clip.fps
        idx0 = torch.floor(frame_f).long().clamp(0, self.clip.num_frames - 2)
        idx1 = idx0 + 1
        alpha = (frame_f - idx0.float()).unsqueeze(-1)

        def _lerp(arr: torch.Tensor) -> torch.Tensor:
            return (1.0 - alpha) * arr[idx0] + alpha * arr[idx1]

        root_quat = _lerp(self.clip.root_quat)
        root_quat = root_quat / (torch.norm(root_quat, dim=-1, keepdim=True) + 1e-8)

        return {
            "root_pos": _lerp(self.clip.root_pos),
            "root_quat": root_quat,
            "root_lin_vel": _lerp(self.clip.root_lin_vel),
            "root_ang_vel": _lerp(self.clip.root_ang_vel),
            "dof_pos": _lerp(self.clip.dof_pos),
            "dof_vel": _lerp(self.clip.dof_vel),
        }


def compute_imitation_rewards(
    sim_dof_pos: torch.Tensor,
    sim_dof_vel: torch.Tensor,
    sim_root_lin_vel: torch.Tensor,
    ref_state: dict[str, torch.Tensor],
    sigma_pos: float = 0.5,
    sigma_vel: float = 2.0,
    sigma_root_vel: float = 0.5,
) -> dict[str, torch.Tensor]:
    """DeepMimic-style exponential tracking rewards (ready to plug into a subclass of Go2VelocityEnv)."""
    pos_err = torch.sum(torch.square(sim_dof_pos - ref_state["dof_pos"]), dim=-1)
    vel_err = torch.sum(torch.square(sim_dof_vel - ref_state["dof_vel"]), dim=-1)
    root_vel_err = torch.sum(torch.square(sim_root_lin_vel - ref_state["root_lin_vel"]), dim=-1)
    return {
        "imitation_dof_pos": torch.exp(-pos_err / sigma_pos),
        "imitation_dof_vel": torch.exp(-vel_err / sigma_vel),
        "imitation_root_vel": torch.exp(-root_vel_err / sigma_root_vel),
    }
