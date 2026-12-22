"""GPU-resident AMP expert motion transition loader for Go2 real-dog mocap clips."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch


class AMPMotionLoader:
    """Loads Go2-aligned AMP motion clips and samples balanced `(s_t, s_{t+1})` transitions on GPU."""

    def __init__(self, motion_dir: str | Path, device: str | torch.device = "cuda") -> None:
        self.motion_dir = Path(motion_dir)
        self.device = torch.device(device)
        manifest_path = self.motion_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"AMP motion manifest not found at {manifest_path}. "
                f"Run `python scripts/prepare_amp_motions.py` first."
            )

        manifest = json.loads(manifest_path.read_text())
        self.amp_obs_dim = int(manifest["amp_obs_dim"])
        self.dt = float(manifest["dt"])

        states_list: list[torch.Tensor] = []
        next_states_list: list[torch.Tensor] = []
        rsi_dof_pos_list: list[torch.Tensor] = []
        rsi_dof_vel_list: list[torch.Tensor] = []
        rsi_lin_vel_list: list[torch.Tensor] = []
        rsi_rel_z_list: list[torch.Tensor] = []
        probs_list: list[float] = []
        self.clip_names: list[str] = []

        for entry in manifest["clips"]:
            npz_path = self.motion_dir / entry["file"]
            data = np.load(npz_path)
            amp_obs = torch.as_tensor(data["amp_obs"], dtype=torch.float32, device=self.device)
            dof_pos = torch.as_tensor(data["dof_pos"], dtype=torch.float32, device=self.device)
            dof_vel = torch.as_tensor(data["dof_vel"], dtype=torch.float32, device=self.device)
            base_lin_vel = torch.as_tensor(data["base_lin_vel"], dtype=torch.float32, device=self.device)
            rel_z = torch.as_tensor(data["rel_z"], dtype=torch.float32, device=self.device).reshape(-1)
            if amp_obs.shape[0] < 2:
                continue
            s_t = amp_obs[:-1]
            s_tp1 = amp_obs[1:]
            dp_t, dv_t, lv_t, rz_t = dof_pos[:-1], dof_vel[:-1], base_lin_vel[:-1], rel_z[:-1]
            # If cyclic clip, also include the wrap-around transition (last -> first)
            if bool(entry.get("loop", False)):
                s_t = torch.cat([s_t, amp_obs[-1:]], dim=0)
                s_tp1 = torch.cat([s_tp1, amp_obs[:1]], dim=0)
                dp_t = torch.cat([dp_t, dof_pos[-1:]], dim=0)
                dv_t = torch.cat([dv_t, dof_vel[-1:]], dim=0)
                lv_t = torch.cat([lv_t, base_lin_vel[-1:]], dim=0)
                rz_t = torch.cat([rz_t, rel_z[-1:]], dim=0)

            n_trans = int(s_t.shape[0])
            per_trans_w = float(entry["weight"]) / max(n_trans, 1)
            states_list.append(s_t)
            next_states_list.append(s_tp1)
            rsi_dof_pos_list.append(dp_t)
            rsi_dof_vel_list.append(dv_t)
            rsi_lin_vel_list.append(lv_t)
            rsi_rel_z_list.append(rz_t)
            probs_list.extend([per_trans_w] * n_trans)
            self.clip_names.append(entry["name"])

        self.expert_s = torch.cat(states_list, dim=0)  # (M, D)
        self.expert_s_next = torch.cat(next_states_list, dim=0)  # (M, D)
        self.rsi_dof_pos = torch.cat(rsi_dof_pos_list, dim=0)  # (M, 12)
        self.rsi_dof_vel = torch.cat(rsi_dof_vel_list, dim=0)  # (M, 12)
        self.rsi_lin_vel = torch.cat(rsi_lin_vel_list, dim=0)  # (M, 3)
        self.rsi_rel_z = torch.cat(rsi_rel_z_list, dim=0)  # (M,)
        self.num_transitions = int(self.expert_s.shape[0])

        probs = torch.tensor(probs_list, dtype=torch.float64, device=self.device)
        probs = probs / probs.sum()
        # Cumulative distribution for ultra-fast GPU inverse-CDF sampling without multinomial limits
        self.cdf = torch.cumsum(probs, dim=0).to(torch.float32)
        self.cdf[-1] = 1.0

    def sample_transitions(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample a weighted batch of `(s_t, s_{t+1})` expert transitions directly on GPU."""
        u = torch.rand((batch_size,), device=self.device, dtype=torch.float32)
        idx = torch.searchsorted(self.cdf, u).clamp(0, self.num_transitions - 1)
        return self.expert_s[idx], self.expert_s_next[idx]

    def sample_rsi_states(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample Reference State Initialization (RSI) poses & velocities directly on GPU."""
        u = torch.rand((batch_size,), device=self.device, dtype=torch.float32)
        idx = torch.searchsorted(self.cdf, u).clamp(0, self.num_transitions - 1)
        return (
            self.rsi_dof_pos[idx],
            self.rsi_dof_vel[idx],
            self.rsi_lin_vel[idx],
            self.rsi_rel_z[idx],
        )

    def summary_stats(self) -> dict[str, float]:
        return {
            "num_clips": float(len(self.clip_names)),
            "num_transitions": float(self.num_transitions),
            "amp_obs_dim": float(self.amp_obs_dim),
        }
