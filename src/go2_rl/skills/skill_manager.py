"""Runtime Skill Orchestrator for Unitree Go2 inside `scripts/play.py`.

Seamlessly executes dynamic acrobatic skills and physically balanced RL dance/trick skills
on top of any locomotion environment (`Go2ParkourEnv`), then hands control cleanly back to
the active locomotion policy (`go2_amp_parkour`, `go2_trot_parkour_v2`, `go2_parkour_v4`).

Available skills:
  - backflip        : Genesis official pretrained Go2 single backflip (`assets/skills/backflip/single.pt`)
  - double_backflip : Genesis official pretrained Go2 double backflip (`assets/skills/backflip/double.pt`)
  - hopturn         : RL dance skill (online mocap `AMP_for_hardware/hopturn.txt`)
  - runningman      : RL dance skill (online mocap `motion_imitation/runningman.txt`)
  - sidestep_dance  : RL dance skill (online mocap `motion_imitation/sidesteps.txt`)
  - wave            : RL trick skill (3-leg balanced tripod greeting wave)
  - bow             : RL trick skill (dog play-bow / stretch)
  - sit             : RL trick skill (obedient upright sit)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

DANCE_SKILL_NAMES = ["hopturn", "runningman", "sidestep_dance", "wave", "bow", "sit"]
BACKFLIP_SKILL_NAMES = ["backflip", "double_backflip"]
ALL_SKILL_NAMES = BACKFLIP_SKILL_NAMES + DANCE_SKILL_NAMES


class _NormalizedMLPActor(nn.Module):
    """Lightweight standalone inference loader for an rsl-rl-lib 6.x `MLPModel` actor checkpoint."""

    def __init__(self, in_dim: int, hidden_dims: list[int], out_dim: int, device: str) -> None:
        super().__init__()
        self.register_buffer("obs_mean", torch.zeros(in_dim, dtype=torch.float32))
        self.register_buffer("obs_std", torch.ones(in_dim, dtype=torch.float32))
        layers: list[nn.Module] = []
        d = in_dim
        for h in hidden_dims:
            layers.append(nn.Linear(d, int(h)))
            layers.append(nn.ELU())
            d = int(h)
        layers.append(nn.Linear(d, out_dim))
        self.mlp = nn.Sequential(*layers)
        self.to(device)
        self.eval()

    @classmethod
    def from_rsl_rl_ckpt(cls, ckpt_path: Path, in_dim: int, hidden_dims: list[int], out_dim: int, device: str) -> "_NormalizedMLPActor":
        obj = cls(in_dim, hidden_dims, out_dim, device)
        raw = torch.load(ckpt_path, map_location=device, weights_only=False)
        sd = raw["actor_state_dict"]
        # Extract EmpiricalNormalization buffers & MLP weights from rsl-rl 6.x actor_state_dict
        if "obs_normalizer._mean" in sd:
            obj.obs_mean.copy_(sd["obs_normalizer._mean"].reshape(-1))
            obj.obs_std.copy_(sd["obs_normalizer._std"].reshape(-1).clamp(min=1e-6))
        mlp_sd = {k[len("mlp.") :]: v for k, v in sd.items() if k.startswith("mlp.")}
        obj.mlp.load_state_dict(mlp_sd, strict=True)
        obj.eval()
        return obj

    @torch.no_grad()
    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        norm_obs = (obs - self.obs_mean) / self.obs_std
        return self.mlp(norm_obs)


class SkillManager:
    """Loads pretrained acrobatic + RL dance/trick policies and orchestrates clean runtime handoffs."""

    def __init__(self, project_root: str | Path, device: str = "cuda:0") -> None:
        self.root = Path(project_root)
        self.device = device
        self.backflip_policies: dict[str, nn.Module] = {}
        self.dance_policy: _NormalizedMLPActor | None = None
        self.dance_skill_lengths: dict[str, int] = {}
        self.dance_skill_ids: dict[str, int] = {}
        self.dance_history_len = 3

        # Active skill execution state
        self.active_skill: str | None = None
        self._step_idx: int = 0
        self._total_steps: int = 0
        self._settle_steps: int = 0
        self._saved_env_params: dict[str, Any] | None = None
        self._bf_act: torch.Tensor | None = None
        self._bf_last_act: torch.Tensor | None = None
        self._dance_obs_hist: torch.Tensor | None = None
        self._dance_last_act: torch.Tensor | None = None

        self._load_available_skills()

    def _load_available_skills(self) -> None:
        # 1. Load Genesis official single & double backflip checkpoints if present
        bf_dir = self.root / "assets" / "skills" / "backflip"
        for name, fn in [("backflip", "single.pt"), ("double_backflip", "double.pt")]:
            p = bf_dir / fn
            if p.exists():
                net = nn.Sequential(
                    nn.Linear(60, 512),
                    nn.ELU(),
                    nn.Linear(512, 256),
                    nn.ELU(),
                    nn.Linear(256, 128),
                    nn.ELU(),
                    nn.Linear(128, 12),
                ).to(self.device)
                net.load_state_dict(torch.load(p, map_location=self.device, weights_only=True))
                net.eval()
                self.backflip_policies[name] = net

        # 2. Load trained Multi-Skill RL Dance & Tricks policy (`runs/go2_dance_skills`) if present
        skill_manifest = self.root / "assets" / "motions" / "skills_go2" / "manifest.json"
        dance_run_dir = self.root / "runs" / "go2_dance_skills"
        if skill_manifest.exists() and dance_run_dir.exists():
            ckpts = sorted(dance_run_dir.glob("model_*.pt"), key=lambda x: int(x.stem.split("_")[1]))
            if ckpts:
                manifest = json.loads(skill_manifest.read_text())
                skills = manifest["skills"]
                for entry in skills:
                    self.dance_skill_ids[entry["name"]] = int(entry["id"])
                    self.dance_skill_lengths[entry["name"]] = int(entry["num_frames"])
                num_skills = len(skills)
                single_dim = 3 + 3 + num_skills + 2 + 36
                in_dim = single_dim * self.dance_history_len
                self.dance_policy = _NormalizedMLPActor.from_rsl_rl_ckpt(
                    ckpts[-1], in_dim=in_dim, hidden_dims=[512, 256, 128], out_dim=12, device=self.device
                )

    @property
    def available_skills(self) -> list[str]:
        avail = list(self.backflip_policies.keys())
        if self.dance_policy is not None:
            avail.extend(self.dance_skill_ids.keys())
        return avail

    @property
    def is_running(self) -> bool:
        return self.active_skill is not None

    def start_skill(self, skill_name: str, env) -> bool:
        """Start executing `skill_name` on `env`. Returns True if skill exists and started."""
        name = skill_name.strip().lower()
        if name not in self.available_skills:
            print(f"[Skill] 动作 '{name}' 暂未加载（当前可用: {', '.join(self.available_skills) or '无'}）")
            return False

        # Cleanly cancel any previous active skill first
        if self.active_skill is not None:
            self.stop_skill(env)

        self.active_skill = name
        self._step_idx = 0
        self._saved_env_params = {
            "kp": float(env.cfg["kp"]),
            "kd": float(env.cfg["kd"]),
            "action_scale": float(env.cfg["action_scale"]),
            "term_roll": float(env.cfg["termination_if_roll_greater_than"]),
            "term_pitch": float(env.cfg["termination_if_pitch_greater_than"]),
        }

        if name in self.backflip_policies:
            env.robot.set_dofs_kp([70.0] * 12, env.motors_dof_idx)
            env.robot.set_dofs_kv([3.0] * 12, env.motors_dof_idx)
            env.cfg["action_scale"] = 0.5
            env.cfg["termination_if_roll_greater_than"] = 1000.0
            env.cfg["termination_if_pitch_greater_than"] = 1000.0
            self._total_steps = 100 if name == "backflip" else 150
            self._settle_steps = 15 if name == "backflip" else 25
            self._bf_act = torch.zeros((1, 12), device=self.device, dtype=torch.float32)
            self._bf_last_act = torch.zeros((1, 12), device=self.device, dtype=torch.float32)
            print(f"[Skill] 执行特技: {name} ({self._total_steps * env.dt:.1f}s)")
            return True

        # Multi-skill RL dance/trick policy: temporarily ensure exact trained PD gains (28.0 / 0.6 / 0.35)
        # so even early velocity models (kp=20, scale=0.25) execute all 6 skills cleanly and restore afterwards.
        env.robot.set_dofs_kp([28.0] * 12, env.motors_dof_idx)
        env.robot.set_dofs_kv([0.6] * 12, env.motors_dof_idx)
        env.cfg["action_scale"] = 0.35
        env.cfg["termination_if_roll_greater_than"] = max(55.0, float(env.cfg["termination_if_roll_greater_than"]))
        env.cfg["termination_if_pitch_greater_than"] = max(65.0, float(env.cfg["termination_if_pitch_greater_than"]))
        self._total_steps = self.dance_skill_lengths[name]
        self._settle_steps = 0
        self._dance_last_act = torch.zeros((1, 12), device=self.device, dtype=torch.float32)
        first_obs = self._build_dance_single_obs(env, name, 0)
        self._dance_obs_hist = first_obs.unsqueeze(1).expand(-1, self.dance_history_len, -1).clone()
        print(f"[Skill] 执行动作: {name} ({self._total_steps * env.dt:.1f}s)")
        return True

    def stop_skill(self, env) -> None:
        """Immediately abort active skill and restore locomotion env parameters cleanly."""
        if self._saved_env_params is not None:
            env.robot.set_dofs_kp([self._saved_env_params["kp"]] * 12, env.motors_dof_idx)
            env.robot.set_dofs_kv([self._saved_env_params["kd"]] * 12, env.motors_dof_idx)
            env.cfg["action_scale"] = self._saved_env_params["action_scale"]
            env.cfg["termination_if_roll_greater_than"] = self._saved_env_params["term_roll"]
            env.cfg["termination_if_pitch_greater_than"] = self._saved_env_params["term_pitch"]
            self._saved_env_params = None
        self.active_skill = None
        self._step_idx = 0
        self._total_steps = 0
        self._settle_steps = 0
        self._bf_act = None
        self._bf_last_act = None
        self._dance_obs_hist = None
        self._dance_last_act = None

    def _build_dance_single_obs(self, env, skill_name: str, frame_idx: int) -> torch.Tensor:
        num_skills = len(self.dance_skill_ids)
        sid = self.dance_skill_ids[skill_name]
        onehot = torch.zeros((1, num_skills), device=self.device, dtype=torch.float32)
        onehot[0, sid] = 1.0
        length = max(1, self.dance_skill_lengths[skill_name])
        phase = float(frame_idx % length) / float(length)
        ang = 2.0 * math.pi * phase
        phase_sc = torch.tensor([[math.sin(ang), math.cos(ang)]], device=self.device, dtype=torch.float32)
        last_act = self._dance_last_act if self._dance_last_act is not None else torch.zeros((1, 12), device=self.device)
        return torch.cat(
            [
                env.base_ang_vel * 0.25,
                env.projected_gravity,
                onehot,
                phase_sc,
                (env.dof_pos - env.default_dof_pos) * 1.0,
                env.dof_vel * 0.05,
                last_act,
            ],
            dim=-1,
        )

    @torch.no_grad()
    def compute_action(self, env) -> tuple[torch.Tensor, bool]:
        """Compute the 12-dim action for the current skill step. Returns (actions, finished)."""
        assert self.active_skill is not None
        name = self.active_skill

        if name in self.backflip_policies:
            if self._step_idx < self._total_steps:
                assert self._bf_act is not None and self._bf_last_act is not None
                phase = torch.tensor([[math.pi * self._step_idx / self._total_steps]], device=self.device, dtype=torch.float32)
                bf_obs = torch.cat(
                    [
                        env.base_ang_vel * 0.25,
                        env.projected_gravity,
                        (env.dof_pos - env.default_dof_pos) * 1.0,
                        env.dof_vel * 0.05,
                        self._bf_act,
                        self._bf_last_act,
                        torch.sin(phase),
                        torch.cos(phase),
                        torch.sin(phase / 2.0),
                        torch.cos(phase / 2.0),
                        torch.sin(phase / 4.0),
                        torch.cos(phase / 4.0),
                    ],
                    dim=-1,
                )
                self._bf_last_act = self._bf_act.clone()
                self._bf_act = self.backflip_policies[name](bf_obs)
                act = self._bf_act
            else:
                # Hold default neutral standing pose smoothly during brief landing settle window
                act = torch.zeros((1, 12), device=self.device, dtype=torch.float32)

            self._step_idx += 1
            finished = self._step_idx >= (self._total_steps + self._settle_steps)
            if finished:
                self.stop_skill(env)
            return act, finished

        # Multi-skill RL dance/trick policy
        assert self.dance_policy is not None and self._dance_obs_hist is not None
        single_obs = self._build_dance_single_obs(env, name, self._step_idx)
        self._dance_obs_hist = torch.roll(self._dance_obs_hist, shifts=-1, dims=1)
        self._dance_obs_hist[:, -1, :] = single_obs
        flat_obs = self._dance_obs_hist.reshape(1, -1)
        act = self.dance_policy(flat_obs)
        self._dance_last_act = act.clone()

        self._step_idx += 1
        finished = self._step_idx >= self._total_steps
        if finished:
            self.stop_skill(env)
        return act, finished
