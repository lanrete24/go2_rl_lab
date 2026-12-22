"""Adversarial Motion Priors (AMP) discriminator, running normalizer, replay buffer, and trainer.

Implements LSGAN discriminator + R1 gradient penalty following:
- Peng et al. (SIGGRAPH 2021), "AMP: Adversarial Motion Priors for Stylized Physics-Based Character Control"
- Escontrela et al. (IROS 2022), "Adversarial Motion Priors Make Good Substitutes for Complex Reward Functions"
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from torch import autograd

from .amp_motion_loader import AMPMotionLoader


class RunningMeanStd(nn.Module):
    """Online Welford running normalizer for AMP state vectors."""

    def __init__(self, dim: int, eps: float = 1e-4, clip: float = 10.0) -> None:
        super().__init__()
        self.clip = float(clip)
        self.register_buffer("mean", torch.zeros(dim, dtype=torch.float32))
        self.register_buffer("var", torch.ones(dim, dtype=torch.float32))
        self.register_buffer("count", torch.tensor(eps, dtype=torch.float64))

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        if x.numel() == 0:
            return
        x_f = x.detach().to(torch.float32)
        batch_mean = x_f.mean(dim=0)
        batch_var = x_f.var(dim=0, unbiased=False)
        batch_count = float(x_f.shape[0])

        delta = batch_mean - self.mean
        tot_count = float(self.count.item()) + batch_count
        new_mean = self.mean + delta * (batch_count / tot_count)
        m_a = self.var * float(self.count.item())
        m_b = batch_var * batch_count
        m2 = m_a + m_b + torch.square(delta) * (float(self.count.item()) * batch_count / tot_count)
        new_var = m2 / tot_count

        self.mean.copy_(new_mean)
        self.var.copy_(new_var.clamp(min=1e-6))
        self.count.fill_(tot_count)

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        std = torch.sqrt(self.var + 1e-6)
        return torch.clamp((x - self.mean) / std, -self.clip, self.clip)


class AMPReplayBuffer:
    """GPU ring buffer storing recent policy `(s_t, s_{t+1})` transitions for discriminator stability."""

    def __init__(self, obs_dim: int, capacity: int = 200_000, device: str | torch.device = "cuda") -> None:
        self.device = torch.device(device)
        self.capacity = int(capacity)
        self.states = torch.zeros((self.capacity, obs_dim), dtype=torch.float32, device=self.device)
        self.next_states = torch.zeros((self.capacity, obs_dim), dtype=torch.float32, device=self.device)
        self.ptr = 0
        self.size = 0

    @torch.no_grad()
    def insert(self, s: torch.Tensor, s_next: torch.Tensor) -> None:
        n = int(s.shape[0])
        if n == 0:
            return
        if n >= self.capacity:
            self.states.copy_(s[-self.capacity :])
            self.next_states.copy_(s_next[-self.capacity :])
            self.ptr = 0
            self.size = self.capacity
            return

        end = self.ptr + n
        if end <= self.capacity:
            self.states[self.ptr : end].copy_(s)
            self.next_states[self.ptr : end].copy_(s_next)
        else:
            first = self.capacity - self.ptr
            second = n - first
            self.states[self.ptr :].copy_(s[:first])
            self.next_states[self.ptr :].copy_(s_next[:first])
            self.states[:second].copy_(s[first:])
            self.next_states[:second].copy_(s_next[first:])
        self.ptr = end % self.capacity
        self.size = min(self.size + n, self.capacity)

    def sample(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self.size == 0:
            raise RuntimeError("AMPReplayBuffer is empty.")
        idx = torch.randint(0, self.size, (batch_size,), device=self.device)
        return self.states[idx], self.next_states[idx]


class AMPDiscriminator(nn.Module):
    """LSGAN discriminator mapping normalized `(s_t, s_{t+1})` to style authenticity logit."""

    def __init__(self, state_dim: int, hidden_dims: tuple[int, ...] | list[int] = (512, 256)) -> None:
        super().__init__()
        self.state_dim = int(state_dim)
        layers: list[nn.Module] = []
        in_dim = 2 * self.state_dim
        for h in hidden_dims:
            layers.append(nn.Linear(in_dim, int(h)))
            layers.append(nn.ELU())
            in_dim = int(h)
        self.trunk = nn.Sequential(*layers)
        self.head = nn.Linear(in_dim, 1)

        # Smooth orthogonal init for stable early logits near 0
        for m in self.trunk.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=1.0)
                nn.init.zeros_(m.bias)
        nn.init.uniform_(self.head.weight, -0.05, 0.05)
        nn.init.zeros_(self.head.bias)

    def forward(self, s: torch.Tensor, s_next: torch.Tensor) -> torch.Tensor:
        return self.head(self.trunk(torch.cat([s, s_next], dim=-1)))

    def compute_grad_penalty(self, expert_s: torch.Tensor, expert_s_next: torch.Tensor, grad_pen_coef: float) -> torch.Tensor:
        x = torch.cat([expert_s, expert_s_next], dim=-1).detach().requires_grad_(True)
        d = self.head(self.trunk(x))
        grad = autograd.grad(
            outputs=d,
            inputs=x,
            grad_outputs=torch.ones_like(d),
            create_graph=True,
            retain_graph=True,
            only_inputs=True,
        )[0]
        return grad_pen_coef * grad.pow(2).sum(dim=-1).mean()


class AMPTrainer:
    """Manages AMP expert loader, discriminator, normalizer, replay buffer, and per-iteration updates."""

    def __init__(self, amp_cfg: dict[str, Any], device: str | torch.device = "cuda") -> None:
        self.cfg = amp_cfg
        self.device = torch.device(device)
        self.motion_loader = AMPMotionLoader(amp_cfg["motion_dir"], device=self.device)
        self.obs_dim = self.motion_loader.amp_obs_dim

        hidden_dims = amp_cfg.get("disc_hidden_dims", [512, 256])
        self.disc = AMPDiscriminator(self.obs_dim, hidden_dims=hidden_dims).to(self.device)
        self.normalizer = RunningMeanStd(self.obs_dim).to(self.device)
        self.replay = AMPReplayBuffer(
            obs_dim=self.obs_dim,
            capacity=int(amp_cfg.get("replay_buffer_size", 200_000)),
            device=self.device,
        )

        # Warm-start normalizer with expert dataset statistics so step-0 rewards are well-scaled
        self.normalizer.update(self.motion_loader.expert_s)

        lr = float(amp_cfg.get("disc_lr", 1.0e-4))
        trunk_wd = float(amp_cfg.get("trunk_weight_decay", 1.0e-4))
        head_wd = float(amp_cfg.get("head_weight_decay", 1.0e-2))
        self.optimizer = torch.optim.Adam(
            [
                {"params": self.disc.trunk.parameters(), "weight_decay": trunk_wd},
                {"params": self.disc.head.parameters(), "weight_decay": head_wd},
            ],
            lr=lr,
        )
        self.grad_pen_coef = float(amp_cfg.get("grad_pen_coef", 10.0))
        self.batch_size = int(amp_cfg.get("disc_batch_size", 1024))
        self.updates_per_iter = int(amp_cfg.get("disc_updates_per_iter", 2))
        self.style_reward_scale = float(amp_cfg.get("style_reward_scale", 3.5))
        self.max_grad_norm = float(amp_cfg.get("disc_max_grad_norm", 1.0))
        self.disc_input_noise = float(amp_cfg.get("disc_input_noise", 0.05))

    @torch.no_grad()
    def record_transitions(self, s: torch.Tensor, s_next: torch.Tensor) -> None:
        if s.shape[0] > 0:
            self.replay.insert(s.detach(), s_next.detach())

    @torch.no_grad()
    def predict_style_reward(self, s: torch.Tensor, s_next: torch.Tensor) -> torch.Tensor:
        """Compute bounded LSGAN style reward in [0, 1]: clamp(1 - 0.25 * (D - 1)^2, min=0)."""
        self.disc.eval()
        s_n = self.normalizer.normalize(s)
        sn_n = self.normalizer.normalize(s_next)
        d = self.disc(s_n, sn_n).squeeze(-1)
        rew = torch.clamp(1.0 - 0.25 * torch.square(d - 1.0), min=0.0)
        self.disc.train()
        return rew

    def update(self) -> dict[str, float]:
        """Run `updates_per_iter` LSGAN + R1 gradient penalty discriminator steps."""
        if self.replay.size < max(64, self.batch_size // 4):
            return {
                "amp_disc_loss": 0.0,
                "amp_grad_pen": 0.0,
                "amp_expert_logit": 0.0,
                "amp_policy_logit": 0.0,
            }

        self.disc.train()
        tot_disc = 0.0
        tot_gp = 0.0
        tot_exp_d = 0.0
        tot_pol_d = 0.0

        for _ in range(self.updates_per_iter):
            pol_s, pol_sn = self.replay.sample(self.batch_size)
            exp_s, exp_sn = self.motion_loader.sample_transitions(self.batch_size)

            # Update running normalizer with balanced mix of policy + expert frames
            self.normalizer.update(pol_s)
            self.normalizer.update(exp_s)

            pol_s_n = self.normalizer.normalize(pol_s)
            pol_sn_n = self.normalizer.normalize(pol_sn)
            exp_s_n = self.normalizer.normalize(exp_s)
            exp_sn_n = self.normalizer.normalize(exp_sn)

            if self.disc_input_noise > 0.0:
                pol_s_n = pol_s_n + self.disc_input_noise * torch.randn_like(pol_s_n)
                pol_sn_n = pol_sn_n + self.disc_input_noise * torch.randn_like(pol_sn_n)
                exp_s_n = exp_s_n + self.disc_input_noise * torch.randn_like(exp_s_n)
                exp_sn_n = exp_sn_n + self.disc_input_noise * torch.randn_like(exp_sn_n)

            pol_d = self.disc(pol_s_n, pol_sn_n)
            exp_d = self.disc(exp_s_n, exp_sn_n)

            exp_loss = torch.mean(torch.square(exp_d - 1.0))
            pol_loss = torch.mean(torch.square(pol_d + 1.0))
            disc_loss = 0.5 * (exp_loss + pol_loss)
            grad_pen = self.disc.compute_grad_penalty(exp_s_n, exp_sn_n, self.grad_pen_coef)
            loss = disc_loss + grad_pen

            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.disc.parameters(), self.max_grad_norm)
            self.optimizer.step()

            tot_disc += float(disc_loss.item())
            tot_gp += float(grad_pen.item())
            tot_exp_d += float(exp_d.mean().item())
            tot_pol_d += float(pol_d.mean().item())

        n = float(self.updates_per_iter)
        return {
            "amp_disc_loss": tot_disc / n,
            "amp_grad_pen": tot_gp / n,
            "amp_expert_logit": tot_exp_d / n,
            "amp_policy_logit": tot_pol_d / n,
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "disc": self.disc.state_dict(),
            "normalizer": self.normalizer.state_dict(),
            "optimizer": self.optimizer.state_dict(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.disc.load_state_dict(state["disc"])
        self.normalizer.load_state_dict(state["normalizer"])
        if "optimizer" in state:
            self.optimizer.load_state_dict(state["optimizer"])
