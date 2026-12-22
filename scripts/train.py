"""Train Unitree Go2 policies (velocity / rough terrain / stairs / jump / parkour) with Genesis + rsl-rl-lib 6.x."""

from __future__ import annotations

import argparse
from pathlib import Path

import genesis as gs
import torch
from rsl_rl.runners import OnPolicyRunner

from go2_rl.envs import Go2JumpEnv, Go2ParkourEnv, Go2SkillsEnv, Go2VelocityEnv
from go2_rl.imitation import AMPTrainer
from go2_rl.utils import load_config, save_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Go2 policies with Genesis + RSL-RL")
    parser.add_argument("-c", "--config", type=str, default="configs/go2_velocity.yaml", help="Path to YAML config")
    parser.add_argument("-e", "--exp-name", type=str, default="go2_velocity", help="Experiment name under runs/")
    parser.add_argument("-B", "--num-envs", type=int, default=2048, help="Number of parallel environments")
    parser.add_argument("--max-iterations", type=int, default=None, help="Override max training iterations")
    parser.add_argument("--save-interval", type=int, default=None, help="Override checkpoint save interval")
    parser.add_argument("--show-viewer", action="store_true", help="Open Genesis GUI viewer during training")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint (.pt) to resume from")
    parser.add_argument("--export-onnx", action="store_true", help="Export policy.onnx after training")
    return parser.parse_args()


def _resolve_env_cls(task: str):
    if task == "jump":
        return Go2JumpEnv
    if task == "parkour":
        return Go2ParkourEnv
    if task == "skills":
        return Go2SkillsEnv
    return Go2VelocityEnv


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    env_cfg = cfg["env"]
    train_cfg = cfg["train"]

    if args.max_iterations is not None:
        train_cfg["max_iterations"] = args.max_iterations
    if args.save_interval is not None:
        train_cfg["save_interval"] = args.save_interval

    log_dir = Path("runs") / args.exp_name
    log_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, log_dir / "config.yaml")

    backend = gs.gpu if torch.cuda.is_available() else gs.cpu
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    gs.init(backend=backend, logging_level="warning")

    env_cls = _resolve_env_cls(env_cfg.get("task", "velocity"))
    env = env_cls(
        num_envs=args.num_envs,
        env_cfg=env_cfg,
        show_viewer=args.show_viewer,
        device=device,
    )

    amp_cfg = cfg.get("amp", {})
    amp_trainer: AMPTrainer | None = None
    if amp_cfg.get("enabled", False):
        if not hasattr(env, "attach_amp_trainer"):
            raise ValueError(f"AMP is enabled in config, but {env_cls.__name__} does not support attach_amp_trainer().")
        amp_trainer = AMPTrainer(amp_cfg, device=device)
        env.attach_amp_trainer(amp_trainer)
        env.reset()
        stats = amp_trainer.motion_loader.summary_stats()
        print(
            f"[AMP] Loaded {int(stats['num_clips'])} Go2-aligned dog mocap clips "
            f"({int(stats['num_transitions'])} transitions, obs_dim={int(stats['amp_obs_dim'])})"
        )

    runner = OnPolicyRunner(env, train_cfg, log_dir=str(log_dir), device=device)
    if args.resume:
        runner.load(args.resume)
        new_lr = float(train_cfg["algorithm"]["learning_rate"])
        runner.alg.learning_rate = new_lr
        for pg in runner.alg.optimizer.param_groups:
            pg["lr"] = new_lr
        if amp_trainer is not None:
            disc_ckpt = Path(args.resume).parent / "amp_disc.pt"
            if disc_ckpt.exists():
                amp_trainer.load_state_dict(torch.load(disc_ckpt, map_location=device, weights_only=False))
                print(f"[AMP] Resumed discriminator state from {disc_ckpt}")
        print(f"Resumed weights from {args.resume} with lr={new_lr}")

    if amp_trainer is not None:
        save_interval = int(train_cfg["save_interval"])
        max_iters = int(train_cfg["max_iterations"])

        def _amp_iter_callback(runner_ref, it: int, loss_dict: dict, stats_dict: dict) -> None:
            metrics = amp_trainer.update()
            loss_dict["amp_disc"] = metrics["amp_disc_loss"]
            loss_dict["amp_grad_pen"] = metrics["amp_grad_pen"]
            stats_dict["amp_expert_d"] = metrics["amp_expert_logit"]
            stats_dict["amp_policy_d"] = metrics["amp_policy_logit"]
            if it % save_interval == 0 or it == max_iters - 1:
                torch.save(amp_trainer.state_dict(), log_dir / "amp_disc.pt")

        runner.iteration_callbacks.append(_amp_iter_callback)

    runner.learn(num_learning_iterations=int(train_cfg["max_iterations"]), init_at_random_ep_len=True)

    if args.export_onnx:
        runner.export_policy_to_onnx(str(log_dir), filename="policy.onnx")
        print(f"Exported ONNX policy to {log_dir / 'policy.onnx'}")


if __name__ == "__main__":
    main()
