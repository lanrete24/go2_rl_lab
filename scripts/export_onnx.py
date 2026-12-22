"""Export a trained RSL-RL checkpoint (.pt) to a lightweight ONNX file for MuJoCo Sim2Sim or ROS2 deployment."""

from __future__ import annotations

import argparse
from pathlib import Path

import genesis as gs
from rsl_rl.runners import OnPolicyRunner

from go2_rl.envs import Go2JumpEnv, Go2ParkourEnv, Go2VelocityEnv
from go2_rl.utils import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export RSL-RL Go2 policy checkpoint to ONNX")
    parser.add_argument("--ckpt", type=str, required=True, help="Path to model_*.pt checkpoint")
    parser.add_argument("-c", "--config", type=str, default=None, help="Config YAML (defaults to ckpt_dir/config.yaml)")
    parser.add_argument("-o", "--output-dir", type=str, default=None, help="Output directory (defaults to ckpt parent)")
    parser.add_argument("--filename", type=str, default="policy.onnx", help="Output ONNX filename")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ckpt_path = Path(args.ckpt)
    cfg_path = Path(args.config) if args.config else (ckpt_path.parent / "config.yaml")
    cfg = load_config(cfg_path)
    out_dir = Path(args.output_dir) if args.output_dir else ckpt_path.parent

    gs.init(backend=gs.cpu, logging_level="warning")
    task = cfg["env"].get("task", "velocity")
    env_cls = Go2JumpEnv if task == "jump" else (Go2ParkourEnv if task == "parkour" else Go2VelocityEnv)
    env = env_cls(num_envs=1, env_cfg=cfg["env"], show_viewer=False, device="cpu", eval_mode=True)
    runner = OnPolicyRunner(env, cfg["train"], log_dir=None, device="cpu")
    runner.load(str(ckpt_path))
    runner.export_policy_to_onnx(str(out_dir), filename=args.filename)
    print(f"Exported ONNX policy -> {out_dir / args.filename}")


if __name__ == "__main__":
    main()
