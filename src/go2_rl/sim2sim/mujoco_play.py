"""Sim2Sim scaffold: verify an exported ONNX policy inside standard MuJoCo (decoupled from Genesis).

Usage once you place a Unitree Go2 MJCF scene XML (e.g. from unitree_mujoco / mujoco_menagerie) at assets/go2_mjcf/scene.xml:
    python -m go2_rl.sim2sim.mujoco_play --mjcf assets/go2_mjcf/scene.xml --onnx runs/go2_velocity/policy.onnx
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run exported Go2 ONNX policy in MuJoCo for Sim2Sim check")
    parser.add_argument("--mjcf", type=str, required=True, help="Path to Go2 MuJoCo scene XML")
    parser.add_argument("--onnx", type=str, default=None, help="Path to exported policy.onnx (optional)")
    parser.add_argument("--vx", type=float, default=0.8, help="Forward velocity command")
    parser.add_argument("--vy", type=float, default=0.0, help="Lateral velocity command")
    parser.add_argument("--wz", type=float, default=0.0, help="Yaw velocity command")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    mjcf_path = Path(args.mjcf)
    if not mjcf_path.exists():
        raise FileNotFoundError(
            f"MJCF file not found: {mjcf_path}\n"
            "Tip: download Unitree Go2 MJCF from mujoco_menagerie (unitree_go2) into assets/go2_mjcf/."
        )

    model = mujoco.MjModel.from_xml_path(str(mjcf_path))
    data = mujoco.MjData(model)
    print(f"Loaded MuJoCo model: nq={model.nq}, nv={model.nv}, nu={model.nu}")
    if args.onnx:
        print(f"ONNX policy path: {args.onnx} (wire onnxruntime session here once joint order is verified)")

    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            step_start = time.time()
            mujoco.mj_step(model, data)
            viewer.sync()
            dt = model.opt.timestep - (time.time() - step_start)
            if dt > 0:
                time.sleep(dt)


if __name__ == "__main__":
    main()
