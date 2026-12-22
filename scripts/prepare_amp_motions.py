"""Retarget real-dog mocap clips (escontra/AMP_for_hardware) to exact Unitree Go2 kinematics for AMP training.

Each raw `.txt` clip (from Unitree A1 retargeted dog mocap, already in [FR, FL, RR, RL] order) is:
1. Resampled cleanly to 50 Hz (dt = 0.02s, matching Go2ParkourEnv control step).
2. Passed through Go2's exact Genesis URDF forward kinematics to recompute `feet_pos_base` and `rel_z`,
   eliminating the ~6.5% A1-vs-Go2 link-length gap that would otherwise cause trivial discriminator separation.
3. Augmented with exact left-right mirrored twins (FR<->FL, RR<->RL, hip negated, y negated, roll/yaw negated)
   so the expert distribution is 100% left-right symmetric with zero yaw bias.
4. For `trot0` and `trot1`, also exported at 1.30x cadence (`trot*_fast`) so high-speed running (1.5-2.0 m/s)
   has natural fast-trot reference transitions without discriminator penalty.

Outputs lightweight `.npz` files + `manifest.json` under `assets/motions/amp_dog/`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import genesis as gs
import numpy as np
import torch
from genesis.utils.geom import inv_quat, transform_by_quat

JOINT_NAMES = [
    "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
    "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
    "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
    "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
]
CALF_NAMES = ["FR_calf", "FL_calf", "RR_calf", "RL_calf"]
FOOT_OFFSET_LOCAL = (0.0, 0.0, -0.213)
FOOT_RADIUS = 0.022
TARGET_DT = 0.02

# Balanced pure canine diagonal trot clips (original + LR mirror split 50/50)
# Covers 1.0x cruise trot (~1.15 m/s) and 1.3x fast trot (~1.6-2.0 m/s) with 100% left-right symmetry.
# Excludes low-velocity in-place turns so standing still can never fool the AMP discriminator.
CLIP_SPECS: list[dict] = [
    {"src": "trot0.txt", "name": "trot0", "speed_scale": 1.0, "weight": 0.325},
    {"src": "trot1.txt", "name": "trot1", "speed_scale": 1.0, "weight": 0.325},
    {"src": "trot0.txt", "name": "trot0_fast", "speed_scale": 1.30, "weight": 0.175},
    {"src": "trot1.txt", "name": "trot1_fast", "speed_scale": 1.30, "weight": 0.175},
]


def _resample_cyclic_or_linear(arr: np.ndarray, src_dt: float, dst_dt: float, speed_scale: float, loop: bool) -> np.ndarray:
    """Resample (T, D) trajectory from src_dt to dst_dt at given playback speed_scale."""
    n_src = arr.shape[0]
    dur = (n_src - 1) * src_dt / speed_scale
    n_dst = max(4, int(round(dur / dst_dt)) + 1)
    t_dst = np.linspace(0.0, (n_src - 1), n_dst, dtype=np.float64)
    idx0 = np.floor(t_dst).astype(np.int64)
    idx1 = np.minimum(idx0 + 1, n_src - 1)
    alpha = (t_dst - idx0)[:, None].astype(np.float32)
    out = (1.0 - alpha) * arr[idx0] + alpha * arr[idx1]
    if loop and n_dst > 2:
        # Smooth seam slightly if cyclic clip
        out[-1] = out[0]
    return out.astype(np.float32)


def _mirror_clip(
    dof_pos: np.ndarray,
    dof_vel: np.ndarray,
    feet_pos_base: np.ndarray,
    base_lin_vel: np.ndarray,
    base_ang_vel: np.ndarray,
    rel_z: np.ndarray,
) -> dict[str, np.ndarray]:
    """Exact left-right reflection across the sagittal (x-z) plane for [FR, FL, RR, RL]."""
    # Swap FR(0:3) <-> FL(3:6), RR(6:9) <-> RL(9:12), and negate hip joint (idx 0, 3, 6, 9)
    def _mirror_12(x: np.ndarray) -> np.ndarray:
        fr, fl, rr, rl = x[:, 0:3], x[:, 3:6], x[:, 6:9], x[:, 9:12]
        m = np.concatenate([fl, fr, rl, rr], axis=1).copy()
        m[:, [0, 3, 6, 9]] *= -1.0
        return m

    fp = feet_pos_base.reshape(-1, 4, 3)
    fp_m = fp[:, [1, 0, 3, 2], :].copy()
    fp_m[:, :, 1] *= -1.0

    lv_m = base_lin_vel.copy()
    lv_m[:, 1] *= -1.0

    av_m = base_ang_vel.copy()
    av_m[:, 0] *= -1.0  # roll rate flips
    av_m[:, 2] *= -1.0  # yaw rate flips

    return {
        "dof_pos": _mirror_12(dof_pos),
        "dof_vel": _mirror_12(dof_vel),
        "feet_pos_base": fp_m.reshape(-1, 12),
        "base_lin_vel": lv_m,
        "base_ang_vel": av_m,
        "rel_z": rel_z.copy(),
    }


def _compute_go2_fk(
    robot,
    dofs_idx: list[int],
    calf_idx: list[int],
    dof_pos_np: np.ndarray,
    device: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate exact Go2 URDF forward kinematics for every frame to obtain feet_pos_base (T, 12) and rel_z (T, 1)."""
    foff = torch.tensor(FOOT_OFFSET_LOCAL, device=device, dtype=gs.tc_float).view(1, 1, 3)
    n_frames = dof_pos_np.shape[0]
    feet_base_list = []
    rel_z_list = []

    for i in range(n_frames):
        jp = torch.tensor(dof_pos_np[i], device=device, dtype=gs.tc_float).unsqueeze(0)
        robot.set_dofs_position(jp, dofs_idx_local=dofs_idx, zero_velocity=True)
        bpos = robot.get_pos()  # (1, 3)
        bquat = robot.get_quat()  # (1, 4)
        lpos = robot.get_links_pos()[:, calf_idx, :]  # (1, 4, 3)
        lquat = robot.get_links_quat()[:, calf_idx, :]  # (1, 4, 4)
        fworld = lpos + transform_by_quat(foff, lquat)
        fbase = transform_by_quat(
            fworld - bpos.unsqueeze(1),
            inv_quat(bquat).unsqueeze(1).expand(-1, 4, -1),
        )[0]  # (4, 3)
        # Ground-relative torso height assuming the lowest stance foot rests on the ground
        min_foot_z = float(torch.min(fbase[:, 2]).item())
        rz = -min_foot_z + FOOT_RADIUS
        feet_base_list.append(fbase.reshape(12).cpu().numpy())
        rel_z_list.append(rz)

    return np.asarray(feet_base_list, dtype=np.float32), np.asarray(rel_z_list, dtype=np.float32)[:, None]


def build_amp_obs(
    dof_pos: np.ndarray,
    feet_pos_base: np.ndarray,
    dof_vel: np.ndarray,
    base_lin_vel: np.ndarray,
    base_ang_vel: np.ndarray,
    rel_z: np.ndarray,
) -> np.ndarray:
    """Assemble 24-dim terrain-invariant, non-saturating AMP limb observation per frame.

    Layout (24 dims; transition `(s_t, s_{t+1})` = 48 dims):
      [0:12]  dof_pos (FR, FL, RR, RL)
      [12:24] feet_pos_base (FR, FL, RR, RL xyz in base frame)

    Consecutive frames `(s_t, s_{t+1})` implicitly encode smooth limb velocities and diagonal
    foot phasing without high-frequency Genesis contact-velocity artifacts that saturate the
    discriminator. Standing-still exploitation is prevented by Reference State Initialization (RSI)
    and velocity-tracking gating in Go2ParkourEnv.
    """
    return np.concatenate([dof_pos, feet_pos_base], axis=-1).astype(np.float32)


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    raw_dir = root / "assets" / "motions" / "amp_dog_raw"
    out_dir = root / "assets" / "motions" / "amp_dog"
    out_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    gs.init(backend=gs.gpu if device == "cuda" else gs.cpu, logging_level="error")
    scene = gs.Scene(show_viewer=False)
    robot = scene.add_entity(gs.morphs.URDF(file="urdf/go2/urdf/go2.urdf", pos=(0.0, 0.0, 0.4), fixed=True))
    scene.build(n_envs=1)

    dofs_idx = [robot.get_joint(n).dof_start for n in JOINT_NAMES]
    calf_idx = [robot.get_link(n).idx_local for n in CALF_NAMES]

    manifest_entries: list[dict] = []
    all_amp_obs = []

    for spec in CLIP_SPECS:
        src_path = raw_dir / spec["src"]
        if not src_path.exists():
            raise FileNotFoundError(f"Missing raw mocap file: {src_path}")
        raw_json = json.loads(src_path.read_text())
        frames = np.asarray(raw_json["Frames"], dtype=np.float32)
        src_dt = float(raw_json["FrameDuration"])
        is_loop = str(raw_json.get("LoopMode", "")).lower() == "wrap"
        speed_scale = float(spec["speed_scale"])

        # Raw columns in escontra/AMP_for_hardware:
        # [0:3] root_pos, [3:7] root_rot, [7:19] dof_pos, [19:31] a1_foot_pos,
        # [31:34] lin_vel, [34:37] ang_vel, [37:49] dof_vel
        dof_pos = _resample_cyclic_or_linear(frames[:, 7:19], src_dt, TARGET_DT, speed_scale, loop=False)
        base_lin_vel = _resample_cyclic_or_linear(frames[:, 31:34], src_dt, TARGET_DT, speed_scale, loop=False) * speed_scale
        base_ang_vel = _resample_cyclic_or_linear(frames[:, 34:37], src_dt, TARGET_DT, speed_scale, loop=False) * speed_scale

        # Finite-difference dof_vel consistent with exact dt=0.02s transitions
        dof_vel = np.gradient(dof_pos, TARGET_DT, axis=0).astype(np.float32)

        # Recompute Go2-exact feet_pos_base and ground-relative torso height via Genesis FK
        feet_pos_base, rel_z = _compute_go2_fk(robot, dofs_idx, calf_idx, dof_pos, device)

        # Save original clip + exact left-right mirrored twin (50/50 weight split)
        variants = [
            (
                spec["name"],
                {
                    "dof_pos": dof_pos,
                    "dof_vel": dof_vel,
                    "feet_pos_base": feet_pos_base,
                    "base_lin_vel": base_lin_vel,
                    "base_ang_vel": base_ang_vel,
                    "rel_z": rel_z,
                },
            ),
            (
                f"{spec['name']}_mirror",
                _mirror_clip(dof_pos, dof_vel, feet_pos_base, base_lin_vel, base_ang_vel, rel_z),
            ),
        ]

        for vname, data in variants:
            amp_obs = build_amp_obs(
                data["dof_pos"],
                data["feet_pos_base"],
                data["dof_vel"],
                data["base_lin_vel"],
                data["base_ang_vel"],
                data["rel_z"],
            )
            out_file = out_dir / f"{vname}.npz"
            np.savez_compressed(
                out_file,
                fps=np.float32(1.0 / TARGET_DT),
                dt=np.float32(TARGET_DT),
                loop=np.bool_(is_loop),
                amp_obs=amp_obs,
                dof_pos=data["dof_pos"],
                dof_vel=data["dof_vel"],
                feet_pos_base=data["feet_pos_base"],
                base_lin_vel=data["base_lin_vel"],
                base_ang_vel=data["base_ang_vel"],
                rel_z=data["rel_z"],
            )
            manifest_entries.append(
                {
                    "name": vname,
                    "file": f"{vname}.npz",
                    "num_frames": int(amp_obs.shape[0]),
                    "dt": TARGET_DT,
                    "loop": is_loop,
                    "weight": float(spec["weight"]) * 0.5,
                }
            )
            all_amp_obs.append(amp_obs)

    # Normalize manifest weights to sum to 1.0
    total_w = sum(e["weight"] for e in manifest_entries)
    for e in manifest_entries:
        e["weight"] /= total_w

    manifest = {
        "amp_obs_dim": 24,
        "dt": TARGET_DT,
        "layout": [
            "dof_pos(12)",
            "feet_pos_base(12)",
        ],
        "clips": manifest_entries,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    cat = np.concatenate(all_amp_obs, axis=0)
    print(f"Exported {len(manifest_entries)} Go2-aligned AMP clips to {out_dir}")
    print(f"Total frames: {cat.shape[0]} | amp_obs_dim: {cat.shape[1]}")
    print(f"  mean hip angles (symmetric):  {np.round(cat[:, [0, 3, 6, 9]].mean(axis=0), 4)}")
    print(f"  mean thigh angles:            {np.round(cat[:, [1, 4, 7, 10]].mean(axis=0), 3)}")
    print(f"  mean calf angles:             {np.round(cat[:, [2, 5, 8, 11]].mean(axis=0), 3)}")
    print(f"  mean foot_z_base (m):         {np.round(cat[:, [14, 17, 20, 23]].mean(axis=0), 3)}")


if __name__ == "__main__":
    main()
