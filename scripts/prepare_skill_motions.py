"""Prepare 6 Go2-aligned 50 Hz reference skill trajectories for Multi-Skill RL Dance & Tricks training.

Sources:
  0. hopturn        : Online mocap `escontra/AMP_for_hardware/datasets/hopturn/hopturn.txt` (Unitree A1/Go2)
  1. runningman     : Online mocap `erwincoumans/motion_imitation/runningman.txt` (retargeted to Go2)
  2. sidestep_dance : Online mocap `erwincoumans/motion_imitation/sidesteps.txt` (retargeted to Go2)
  3. wave           : Procedural 3-leg balanced tripod stance + right front paw greeting wave
  4. bow            : Procedural classic canine play-bow / stretch + gentle hip wiggle
  5. sit            : Procedural obedient dog sit + clean stand-up recovery

All clips are smoothly blended from/to Go2's default standing pose at start & end so switching
between `go2_amp_parkour` locomotion and any skill is seamless, and exact Go2 FK `feet_pos_base`
is computed via Genesis URDF kinematics.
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

DEFAULT_DOF = np.array([0.0, 0.8, -1.5, 0.0, 0.8, -1.5, 0.0, 1.0, -1.5, 0.0, 1.0, -1.5], dtype=np.float32)

# Safe Go2 joint limits with margin
LOW_LIM = np.array([-0.75, -0.80, -2.55] * 2 + [-0.75, -0.20, -2.55] * 2, dtype=np.float32)
HIGH_LIM = np.array([0.75, 2.20, -0.88] * 2 + [0.75, 2.30, -0.88] * 2, dtype=np.float32)


def _smoothstep(u: np.ndarray) -> np.ndarray:
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def _resample(arr: np.ndarray, src_dt: float, dst_dt: float, max_dur_s: float = 4.0) -> np.ndarray:
    n_src = arr.shape[0]
    dur = min((n_src - 1) * src_dt, max_dur_s)
    end_src_idx = min(n_src - 1, dur / src_dt)
    n_dst = max(10, int(round(dur / dst_dt)) + 1)
    t = np.linspace(0.0, end_src_idx, n_dst, dtype=np.float64)
    i0 = np.floor(t).astype(np.int64)
    i1 = np.minimum(i0 + 1, n_src - 1)
    a = (t - i0)[:, None].astype(np.float32)
    return ((1.0 - a) * arr[i0] + a * arr[i1]).astype(np.float32)


def _blend_stand_edges(dof_pos: np.ndarray, edge_s: float = 0.35) -> np.ndarray:
    """Smoothly blend the start and end of a skill clip with DEFAULT_DOF for clean locomotion handoff."""
    out = dof_pos.copy()
    k = max(2, int(round(edge_s / TARGET_DT)))
    k = min(k, len(out) // 4)
    w = _smoothstep(np.linspace(0.0, 1.0, k, dtype=np.float32))[:, None]
    out[:k] = (1.0 - w) * DEFAULT_DOF[None, :] + w * out[:k]
    out[-k:] = w * DEFAULT_DOF[None, :] + (1.0 - w) * out[-k:]
    return np.clip(out, LOW_LIM, HIGH_LIM).astype(np.float32)


def _retarget_laikago_to_go2(jp_laikago: np.ndarray) -> np.ndarray:
    """Retarget Laikago/motion_imitation joint offsets to Unitree Go2 conventions."""
    jp = jp_laikago.copy()
    # Verified against hopturn.txt (Laikago) vs AMP_for_hardware/hopturn.txt (Unitree A1/Go2)
    jp[:, [1, 4]] += 0.55
    jp[:, [7, 10]] += 0.65
    jp[:, [2, 5, 8, 11]] -= 0.70
    return np.clip(jp, LOW_LIM, HIGH_LIM).astype(np.float32)


def _build_wave_clip(dur_s: float = 3.6) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """3-legged balanced tripod stance + right front paw waving greeting."""
    n = int(round(dur_s / TARGET_DT)) + 1
    t = np.linspace(0.0, dur_s, n, dtype=np.float32)
    dof = np.tile(DEFAULT_DOF, (n, 1))
    pitch = np.zeros(n, dtype=np.float32)
    rel_z = np.full(n, 0.33, dtype=np.float32)

    # Smooth envelope: 0.0-0.6s lift, 0.6-3.0s wave, 3.0-3.6s lower
    env_up = _smoothstep((t - 0.10) / 0.55)
    env_dn = 1.0 - _smoothstep((t - 2.95) / 0.55)
    env = env_up * env_dn

    # Shift weight slightly onto FL + RR + RL tripod so 3-leg balance is rock-solid
    dof[:, 3] = DEFAULT_DOF[3] - 0.14 * env  # FL_hip slightly inward under COM
    dof[:, 4] = DEFAULT_DOF[4] - 0.12 * env  # FL_thigh slightly extended
    dof[:, 5] = DEFAULT_DOF[5] + 0.12 * env  # FL_calf slightly straighter
    dof[:, 7] = DEFAULT_DOF[7] + 0.12 * env  # RR_thigh crouch slightly
    dof[:, 10] = DEFAULT_DOF[10] + 0.08 * env  # RL_thigh

    # Lift FR paw high forward & wave hip + calf playfully at 2.0 Hz
    wave_osc = np.sin(2.0 * math.pi * 2.0 * np.maximum(0.0, t - 0.55))
    dof[:, 0] = (0.12 + 0.35 * wave_osc) * env  # FR_hip wave left/right
    dof[:, 1] = DEFAULT_DOF[1] + (-1.15 - DEFAULT_DOF[1]) * env  # FR_thigh raised forward (-0.35)
    dof[:, 2] = DEFAULT_DOF[2] + (-1.15 + 0.20 * wave_osc - DEFAULT_DOF[2]) * env  # FR_calf open/wave

    pitch = -0.14 * env  # slight proud nose-up pitch (-8 deg)
    rel_z = 0.33 + 0.01 * env
    return np.clip(dof, LOW_LIM, HIGH_LIM), pitch, rel_z


def _build_bow_clip(dur_s: float = 3.4) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Classic dog play-bow / stretch: chest low, rear high, gentle happy hip wiggle."""
    n = int(round(dur_s / TARGET_DT)) + 1
    t = np.linspace(0.0, dur_s, n, dtype=np.float32)
    dof = np.tile(DEFAULT_DOF, (n, 1))

    env = _smoothstep((t - 0.10) / 0.65) * (1.0 - _smoothstep((t - 2.65) / 0.65))
    wiggle = np.sin(2.0 * math.pi * 2.0 * np.maximum(0.0, t - 0.6))

    # Front legs folded low forward
    dof[:, 1] = DEFAULT_DOF[1] + (1.42 - DEFAULT_DOF[1]) * env
    dof[:, 4] = DEFAULT_DOF[4] + (1.42 - DEFAULT_DOF[4]) * env
    dof[:, 2] = DEFAULT_DOF[2] + (-2.38 - DEFAULT_DOF[2]) * env
    dof[:, 5] = DEFAULT_DOF[5] + (-2.38 - DEFAULT_DOF[5]) * env

    # Rear legs tall & playful wiggle
    dof[:, 6] = 0.14 * wiggle * env
    dof[:, 9] = 0.14 * wiggle * env
    dof[:, 7] = DEFAULT_DOF[7] + (0.62 - DEFAULT_DOF[7]) * env
    dof[:, 10] = DEFAULT_DOF[10] + (0.62 - DEFAULT_DOF[10]) * env
    dof[:, 8] = DEFAULT_DOF[8] + (-1.18 - DEFAULT_DOF[8]) * env
    dof[:, 11] = DEFAULT_DOF[11] + (-1.18 - DEFAULT_DOF[11]) * env

    pitch = 0.34 * env  # nose down ~+20 deg
    rel_z = 0.33 - 0.07 * env
    return np.clip(dof, LOW_LIM, HIGH_LIM), pitch, rel_z


def _build_sit_clip(dur_s: float = 3.4) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Obedient dog sit: rear tucked low, chest proud and upright."""
    n = int(round(dur_s / TARGET_DT)) + 1
    t = np.linspace(0.0, dur_s, n, dtype=np.float32)
    dof = np.tile(DEFAULT_DOF, (n, 1))

    env = _smoothstep((t - 0.10) / 0.70) * (1.0 - _smoothstep((t - 2.60) / 0.70))

    # Front legs straight & tall
    dof[:, 1] = DEFAULT_DOF[1] + (0.48 - DEFAULT_DOF[1]) * env
    dof[:, 4] = DEFAULT_DOF[4] + (0.48 - DEFAULT_DOF[4]) * env
    dof[:, 2] = DEFAULT_DOF[2] + (-1.10 - DEFAULT_DOF[2]) * env
    dof[:, 5] = DEFAULT_DOF[5] + (-1.10 - DEFAULT_DOF[5]) * env

    # Rear legs tucked neatly down
    dof[:, 7] = DEFAULT_DOF[7] + (1.58 - DEFAULT_DOF[7]) * env
    dof[:, 10] = DEFAULT_DOF[10] + (1.58 - DEFAULT_DOF[10]) * env
    dof[:, 8] = DEFAULT_DOF[8] + (-2.45 - DEFAULT_DOF[8]) * env
    dof[:, 11] = DEFAULT_DOF[11] + (-2.45 - DEFAULT_DOF[11]) * env

    pitch = -0.38 * env  # nose up ~-22 deg
    rel_z = 0.33 - 0.06 * env
    return np.clip(dof, LOW_LIM, HIGH_LIM), pitch, rel_z


def _compute_go2_fk(robot, dofs_idx: list[int], calf_idx: list[int], dof_pos_np: np.ndarray, device: str) -> np.ndarray:
    foff = torch.tensor(FOOT_OFFSET_LOCAL, device=device, dtype=gs.tc_float).view(1, 1, 3)
    out = []
    for i in range(dof_pos_np.shape[0]):
        jp = torch.tensor(dof_pos_np[i], device=device, dtype=gs.tc_float).unsqueeze(0)
        robot.set_dofs_position(jp, dofs_idx_local=dofs_idx, zero_velocity=True)
        bpos = robot.get_pos()
        bquat = robot.get_quat()
        lpos = robot.get_links_pos()[:, calf_idx, :]
        lquat = robot.get_links_quat()[:, calf_idx, :]
        fworld = lpos + transform_by_quat(foff, lquat)
        fbase = transform_by_quat(fworld - bpos.unsqueeze(1), inv_quat(bquat).unsqueeze(1).expand(-1, 4, -1))[0]
        out.append(fbase.reshape(12).cpu().numpy())
    return np.asarray(out, dtype=np.float32)


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    raw_dir = root / "assets" / "motions" / "skills_raw"
    out_dir = root / "assets" / "motions" / "skills_go2"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Build all 6 skills
    clips: list[tuple[str, str, np.ndarray, np.ndarray, np.ndarray]] = []

    # 0. hopturn (AMP_for_hardware exact A1/Go2 mocap)
    d_ht = json.loads((raw_dir / "amp_hopturn.txt").read_text())
    arr_ht = _resample(np.asarray(d_ht["Frames"], dtype=np.float32), float(d_ht["FrameDuration"]), TARGET_DT, max_dur_s=3.8)
    jp_ht = _blend_stand_edges(arr_ht[:, 7:19])
    z_ht = np.clip(arr_ht[:, 2], 0.25, 0.42).astype(np.float32)
    clips.append(("hopturn", "AMP_for_hardware/hopturn.txt", jp_ht, np.zeros(len(jp_ht), dtype=np.float32), z_ht))

    # 1. runningman (erwincoumans/motion_imitation retargeted to Go2)
    d_rm = json.loads((raw_dir / "runningman.txt").read_text())
    arr_rm = _resample(np.asarray(d_rm["Frames"], dtype=np.float32), float(d_rm["FrameDuration"]), TARGET_DT, max_dur_s=4.0)
    jp_rm = _blend_stand_edges(_retarget_laikago_to_go2(arr_rm[:, 7:19]))
    z_rm = np.full(len(jp_rm), 0.33, dtype=np.float32)
    clips.append(("runningman", "motion_imitation/runningman.txt", jp_rm, np.zeros(len(jp_rm), dtype=np.float32), z_rm))

    # 2. sidestep_dance (erwincoumans/motion_imitation retargeted to Go2)
    d_ss = json.loads((raw_dir / "sidesteps.txt").read_text())
    arr_ss = _resample(np.asarray(d_ss["Frames"], dtype=np.float32), float(d_ss["FrameDuration"]), TARGET_DT, max_dur_s=4.0)
    jp_ss = _blend_stand_edges(_retarget_laikago_to_go2(arr_ss[:, 7:19]))
    z_ss = np.full(len(jp_ss), 0.33, dtype=np.float32)
    clips.append(("sidestep_dance", "motion_imitation/sidesteps.txt", jp_ss, np.zeros(len(jp_ss), dtype=np.float32), z_ss))

    # 3. wave (greeting)
    jp_w, p_w, z_w = _build_wave_clip()
    clips.append(("wave", "procedural/tripod_wave", jp_w, p_w, z_w))

    # 4. bow (play-bow stretch)
    jp_b, p_b, z_b = _build_bow_clip()
    clips.append(("bow", "procedural/play_bow", jp_b, p_b, z_b))

    # 5. sit (obedient sit)
    jp_s, p_s, z_s = _build_sit_clip()
    clips.append(("sit", "procedural/dog_sit", jp_s, p_s, z_s))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    gs.init(backend=gs.gpu if device == "cuda" else gs.cpu, logging_level="error")
    scene = gs.Scene(show_viewer=False)
    robot = scene.add_entity(gs.morphs.URDF(file="urdf/go2/urdf/go2.urdf", pos=(0.0, 0.0, 0.4), fixed=True))
    scene.build(n_envs=1)
    dofs_idx = [robot.get_joint(n).dof_start for n in JOINT_NAMES]
    calf_idx = [robot.get_link(n).idx_local for n in CALF_NAMES]

    manifest_skills = []
    for sid, (name, source, dof_pos, ref_pitch, ref_z) in enumerate(clips):
        dof_vel = np.gradient(dof_pos, TARGET_DT, axis=0).astype(np.float32)
        feet_base = _compute_go2_fk(robot, dofs_idx, calf_idx, dof_pos, device)
        out_path = out_dir / f"{name}.npz"
        np.savez_compressed(
            out_path,
            dt=np.float32(TARGET_DT),
            dof_pos=dof_pos,
            dof_vel=dof_vel,
            feet_pos_base=feet_base,
            ref_pitch=ref_pitch,
            ref_z=ref_z,
        )
        dur = (len(dof_pos) - 1) * TARGET_DT
        manifest_skills.append(
            {
                "id": sid,
                "name": name,
                "source": source,
                "file": f"{name}.npz",
                "num_frames": int(len(dof_pos)),
                "duration_s": round(dur, 2),
            }
        )
        print(f"Skill {sid} [{name:15s}] frames={len(dof_pos):3d} dur={dur:.2f}s src={source}")

    (out_dir / "manifest.json").write_text(json.dumps({"dt": TARGET_DT, "skills": manifest_skills}, indent=2))
    print(f"Saved {len(manifest_skills)} Go2 skill clips to {out_dir}")


if __name__ == "__main__":
    main()
