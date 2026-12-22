"""Visualize & interactively control a trained Go2 policy in Genesis (Fixed command or --keyboard mode)."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import genesis as gs
import torch
from rsl_rl.runners import OnPolicyRunner

from go2_rl.envs import Go2JumpEnv, Go2ParkourEnv, Go2VelocityEnv
from go2_rl.skills import SkillManager
from go2_rl.utils import KeyboardController, ThirdPersonChaseCamera, load_config
from go2_rl.voice import Go2VoiceAssistant, VoiceMotionController


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Play trained Go2 policy in Genesis viewer")
    parser.add_argument("-e", "--exp-name", type=str, default="go2_trot_parkour_v2", help="Experiment name under runs/")
    parser.add_argument("--ckpt", type=str, default=None, help="Explicit path to model_*.pt checkpoint")
    parser.add_argument("-c", "--config", type=str, default=None, help="Config path (defaults to runs/<exp>/config.yaml)")

    # Control mode switch
    parser.add_argument("--keyboard", action="store_true", help="Switch to keyboard control (Arrows + Space jump)")
    parser.add_argument("--voice", action="store_true", help="Enable WSL2 microphone voice + terminal text + DeepSeek AI")
    parser.add_argument("--text", action="store_true", help="Enable terminal text input + DeepSeek AI (no microphone)")
    parser.add_argument("--no-tts", action="store_true", help="Disable Edge-TTS voice playback (terminal text replies only)")
    parser.add_argument("--asr-model", type=str, default="base", help="faster-whisper model size: tiny/base/small/medium")
    parser.add_argument("--tts-voice", type=str, default="zh-CN-XiaoxiaoNeural", help="edge-tts neural voice name")
    parser.add_argument("--deepseek-model", type=str, default="deepseek-chat", help="DeepSeek model name")
    parser.add_argument("--walk-vx", type=float, default=1.4, help="Normal max forward speed in --keyboard mode (m/s)")
    parser.add_argument("--max-vx", "--sprint-vx", dest="sprint_vx", type=float, default=2.0, help="Double-tap Up sprint speed in --keyboard mode (m/s)")

    # Fixed command mode options
    parser.add_argument("--vx", type=float, default=0.8, help="Target forward linear velocity (m/s)")
    parser.add_argument("--vy", type=float, default=0.0, help="Target lateral linear velocity (m/s)")
    parser.add_argument("--wz", type=float, default=0.0, help="Target yaw angular velocity (rad/s)")
    parser.add_argument("--jump-height", type=float, default=None, help="Override target jump height (m) for jump task")
    parser.add_argument("--lock-heading", action="store_true", help="Closed-loop yaw & y-axis straight-line correction")
    parser.add_argument("--heading-kp-yaw", type=float, default=1.5, help="Yaw P-gain for --lock-heading")
    parser.add_argument("--heading-kp-y", type=float, default=0.35, help="Lateral y-offset P-gain for --lock-heading")

    # Viewer & camera options
    parser.add_argument("--steps", type=int, default=0, help="Max steps to run (0 = infinite)")
    parser.add_argument("--headless", action="store_true", help="Run without opening GUI viewer")
    parser.add_argument("--no-follow", action="store_true", help="Disable third-person chase camera")
    parser.add_argument("--cam-dist", type=float, default=1.95, help="Third-person camera distance behind robot (m)")
    parser.add_argument("--cam-height", type=float, default=0.82, help="Third-person camera height above robot (m)")
    parser.add_argument("--zero-action", action="store_true", help="Ignore checkpoint and send zero actions")
    return parser.parse_args()


def _find_latest_ckpt(exp_dir: Path) -> Path | None:
    ckpts = sorted(exp_dir.glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
    return ckpts[-1] if ckpts else None


def _build_env(env_cfg: dict, show_viewer: bool, device: str):
    task = env_cfg.get("task", "velocity")
    if task == "jump":
        return Go2JumpEnv(num_envs=1, env_cfg=env_cfg, show_viewer=show_viewer, device=device, eval_mode=True)
    if task == "parkour":
        return Go2ParkourEnv(num_envs=1, env_cfg=env_cfg, show_viewer=show_viewer, device=device, eval_mode=True)
    return Go2VelocityEnv(num_envs=1, env_cfg=env_cfg, show_viewer=show_viewer, device=device, eval_mode=True)


def main() -> None:
    args = parse_args()
    exp_dir = Path("runs") / args.exp_name
    cfg_path = Path(args.config) if args.config else (exp_dir / "config.yaml")
    if not cfg_path.exists():
        cfg_path = Path("configs/go2_velocity.yaml")

    cfg = load_config(cfg_path)
    task = cfg["env"].get("task", "velocity")
    backend = gs.gpu if torch.cuda.is_available() else gs.cpu
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    gs.init(backend=backend, logging_level="warning")

    env = _build_env(cfg["env"], show_viewer=not args.headless, device=device)

    kb: KeyboardController | None = None
    voice_ctrl: VoiceMotionController | None = None
    voice_assistant: Go2VoiceAssistant | None = None
    skill_mgr: SkillManager | None = None
    use_ai_input = bool(args.voice or args.text)

    if args.keyboard:
        if args.headless:
            raise ValueError("--keyboard requires GUI viewer (remove --headless).")
        kb = KeyboardController(walk_max_vx=args.walk_vx, sprint_max_vx=args.sprint_vx)
        kb.attach(env.scene.viewer)
        print(
            f"[Keyboard Mode] Up: Walk (max {args.walk_vx:.1f} m/s) | Double-tap Up: Sprint (max {args.sprint_vx:.1f} m/s) | "
            f"Left/Right: Turn | Q/E: Strafe | Space: Jump | Backspace: Reset | R: Record"
        )

    if use_ai_input:
        project_root = Path(__file__).resolve().parent.parent
        voice_ctrl = VoiceMotionController(max_vx=args.sprint_vx)
        skill_mgr = SkillManager(project_root=project_root, device=device)
        if skill_mgr.available_skills:
            print(f"[Skill] 已加载特技动作库: {', '.join(skill_mgr.available_skills)}")
        voice_assistant = Go2VoiceAssistant(
            motion_ctrl=voice_ctrl,
            enable_voice=bool(args.voice),
            enable_text=True,  # Always keep terminal text input available in both --voice and --text modes
            enable_tts=not bool(args.no_tts),
            asr_model=args.asr_model,
            tts_voice=args.tts_voice,
            deepseek_model=args.deepseek_model,
            project_root=str(project_root),
        )

    if kb is not None or voice_ctrl is not None:
        if task == "jump":
            env.set_fixed_command(0.0, args.jump_height)
        else:
            env.set_fixed_command(0.0, 0.0, 0.0)
    else:
        if task == "jump":
            env.set_fixed_command(args.vx, args.jump_height)
        else:
            env.set_fixed_command(args.vx, args.vy, args.wz)

    chase_cam = (
        ThirdPersonChaseCamera(distance=args.cam_dist, height=args.cam_height)
        if (not args.headless and not args.no_follow)
        else None
    )

    policy = None
    if not args.zero_action:
        ckpt_path = Path(args.ckpt) if args.ckpt else _find_latest_ckpt(exp_dir)
        if ckpt_path is None or not ckpt_path.exists():
            raise FileNotFoundError(
                f"No checkpoint found under {exp_dir}. Pass --ckpt <path> or --zero-action for standing test."
            )
        runner = OnPolicyRunner(env, cfg["train"], log_dir=None, device=device)
        runner.load(str(ckpt_path))
        policy = runner.get_inference_policy(device=device)
        print(f"Loaded checkpoint: {ckpt_path}")
    else:
        print("Running in --zero-action mode (nominal standing PD test).")

    obs = env.reset()
    target_y = float(env.base_pos[0, 1].item())
    base_yaw0 = math.radians(float(env.base_euler[0, 2].item()))
    if kb is not None:
        kb.reset_state(base_yaw0)
    if voice_ctrl is not None:
        voice_ctrl.reset_state(base_yaw0)
    if voice_assistant is not None:
        voice_assistant.start()

    step = 0
    try:
        with torch.no_grad():
            while args.steps == 0 or step < args.steps:
                cur_yaw = math.radians(float(env.base_euler[0, 2].item()))
                if kb is not None or voice_ctrl is not None:
                    # Manual keyboard always takes immediate safety priority over queued voice/text plans & skills
                    if kb is not None and kb.has_manual_input():
                        if skill_mgr is not None and skill_mgr.is_running:
                            skill_mgr.stop_skill(env)
                        if voice_ctrl is not None:
                            voice_ctrl.emergency_stop()

                    # If voice/text plan was aborted via /stop or "停", also abort any running skill
                    if skill_mgr is not None and skill_mgr.is_running and voice_ctrl is not None and not voice_ctrl.is_active():
                        skill_mgr.stop_skill(env)

                    if voice_ctrl is not None and voice_ctrl.is_active():
                        vx, vy, wz, jump_trig, reset_trig = voice_ctrl.step(env.dt, cur_yaw)
                        if kb is not None:
                            kb.vx, kb.vy, kb.wz = vx, vy, wz
                            kb._locked_yaw = cur_yaw
                    elif kb is not None:
                        vx, vy, wz, jump_trig, reset_trig = kb.step(env.dt, cur_yaw)
                    else:
                        assert voice_ctrl is not None
                        vx, vy, wz, jump_trig, reset_trig = voice_ctrl.step(env.dt, cur_yaw)

                    if reset_trig:
                        if skill_mgr is not None and skill_mgr.is_running:
                            skill_mgr.stop_skill(env)
                        obs = env.reset()
                        if chase_cam is not None:
                            chase_cam.reset()
                        new_yaw = math.radians(float(env.base_euler[0, 2].item()))
                        if kb is not None:
                            kb.reset_state(new_yaw)
                        if voice_ctrl is not None:
                            voice_ctrl.reset_state(new_yaw)
                        continue

                    if voice_ctrl is not None and skill_mgr is not None:
                        req_skill = voice_ctrl.consume_skill_request()
                        if req_skill is not None:
                            if not skill_mgr.start_skill(req_skill, env):
                                voice_ctrl.notify_skill_finished()

                    if jump_trig and hasattr(env, "trigger_jump"):
                        env.trigger_jump()
                    if task == "jump":
                        env.set_fixed_command(max(0.0, min(0.6, vx)), args.jump_height)
                    else:
                        env.set_fixed_command(vx, vy, wz)
                elif args.lock_heading and task != "jump":
                    cur_y = float(env.base_pos[0, 1].item())
                    y_err = cur_y - target_y
                    sign_vx = 1.0 if args.vx >= 0.0 else -1.0
                    yaw_corr = max(-0.35, min(0.35, -sign_vx * args.heading_kp_y * y_err))
                    desired_yaw = base_yaw0 + yaw_corr
                    yaw_err = math.atan2(math.sin(desired_yaw - cur_yaw), math.cos(desired_yaw - cur_yaw))
                    cmd_wz = max(-0.8, min(0.8, args.heading_kp_yaw * yaw_err))
                    cmd_vy = max(-0.2, min(0.2, -0.4 * args.heading_kp_y * y_err))
                    env.set_fixed_command(args.vx, args.vy + cmd_vy, args.wz + cmd_wz)

                if skill_mgr is not None and skill_mgr.is_running:
                    actions, skill_done = skill_mgr.compute_action(env)
                    if skill_done and voice_ctrl is not None:
                        voice_ctrl.notify_skill_finished()
                elif policy is None:
                    actions = torch.zeros((1, env.num_actions), device=env.device)
                else:
                    actions = policy(obs)
                obs, _, _, _ = env.step(actions)
                if chase_cam is not None and env.scene.viewer is not None:
                    base_pos = env.base_pos[0].detach().cpu().numpy()
                    yaw_rad = math.radians(float(env.base_euler[0, 2].item()))
                    ground_z = float(env.ground_height[0].item()) if hasattr(env, "ground_height") else 0.0
                    chase_cam.update(env.scene.viewer, base_pos, yaw_rad, ground_z=ground_z)
                step += 1
    except KeyboardInterrupt:
        print("\n[Play] Exiting...")
    finally:
        if voice_assistant is not None:
            voice_assistant.stop()


if __name__ == "__main__":
    main()
