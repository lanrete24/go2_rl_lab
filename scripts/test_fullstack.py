"""Full-stack connectivity & health check for Go2 RL Lab (Local WSL2 + Remote RTX 3080)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_remote_env() -> dict[str, str]:
    env_file = ROOT / ".env.remote"
    cfg: dict[str, str] = {}
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            cfg[k.strip()] = v.strip()
    return cfg


def _record(results: list[tuple[str, str, str]], name: str, status: str, detail: str) -> None:
    results.append((name, status, detail))
    print(f"[{status:4s}] {name}: {detail}", flush=True)


def main() -> int:
    results: list[tuple[str, str, str]] = []
    print("=== Go2 RL Lab Full-Stack Check ===", flush=True)

    # 1. Local Python & core libraries
    try:
        import genesis as gs
        import mujoco
        import onnx
        import rsl_rl
        import torch

        cuda_ok = torch.cuda.is_available()
        gpu_name = torch.cuda.get_device_name(0) if cuda_ok else "CPU only"
        _record(
            results,
            "Local PyTorch & CUDA",
            "PASS" if cuda_ok else "WARN",
            f"torch={torch.__version__}, cuda={cuda_ok}, gpu={gpu_name}",
        )
        _record(
            results,
            "Local Sim & RL Libs",
            "PASS",
            f"genesis={gs.__version__}, mujoco={mujoco.__version__}, onnx={onnx.__version__}, rsl_rl=ok",
        )
    except Exception as exc:
        _record(results, "Local Dependencies", "FAIL", repr(exc))
        return 1

    # 2. WSLg display check
    disp = os.environ.get("DISPLAY", "")
    wayland = os.environ.get("WAYLAND_DISPLAY", "")
    if disp or wayland:
        _record(results, "WSLg GUI Display", "PASS", f"DISPLAY={disp!r}, WAYLAND_DISPLAY={wayland!r}")
    else:
        _record(results, "WSLg GUI Display", "WARN", "DISPLAY and WAYLAND_DISPLAY are unset (GUI viewer unavailable)")

    # 3. Local Genesis GPU env + policy inference + ONNX check
    try:
        from rsl_rl.runners import OnPolicyRunner

        from go2_rl.envs import Go2VelocityEnv
        from go2_rl.utils import load_config

        gs.init(backend=gs.gpu if torch.cuda.is_available() else gs.cpu, logging_level="warning")
        cfg = load_config(ROOT / "configs" / "go2_velocity.yaml")
        env = Go2VelocityEnv(num_envs=4, env_cfg=cfg["env"], show_viewer=False, device="cuda:0" if torch.cuda.is_available() else "cpu")
        obs = env.reset()
        act = torch.zeros((4, env.num_actions), device=env.device)
        obs2, rew, done, _ = env.step(act)
        assert "policy" in obs2 and "privileged" in obs2
        assert rew.shape == (4,) and done.shape == (4,)
        _record(results, "Local Genesis Env Step", "PASS", f"obs_policy={tuple(obs2['policy'].shape)}, obs_priv={tuple(obs2['privileged'].shape)}")

        ckpt_path = ROOT / "runs" / "go2_rtx3080" / "model_299.pt"
        onnx_path = ROOT / "runs" / "go2_rtx3080" / "policy.onnx"
        if ckpt_path.exists():
            runner = OnPolicyRunner(env, cfg["train"], log_dir=None, device=str(env.device))
            runner.load(str(ckpt_path))
            policy = runner.get_inference_policy(device=str(env.device))
            with torch.no_grad():
                pred = policy(obs2)
            assert pred.shape == (4, env.num_actions) and not torch.isnan(pred).any()
            _record(results, "Local Checkpoint Inference", "PASS", f"loaded {ckpt_path.name}, action_norm={pred.norm(dim=-1).mean().item():.3f}")
        else:
            _record(results, "Local Checkpoint Inference", "WARN", f"{ckpt_path} not found (skipped)")

        if onnx_path.exists():
            model = onnx.load(str(onnx_path))
            onnx.checker.check_model(model)
            _record(results, "Local ONNX Model Check", "PASS", f"{onnx_path.name} valid (inputs={[i.name for i in model.graph.input]})")
        else:
            _record(results, "Local ONNX Model Check", "WARN", f"{onnx_path} not found (skipped)")
    except Exception as exc:
        _record(results, "Local Genesis/Inference", "FAIL", repr(exc))

    # 4. Remote RTX 3080 SSH + GPU + isolated env + rsync dry-run
    remote = _load_remote_env()
    host = remote.get("REMOTE_HOST", "")
    rdir = remote.get("REMOTE_DIR", "")
    rpy = remote.get("REMOTE_PYTHON", "")
    if not host:
        _record(results, "Remote Config (.env.remote)", "FAIL", "REMOTE_HOST missing in .env.remote")
    else:
        probe_cmd = (
            f"hostname && "
            f"nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader && "
            f"test -d {rdir} && "
            f"{rpy} -c 'import torch, genesis as gs, rsl_rl; print(\"PY_OK\", torch.__version__, torch.cuda.is_available(), gs.__version__)'"
        )
        proc = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", host, probe_cmd],
            capture_output=True,
            text=True,
            timeout=25,
        )
        if proc.returncode == 0:
            lines = [ln.strip() for ln in proc.stdout.strip().splitlines() if ln.strip()]
            _record(results, "Remote RTX 3080 & Env", "PASS", " | ".join(lines))

            # Dry-run rsync check
            rsync_proc = subprocess.run(
                [
                    "rsync",
                    "-avzn",
                    "--exclude", ".git/",
                    "--exclude", "runs/",
                    "--exclude", "logs/",
                    "--exclude", "__pycache__/",
                    "--exclude", "*.pt",
                    "--exclude", "*.onnx",
                    "--exclude", ".env.remote",
                    f"{ROOT}/",
                    f"{host}:{rdir}/",
                ],
                capture_output=True,
                text=True,
                timeout=20,
            )
            if rsync_proc.returncode == 0:
                _record(results, "Remote Rsync Dry-Run", "PASS", f"rsync to {host}:{rdir} reachable")
            else:
                _record(results, "Remote Rsync Dry-Run", "FAIL", rsync_proc.stderr.strip()[:200])
        else:
            err = (proc.stderr or proc.stdout).strip()
            if "login.tailscale.com" in err or "Tailscale SSH requires" in err:
                _record(results, "Remote RTX 3080 SSH", "FAIL", f"Tailscale SSH check expired. Run `ssh {host}` and open the auth URL.")
            else:
                _record(results, "Remote RTX 3080 SSH", "FAIL", err[:240])

    fails = [r for r in results if r[1] == "FAIL"]
    warns = [r for r in results if r[1] == "WARN"]
    print(f"\nSummary: {len(results) - len(fails) - len(warns)} PASS, {len(warns)} WARN, {len(fails)} FAIL")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
