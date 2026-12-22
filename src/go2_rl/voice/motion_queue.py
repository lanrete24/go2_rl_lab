"""Thread-safe multi-step motion queue controller for voice & LLM control of Unitree Go2.

Exposes the same 50 Hz `step(dt, current_yaw_rad) -> (vx, vy, wz, jump_trig, reset_trig)`
interface as KeyboardController, with strict velocity/duration safety limits, smooth acceleration
ramps, closed-loop angle turning, and straight-line heading hold.
"""

from __future__ import annotations

import collections
import math
import threading
from dataclasses import dataclass


@dataclass
class MotionStep:
    """Single atomic locomotion or skill command executed by VoiceMotionController."""

    action: str  # "move" | "turn_deg" | "jump" | "skill" | "stop" | "reset"
    vx: float = 0.0
    vy: float = 0.0
    wz: float = 0.0
    angle_deg: float = 0.0
    duration_s: float = 2.5
    skill_name: str = ""


def _wrap_angle(rad: float) -> float:
    return math.atan2(math.sin(rad), math.cos(rad))


class VoiceMotionController:
    """Real-time 50 Hz motion queue executor driven asynchronously by voice/text/DeepSeek commands."""

    def __init__(
        self,
        max_vx: float = 2.0,
        min_vx: float = -0.8,
        max_vy: float = 0.45,
        max_wz: float = 1.2,
        accel_x: float = 2.8,
        decel_x: float = 3.8,
        heading_kp: float = 1.6,
        turn_kp: float = 2.2,
    ) -> None:
        self.max_vx = float(max_vx)
        self.min_vx = float(min_vx)
        self.max_vy = float(max_vy)
        self.max_wz = float(max_wz)
        self.accel_x = float(accel_x)
        self.decel_x = float(decel_x)
        self.heading_kp = float(heading_kp)
        self.turn_kp = float(turn_kp)

        self._lock = threading.Lock()
        self._queue: collections.deque[MotionStep] = collections.deque()
        self._current: MotionStep | None = None
        self._step_elapsed: float = 0.0
        self._step_started: bool = False
        self._target_delta_rad: float = 0.0
        self._turned_rad: float = 0.0
        self._prev_yaw: float = 0.0
        self._locked_yaw: float | None = None
        self._reset_requested: bool = False
        self._pending_skill: str | None = None
        self._awaiting_skill_done: bool = False

        self.vx = 0.0
        self.vy = 0.0
        self.wz = 0.0

    def _sanitize_step(self, step: MotionStep) -> MotionStep:
        act = str(step.action).strip().lower()
        if act not in {"move", "turn_deg", "jump", "skill", "stop", "reset"}:
            act = "stop"
        vx = max(self.min_vx, min(self.max_vx, float(step.vx)))
        vy = max(-self.max_vy, min(self.max_vy, float(step.vy)))
        wz = max(-self.max_wz, min(self.max_wz, float(step.wz)))
        angle_deg = max(-360.0, min(360.0, float(step.angle_deg)))
        skill_name = str(step.skill_name).strip().lower()
        if act == "jump":
            dur = max(0.7, min(2.0, float(step.duration_s if step.duration_s > 0 else 1.05)))
        elif act == "turn_deg":
            # Safety upper bound so each <=180 deg turn completes cleanly even on slower-turning policies
            dur = max(2.5, min(10.0, abs(angle_deg) / 22.0 + 2.0))
        elif act == "skill":
            dur = 0.5  # Braking grace window before launching skill
        else:
            dur = max(0.25, min(10.0, float(step.duration_s if step.duration_s > 0 else 2.5)))
        return MotionStep(
            action=act,
            vx=vx,
            vy=vy,
            wz=wz,
            angle_deg=angle_deg,
            duration_s=dur,
            skill_name=skill_name,
        )

    def _expand_step(self, step: MotionStep) -> list[MotionStep]:
        """Sanitize a step and split large rotations (>180 deg, e.g. 360 deg spin) into 180 deg half-turns."""
        act = str(step.action).strip().lower()
        if act == "turn_deg":
            total_deg = max(-720.0, min(720.0, float(step.angle_deg)))
            if abs(total_deg) < 1.0:
                return []
            if abs(total_deg) > 180.0:
                sign = 1.0 if total_deg > 0 else -1.0
                rem = abs(total_deg)
                chunks: list[MotionStep] = []
                while rem > 180.0 + 1e-3:
                    chunks.append(self._sanitize_step(MotionStep(action="turn_deg", angle_deg=sign * 180.0)))
                    rem -= 180.0
                if rem >= 5.0:
                    chunks.append(self._sanitize_step(MotionStep(action="turn_deg", angle_deg=sign * rem)))
                return chunks
        return [self._sanitize_step(step)]

    def set_plan(self, steps: list[MotionStep]) -> list[MotionStep]:
        """Replace any currently running voice plan with a new ordered list of MotionSteps.

        Returns the expanded/sanitized steps actually queued (e.g. turn(+360) -> turn(+180) -> turn(+180)).
        """
        expanded: list[MotionStep] = []
        for s in steps:
            expanded.extend(self._expand_step(s))

        with self._lock:
            self._queue.clear()
            self._current = None
            self._step_elapsed = 0.0
            self._step_started = False
            self._target_delta_rad = 0.0
            self._turned_rad = 0.0
            self._pending_skill = None
            self._awaiting_skill_done = False
            queued: list[MotionStep] = []
            for s in expanded:
                if s.action == "stop":
                    self._queue.clear()
                    queued = [s]
                    break
                if s.action == "reset":
                    self._queue.clear()
                    self._reset_requested = True
                    queued = [s]
                    break
                self._queue.append(s)
                queued.append(s)
        return queued

    def emergency_stop(self) -> None:
        """Immediately abort current & queued voice steps and decelerate smoothly to idle stand."""
        with self._lock:
            self._queue.clear()
            self._current = None
            self._step_elapsed = 0.0
            self._step_started = False
            self._target_delta_rad = 0.0
            self._turned_rad = 0.0
            self._pending_skill = None
            self._awaiting_skill_done = False

    def consume_skill_request(self) -> str | None:
        """Pop a pending skill name ready to execute in SkillManager (non-blocking)."""
        with self._lock:
            s = self._pending_skill
            self._pending_skill = None
            return s

    def notify_skill_finished(self) -> None:
        """Called by play.py when SkillManager finishes executing the active skill."""
        with self._lock:
            if self._current is not None and self._current.action == "skill":
                self._current = None
                self._step_elapsed = 0.0
                self._step_started = False
            self._awaiting_skill_done = False
            self._pending_skill = None

    def trigger_jump_now(self) -> None:
        """Immediately queue a single jump while preserving current forward cruise speed."""
        with self._lock:
            cur_vx = self.vx if abs(self.vx) > 0.2 else 0.0
            self._queue.clear()
            self._current = MotionStep(action="jump", vx=cur_vx, duration_s=1.05)
            self._step_elapsed = 0.0
            self._step_started = False
            self._target_delta_rad = 0.0
            self._turned_rad = 0.0

    def trigger_reset_now(self) -> None:
        with self._lock:
            self._queue.clear()
            self._current = None
            self._step_elapsed = 0.0
            self._step_started = False
            self._target_delta_rad = 0.0
            self._turned_rad = 0.0
            self._reset_requested = True

    def is_active(self) -> bool:
        """True if executing a voice motion plan or still decelerating to a halt."""
        with self._lock:
            busy = (
                (self._current is not None)
                or (len(self._queue) > 0)
                or self._reset_requested
                or self._awaiting_skill_done
                or (self._pending_skill is not None)
            )
        moving = (abs(self.vx) > 1e-3) or (abs(self.vy) > 1e-3) or (abs(self.wz) > 1e-3)
        return busy or moving

    def reset_state(self, current_yaw_rad: float = 0.0) -> None:
        with self._lock:
            self._queue.clear()
            self._current = None
            self._step_elapsed = 0.0
            self._step_started = False
            self._target_delta_rad = 0.0
            self._turned_rad = 0.0
            self._prev_yaw = current_yaw_rad
            self._reset_requested = False
            self._pending_skill = None
            self._awaiting_skill_done = False
        self.vx = 0.0
        self.vy = 0.0
        self.wz = 0.0
        self._locked_yaw = current_yaw_rad

    def _ramp_vx(self, target_vx: float, dt: float) -> None:
        if target_vx > self.vx:
            rate = self.accel_x if target_vx > 0 else self.decel_x
            self.vx = min(target_vx, self.vx + rate * dt)
        elif target_vx < self.vx:
            rate = self.decel_x if self.vx > 0 and target_vx >= 0 else self.accel_x
            self.vx = max(target_vx, self.vx - rate * dt)
        if abs(self.vx) < 1e-3 and target_vx == 0.0:
            self.vx = 0.0

    def step(self, dt: float, current_yaw_rad: float) -> tuple[float, float, float, bool, bool]:
        """Advance voice motion queue by dt seconds and output (vx, vy, wz, jump_trig, reset_trig)."""
        jump_trig = False
        reset_trig = False

        with self._lock:
            if self._reset_requested:
                reset_trig = True
                self._reset_requested = False
                self._queue.clear()
                self._current = None
                self._step_elapsed = 0.0
                self._step_started = False
                self._target_delta_rad = 0.0
                self._turned_rad = 0.0

            if self._current is None and len(self._queue) > 0:
                self._current = self._queue.popleft()
                self._step_elapsed = 0.0
                self._step_started = False
                self._target_delta_rad = 0.0
                self._turned_rad = 0.0

            cur = self._current

        if reset_trig:
            self.vx = self.vy = self.wz = 0.0
            self._locked_yaw = current_yaw_rad
            return 0.0, 0.0, 0.0, False, True

        if cur is None:
            # Smoothly decelerate to motionless idle stand
            self._ramp_vx(0.0, dt)
            self.vy += (0.0 - self.vy) * min(1.0, 10.0 * dt)
            if abs(self.vy) < 1e-3:
                self.vy = 0.0
            self.wz = 0.0
            self._locked_yaw = current_yaw_rad
            return self.vx, self.vy, self.wz, False, False

        done = False
        if cur.action == "move":
            if not self._step_started:
                self._locked_yaw = current_yaw_rad
                self._step_started = True
            self._ramp_vx(cur.vx, dt)
            self.vy += (cur.vy - self.vy) * min(1.0, 10.0 * dt)
            if abs(cur.wz) > 1e-3:
                self.wz += (cur.wz - self.wz) * min(1.0, 12.0 * dt)
                self._locked_yaw = current_yaw_rad
            else:
                if self._locked_yaw is None:
                    self._locked_yaw = current_yaw_rad
                if abs(self.vx) > 0.05 or abs(self.vy) > 0.05:
                    yaw_err = _wrap_angle(self._locked_yaw - current_yaw_rad)
                    self.wz = max(-0.8, min(0.8, self.heading_kp * yaw_err))
                else:
                    self.wz = 0.0
            self._step_elapsed += dt
            if self._step_elapsed >= cur.duration_s:
                done = True

        elif cur.action == "turn_deg":
            if not self._step_started:
                self._target_delta_rad = math.radians(cur.angle_deg)
                self._turned_rad = 0.0
                self._prev_yaw = current_yaw_rad
                self._step_started = True
            else:
                self._turned_rad += _wrap_angle(current_yaw_rad - self._prev_yaw)
                self._prev_yaw = current_yaw_rad

            # Adaptive stepping assist: pure in-place policies (go2_trot_parkour_v2) spin at vx=0;
            # policies that need a small stepping cue (go2_amp_parkour) get a gentle 0.28 m/s cue if stalled.
            avg_rate = abs(self._turned_rad) / max(self._step_elapsed, 1e-3)
            need_step_assist = (self._step_elapsed > 0.30) and (avg_rate < 0.35)
            self._ramp_vx(0.28 if need_step_assist else 0.0, dt)
            self.vy += (0.0 - self.vy) * min(1.0, 10.0 * dt)
            rem_err = self._target_delta_rad - self._turned_rad
            target_wz = max(-self.max_wz, min(self.max_wz, self.turn_kp * rem_err))
            # Keep crisp turning authority so Go2 completes every 180 deg turn reliably without stalling
            if abs(rem_err) > math.radians(5.0) and abs(target_wz) < 0.65:
                target_wz = math.copysign(0.65, rem_err)
            self.wz += (target_wz - self.wz) * min(1.0, 12.0 * dt)
            self._locked_yaw = current_yaw_rad
            self._step_elapsed += dt
            if abs(rem_err) <= math.radians(5.0) or self._step_elapsed >= cur.duration_s:
                self.wz = 0.0
                self._locked_yaw = current_yaw_rad
                done = True

        elif cur.action == "jump":
            if not self._step_started:
                jump_trig = True
                self._locked_yaw = current_yaw_rad
                self._step_started = True
            self._ramp_vx(cur.vx, dt)
            self.vy += (0.0 - self.vy) * min(1.0, 10.0 * dt)
            self.wz = 0.0
            self._step_elapsed += dt
            if self._step_elapsed >= cur.duration_s:
                done = True

        elif cur.action == "skill":
            # Brake cleanly to a steady stand before launching acrobatic/dance skill
            self._ramp_vx(0.0, dt)
            self.vy += (0.0 - self.vy) * min(1.0, 10.0 * dt)
            if abs(self.vy) < 1e-3:
                self.vy = 0.0
            self.wz = 0.0
            self._locked_yaw = current_yaw_rad
            self._step_elapsed += dt
            with self._lock:
                if not self._awaiting_skill_done:
                    settled = (abs(self.vx) < 0.08 and abs(self.vy) < 0.08) or (self._step_elapsed >= cur.duration_s)
                    if settled:
                        if cur.skill_name:
                            self._pending_skill = cur.skill_name
                            self._awaiting_skill_done = True
                        else:
                            done = True

        if done:
            with self._lock:
                # Only clear if this same step wasn't already replaced by a new plan
                if self._current is cur:
                    self._current = None
                    self._step_elapsed = 0.0
                    self._step_started = False
                    self._target_delta_rad = 0.0
                    self._turned_rad = 0.0

        return self.vx, self.vy, self.wz, jump_trig, False
