"""Native Genesis Viewer keyboard controller (Arrows + double-tap Up sprint + Space jump)."""

from __future__ import annotations

import math
import threading
import time

from genesis.vis.keybindings import Key, KeyAction, Keybind


class KeyboardController:
    """Thread-safe keyboard controller for real-time Go2 locomotion & jumping in Genesis Viewer.

    Controls:
        Up (hold)          : Smooth accelerate forward up to walk_max_vx (1.4 m/s)
        Double-tap Up+hold : Sprint mode up to sprint_max_vx (2.0 m/s); exits on release
        Down               : Decelerate / reverse (-0.8 m/s)
        Left / Right       : Turn left / right (auto-locks heading straight when released)
        Q / E              : Strafe left / right
        Space              : Trigger jump
        Backspace          : Reset robot to origin
    """

    def __init__(
        self,
        walk_max_vx: float = 1.4,
        sprint_max_vx: float = 2.0,
        min_vx: float = -0.8,
        max_vy: float = 0.45,
        max_wz: float = 1.0,
        accel_x: float = 2.6,
        sprint_accel_x: float = 3.2,
        decel_x: float = 3.4,
        double_tap_window_s: float = 0.35,
        heading_kp: float = 1.6,
    ) -> None:
        self.walk_max_vx = float(walk_max_vx)
        self.sprint_max_vx = float(sprint_max_vx)
        self.min_vx = float(min_vx)
        self.max_vy = float(max_vy)
        self.max_wz = float(max_wz)
        self.accel_x = float(accel_x)
        self.sprint_accel_x = float(sprint_accel_x)
        self.decel_x = float(decel_x)
        self.double_tap_window_s = float(double_tap_window_s)
        self.heading_kp = float(heading_kp)

        self._lock = threading.Lock()
        self._pressed: set[str] = set()
        self._jump_requested = False
        self._reset_requested = False
        self._last_up_press_ts: float = -1e9
        self.sprinting: bool = False

        self.vx = 0.0
        self.vy = 0.0
        self.wz = 0.0
        self._locked_yaw: float | None = None

    def _set_key(self, name: str, is_down: bool, now: float | None = None) -> None:
        ts = time.monotonic() if now is None else float(now)
        with self._lock:
            if is_down:
                # Guard against OS key-repeat firing multiple PRESS while key is already held
                was_down = name in self._pressed
                self._pressed.add(name)
                if name == "up" and not was_down:
                    if (ts - self._last_up_press_ts) <= self.double_tap_window_s:
                        self.sprinting = True
                    self._last_up_press_ts = ts
                elif name == "down":
                    self.sprinting = False
            else:
                self._pressed.discard(name)
                if name == "up":
                    self.sprinting = False

    def _on_jump(self) -> None:
        with self._lock:
            self._jump_requested = True

    def _on_reset(self) -> None:
        with self._lock:
            self._reset_requested = True

    def attach(self, viewer) -> None:
        """Register arrow keys, Q/E, Space, and Backspace callbacks onto a built Genesis Viewer."""
        if viewer is None:
            return
        key_map = [
            ("up", Key.UP),
            ("down", Key.DOWN),
            ("left", Key.LEFT),
            ("right", Key.RIGHT),
            ("strafe_l", Key.Q),
            ("strafe_r", Key.E),
        ]
        binds: list[Keybind] = []
        for name, key in key_map:
            binds.append(
                Keybind(
                    f"go2_{name}_press",
                    key,
                    key_action=KeyAction.PRESS,
                    callback=self._set_key,
                    args=(name, True),
                    allow_overload=True,
                )
            )
            binds.append(
                Keybind(
                    f"go2_{name}_release",
                    key,
                    key_action=KeyAction.RELEASE,
                    callback=self._set_key,
                    args=(name, False),
                    allow_overload=True,
                )
            )
        binds.append(
            Keybind(
                "go2_jump",
                Key.SPACE,
                key_action=KeyAction.PRESS,
                callback=self._on_jump,
                allow_overload=True,
            )
        )
        binds.append(
            Keybind(
                "go2_reset",
                Key.BACKSPACE,
                key_action=KeyAction.PRESS,
                callback=self._on_reset,
                allow_overload=True,
            )
        )
        viewer.register_keybinds(*binds, overwrite=True)

    def has_manual_input(self) -> bool:
        """True if any keyboard control key is currently held or a jump/reset was just pressed."""
        with self._lock:
            return bool(self._pressed) or self._jump_requested or self._reset_requested

    def reset_state(self, current_yaw_rad: float = 0.0) -> None:
        with self._lock:
            self._jump_requested = False
            self._reset_requested = False
            self.sprinting = False
            self._last_up_press_ts = -1e9
        self.vx = 0.0
        self.vy = 0.0
        self.wz = 0.0
        self._locked_yaw = current_yaw_rad

    def step(self, dt: float, current_yaw_rad: float) -> tuple[float, float, float, bool, bool]:
        """Compute smooth (vx, vy, wz, jump_triggered, reset_triggered) for this control step."""
        with self._lock:
            pressed = set(self._pressed)
            sprinting = self.sprinting
            jump_trig = self._jump_requested
            reset_trig = self._reset_requested
            self._jump_requested = False
            self._reset_requested = False

        # Longitudinal velocity: normal Up -> walk_max_vx (1.4), double-tap Up -> sprint_max_vx (2.0)
        if "up" in pressed and "down" not in pressed:
            target_max = self.sprint_max_vx if sprinting else self.walk_max_vx
            accel = self.sprint_accel_x if sprinting else self.accel_x
            if self.vx < target_max:
                self.vx = min(target_max, self.vx + accel * dt)
            elif self.vx > target_max:
                self.vx = max(target_max, self.vx - self.decel_x * dt)
        elif "down" in pressed and "up" not in pressed:
            self.vx = max(self.min_vx, self.vx - self.accel_x * dt)
        else:
            if self.vx > 0.0:
                self.vx = max(0.0, self.vx - self.decel_x * dt)
            elif self.vx < 0.0:
                self.vx = min(0.0, self.vx + self.decel_x * dt)

        # Lateral strafe (Q / E)
        target_vy = 0.0
        if "strafe_l" in pressed and "strafe_r" not in pressed:
            target_vy = self.max_vy
        elif "strafe_r" in pressed and "strafe_l" not in pressed:
            target_vy = -self.max_vy
        self.vy += (target_vy - self.vy) * min(1.0, 10.0 * dt)
        if abs(self.vy) < 1e-3 and target_vy == 0.0:
            self.vy = 0.0

        # Yaw turning (Left / Right) with automatic straight-line heading hold when moving
        turning = ("left" in pressed) ^ ("right" in pressed)
        if turning:
            target_wz = self.max_wz if "left" in pressed else -self.max_wz
            self.wz += (target_wz - self.wz) * min(1.0, 12.0 * dt)
            self._locked_yaw = current_yaw_rad
        else:
            if self._locked_yaw is None:
                self._locked_yaw = current_yaw_rad
            if abs(self.vx) > 0.05 or abs(self.vy) > 0.05:
                yaw_err = math.atan2(
                    math.sin(self._locked_yaw - current_yaw_rad),
                    math.cos(self._locked_yaw - current_yaw_rad),
                )
                self.wz = max(-0.8, min(0.8, self.heading_kp * yaw_err))
            else:
                self.wz = 0.0
                self._locked_yaw = current_yaw_rad

        return self.vx, self.vy, self.wz, jump_trig, reset_trig
