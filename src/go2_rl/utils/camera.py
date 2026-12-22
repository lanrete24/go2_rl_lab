"""Third-person game-style over-the-shoulder chase camera for Genesis Viewer."""

from __future__ import annotations

import math

import numpy as np
from genesis.utils.geom import pos_lookat_up_to_T

_WORLD_UP = np.array([0.0, 0.0, 1.0], dtype=np.float64)


class ThirdPersonChaseCamera:
    """Smooth behind-and-above chase camera that tracks robot position and heading (yaw).

    Uses circular (sin/cos) filtering on yaw to avoid wrap-around jumps at +-pi, and slower
    vertical tracking so jumping or stepping over rough blocks looks cinematic without jitter.
    """

    def __init__(
        self,
        distance: float = 1.85,
        height: float = 0.80,
        look_ahead: float = 0.45,
        look_z_offset: float = 0.15,
        pos_alpha: float = 0.14,
        z_alpha: float = 0.06,
        yaw_alpha: float = 0.08,
    ) -> None:
        self.distance = float(distance)
        self.height = float(height)
        self.look_ahead = float(look_ahead)
        self.look_z_offset = float(look_z_offset)
        self.pos_alpha = float(pos_alpha)
        self.z_alpha = float(z_alpha)
        self.yaw_alpha = float(yaw_alpha)

        self._initialized = False
        self._smooth_xy = np.zeros(2, dtype=np.float64)
        self._smooth_z = 0.0
        self._smooth_cos = 1.0
        self._smooth_sin = 0.0

    def reset(self) -> None:
        self._initialized = False

    def update(self, viewer, base_pos: np.ndarray, yaw_rad: float, ground_z: float | None = None) -> None:
        if viewer is None:
            return
        xy = np.asarray(base_pos[:2], dtype=np.float64)
        ref_z = float(ground_z) + 0.32 if ground_z is not None else float(base_pos[2])
        cy, sy = math.cos(yaw_rad), math.sin(yaw_rad)

        if not self._initialized:
            self._smooth_xy = xy.copy()
            self._smooth_z = ref_z
            self._smooth_cos = cy
            self._smooth_sin = sy
            self._initialized = True
        else:
            self._smooth_xy = (1.0 - self.pos_alpha) * self._smooth_xy + self.pos_alpha * xy
            self._smooth_z = (1.0 - self.z_alpha) * self._smooth_z + self.z_alpha * ref_z
            self._smooth_cos = (1.0 - self.yaw_alpha) * self._smooth_cos + self.yaw_alpha * cy
            self._smooth_sin = (1.0 - self.yaw_alpha) * self._smooth_sin + self.yaw_alpha * sy
            norm = math.hypot(self._smooth_cos, self._smooth_sin) + 1e-8
            self._smooth_cos /= norm
            self._smooth_sin /= norm

        fwd_x, fwd_y = self._smooth_cos, self._smooth_sin
        cam_pos = np.array(
            [
                self._smooth_xy[0] - self.distance * fwd_x,
                self._smooth_xy[1] - self.distance * fwd_y,
                self._smooth_z + self.height,
            ],
            dtype=np.float64,
        )
        lookat = np.array(
            [
                self._smooth_xy[0] + self.look_ahead * fwd_x,
                self._smooth_xy[1] + self.look_ahead * fwd_y,
                self._smooth_z + self.look_z_offset,
            ],
            dtype=np.float64,
        )
        pose = pos_lookat_up_to_T(cam_pos, lookat, _WORLD_UP)
        viewer.set_camera_pose(pose=pose)
