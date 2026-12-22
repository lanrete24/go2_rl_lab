"""Procedural terrain heightfields (undulating hills, stairs, and discrete blocks) with GPU queries."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch


class UndulatingTerrain:
    """Generates a continuous undulating or mixed (stairs + discrete blocks + waves) terrain heightfield.

    Coordinate convention matches Genesis `convert_heightfield_to_watertight_trimesh`:
        x = origin_x + row * horizontal_scale
        y = origin_y + col * horizontal_scale
        z = height_field[row, col] * vertical_scale   (vertical_scale=1.0 -> heightfield in meters)
    """

    def __init__(self, terrain_cfg: dict[str, Any], device: torch.device) -> None:
        self.cfg = terrain_cfg
        self.device = device
        self.mode = str(terrain_cfg.get("mode", "undulating"))

        self.size_x = float(terrain_cfg.get("size_x", 48.0))
        self.size_y = float(terrain_cfg.get("size_y", 48.0))
        self.horizontal_scale = float(terrain_cfg.get("horizontal_scale", 0.25))
        self.vertical_scale = 1.0

        self.origin_x = -0.5 * self.size_x
        self.origin_y = -0.5 * self.size_y

        self.num_rows = int(round(self.size_x / self.horizontal_scale)) + 1
        self.num_cols = int(round(self.size_y / self.horizontal_scale)) + 1

        if self.mode == "mixed":
            self.height_field_np = self._build_mixed_heightfield(terrain_cfg)
        else:
            self.height_field_np = self._build_undulating_heightfield(terrain_cfg)
        self.height_field = torch.as_tensor(self.height_field_np, dtype=torch.float32, device=self.device)

        margin = float(terrain_cfg.get("spawn_margin", 6.0))
        self.spawn_x_range = (self.origin_x + margin, self.origin_x + self.size_x - margin)
        self.spawn_y_range = (self.origin_y + margin, self.origin_y + self.size_y - margin)

        # Precompute local height-scan offsets in robot base frame
        scan_x = terrain_cfg.get("height_scan_x", [-0.5, -0.25, 0.0, 0.25, 0.5])
        scan_y = terrain_cfg.get("height_scan_y", [-0.4, -0.2, 0.0, 0.2, 0.4])
        gx, gy = np.meshgrid(np.array(scan_x, dtype=np.float32), np.array(scan_y, dtype=np.float32), indexing="ij")
        self.scan_offsets = torch.as_tensor(
            np.stack([gx.ravel(), gy.ravel()], axis=-1), dtype=torch.float32, device=self.device
        )
        self.num_scan_points = int(self.scan_offsets.shape[0])

    def _build_undulating_heightfield(self, cfg: dict[str, Any]) -> np.ndarray:
        seed = int(cfg.get("seed", 42))
        rng = np.random.default_rng(seed)

        x = np.linspace(self.origin_x, self.origin_x + (self.num_rows - 1) * self.horizontal_scale, self.num_rows)
        y = np.linspace(self.origin_y, self.origin_y + (self.num_cols - 1) * self.horizontal_scale, self.num_cols)
        xx, yy = np.meshgrid(x, y, indexing="ij")

        wave_amp = float(cfg.get("wave_amplitude", 0.16))
        rough_amp = float(cfg.get("rough_amplitude", 0.025))
        flat_center_radius = float(cfg.get("flat_center_radius", 1.5))

        h = (
            0.55 * wave_amp * np.sin(2.0 * np.pi * xx / 7.5) * np.cos(2.0 * np.pi * yy / 8.5)
            + 0.30 * wave_amp * np.sin(2.0 * np.pi * (0.7 * xx + 0.7 * yy) / 4.8 + 0.8)
            + 0.15 * wave_amp * np.cos(2.0 * np.pi * (0.6 * xx - 0.8 * yy) / 3.2 + 1.7)
        )

        if rough_amp > 0.0:
            rough = rng.uniform(-rough_amp, rough_amp, size=h.shape)
            padded = np.pad(rough, 1, mode="edge")
            rough_smooth = (
                padded[:-2, :-2] + padded[:-2, 1:-1] + padded[:-2, 2:]
                + padded[1:-1, :-2] + padded[1:-1, 1:-1] + padded[1:-1, 2:]
                + padded[2:, :-2] + padded[2:, 1:-1] + padded[2:, 2:]
            ) / 9.0
            h = h + rough_smooth

        if flat_center_radius > 0.0:
            dist = np.sqrt(xx * xx + yy * yy)
            blend = np.clip((dist - flat_center_radius) / 1.5, 0.0, 1.0)
            blend = blend * blend * (3.0 - 2.0 * blend)
            h = h * blend

        return h.astype(np.float32)

    def _tile_pyramid_stairs(
        self, rows: int, cols: int, step_width_m: float, step_height_m: float, border_m: float = 0.8
    ) -> np.ndarray:
        """Pyramid stairs rising toward tile center with a flat top platform."""
        h = np.zeros((rows, cols), dtype=np.float32)
        sw = max(1, int(round(step_width_m / self.horizontal_scale)))
        border = max(1, int(round(border_m / self.horizontal_scale)))
        platform = max(3, int(round(1.6 / self.horizontal_scale)))

        start_x, stop_x = border, rows - border
        start_y, stop_y = border, cols - border
        level = 0
        while (stop_x - start_x) > platform and (stop_y - start_y) > platform:
            level += 1
            h[start_x:stop_x, start_y:stop_y] = level * step_height_m
            start_x += sw
            stop_x -= sw
            start_y += sw
            stop_y -= sw
        return h

    def _tile_linear_stairs_track(
        self, rows: int, cols: int, step_width_m: float, step_height_m: float
    ) -> np.ndarray:
        """Start pad at center followed by ascending & descending stairs along +x (great for showcase playback)."""
        h = np.zeros((rows, cols), dtype=np.float32)
        xs = (np.arange(rows) - rows / 2.0) * self.horizontal_scale
        ys = (np.arange(cols) - cols / 2.0) * self.horizontal_scale
        # Along +x from 1.2m onward: 4 steps up, 1.2m landing, 4 steps down
        num_steps = 4
        x_start = 1.2
        up_end = x_start + num_steps * step_width_m
        plat_end = up_end + 1.2
        down_end = plat_end + num_steps * step_width_m
        for r, xv in enumerate(xs):
            if x_start <= xv < up_end:
                lvl = int((xv - x_start) // step_width_m) + 1
                h[r, :] = lvl * step_height_m
            elif up_end <= xv < plat_end:
                h[r, :] = num_steps * step_height_m
            elif plat_end <= xv < down_end:
                lvl = num_steps - int((xv - plat_end) // step_width_m) - 1
                h[r, :] = max(0, lvl) * step_height_m
            elif xv < -1.4:
                # Reverse direction (-x): gentle 3-step staircase
                d = -1.4 - xv
                if d < 3 * step_width_m:
                    h[r, :] = (int(d // step_width_m) + 1) * step_height_m
                elif d < 3 * step_width_m + 1.2:
                    h[r, :] = 3 * step_height_m
        # Fade gently near y borders so adjacent tiles connect smoothly
        edge_mask = np.clip((0.5 * cols * self.horizontal_scale - np.abs(ys)) / 0.8, 0.0, 1.0)
        h *= edge_mask[None, :]
        return h

    def _tile_discrete_blocks(
        self,
        rows: int,
        cols: int,
        rng: np.random.Generator,
        max_height_m: float,
        num_blocks: int,
        min_size_m: float = 0.6,
        max_size_m: float = 1.8,
    ) -> np.ndarray:
        """Randomly placed discrete raised/recessed rectangular blocks/stones."""
        h = np.zeros((rows, cols), dtype=np.float32)
        min_c = max(2, int(round(min_size_m / self.horizontal_scale)))
        max_c = max(min_c + 1, int(round(max_size_m / self.horizontal_scale)))
        border = max(2, int(round(0.6 / self.horizontal_scale)))
        heights = np.array([-max_height_m, -0.5 * max_height_m, 0.5 * max_height_m, max_height_m], dtype=np.float32)

        for _ in range(num_blocks):
            w = int(rng.integers(min_c, max_c + 1))
            l = int(rng.integers(min_c, max_c + 1))
            if rows - border - w <= border or cols - border - l <= border:
                continue
            r0 = int(rng.integers(border, rows - border - w))
            c0 = int(rng.integers(border, cols - border - l))
            h[r0 : r0 + w, c0 : c0 + l] = float(rng.choice(heights))
        return h

    def _tile_waves(self, rows: int, cols: int, amp_m: float) -> np.ndarray:
        xs = np.arange(rows, dtype=np.float32) * self.horizontal_scale
        ys = np.arange(cols, dtype=np.float32) * self.horizontal_scale
        xx, yy = np.meshgrid(xs, ys, indexing="ij")
        h = amp_m * np.sin(2.0 * np.pi * xx / 4.5) * np.sin(2.0 * np.pi * yy / 4.5)
        # Zero at tile borders for seamless stitching
        wx = np.sin(np.pi * np.linspace(0.0, 1.0, rows))[:, None]
        wy = np.sin(np.pi * np.linspace(0.0, 1.0, cols))[None, :]
        return (h * wx * wy).astype(np.float32)

    def _build_mixed_heightfield(self, cfg: dict[str, Any]) -> np.ndarray:
        """Build a 3x3 tiled challenge map: center stairs showcase, pyramid stairs, discrete blocks, and waves."""
        seed = int(cfg.get("seed", 42))
        rng = np.random.default_rng(seed)

        step_height = float(cfg.get("stair_height", 0.085))
        step_width = float(cfg.get("stair_width", 0.40))
        block_height = float(cfg.get("block_max_height", 0.075))
        block_count = int(cfg.get("blocks_per_tile", 35))
        wave_amp = float(cfg.get("wave_amplitude", 0.18))

        # 3x3 layout (row=x, col=y): center (1,1) -> +x stairs, (2,1) -> discrete blocks right ahead!
        layout = [
            ["blocks", "pyramid_stairs", "waves"],
            ["blocks", "center_stairs",  "blocks"],
            ["waves",  "blocks",         "pyramid_stairs"],
        ]

        h = np.zeros((self.num_rows, self.num_cols), dtype=np.float32)
        r_edges = np.linspace(0, self.num_rows, 4, dtype=int)
        c_edges = np.linspace(0, self.num_cols, 4, dtype=int)

        for ti in range(3):
            for tj in range(3):
                r0, r1 = int(r_edges[ti]), int(r_edges[ti + 1])
                c0, c1 = int(c_edges[tj]), int(c_edges[tj + 1])
                tr, tc = r1 - r0, c1 - c0
                kind = layout[ti][tj]
                if kind == "center_stairs":
                    tile = self._tile_linear_stairs_track(tr, tc, step_width, step_height)
                elif kind == "pyramid_stairs":
                    tile = self._tile_pyramid_stairs(tr, tc, step_width, step_height)
                elif kind == "blocks":
                    tile = self._tile_discrete_blocks(tr, tc, rng, block_height, block_count)
                elif kind == "waves":
                    tile = self._tile_waves(tr, tc, wave_amp)
                else:
                    tile = np.zeros((tr, tc), dtype=np.float32)
                h[r0:r1, c0:c1] = tile

        return h.astype(np.float32)

    @property
    def pos(self) -> tuple[float, float, float]:
        return (self.origin_x, self.origin_y, 0.0)

    def query_height(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Bilinearly interpolate terrain height (meters) for arbitrary batched (x, y) tensors."""
        u = (x - self.origin_x) / self.horizontal_scale
        v = (y - self.origin_y) / self.horizontal_scale

        u = u.clamp(0.0, float(self.num_rows - 1) - 1e-4)
        v = v.clamp(0.0, float(self.num_cols - 1) - 1e-4)

        i0 = torch.floor(u).long()
        j0 = torch.floor(v).long()
        i1 = (i0 + 1).clamp(max=self.num_rows - 1)
        j1 = (j0 + 1).clamp(max=self.num_cols - 1)

        du = u - i0.float()
        dv = v - j0.float()

        h00 = self.height_field[i0, j0]
        h10 = self.height_field[i1, j0]
        h01 = self.height_field[i0, j1]
        h11 = self.height_field[i1, j1]

        return (
            (1.0 - du) * (1.0 - dv) * h00
            + du * (1.0 - dv) * h10
            + (1.0 - du) * dv * h01
            + du * dv * h11
        )

    def query_local_height_scan(
        self, base_pos: torch.Tensor, base_yaw: torch.Tensor
    ) -> torch.Tensor:
        """Sample terrain heights relative to robot base z on a yaw-aligned local grid."""
        cos_y = torch.cos(base_yaw).unsqueeze(1)
        sin_y = torch.sin(base_yaw).unsqueeze(1)
        ox = self.scan_offsets[:, 0].unsqueeze(0)
        oy = self.scan_offsets[:, 1].unsqueeze(0)

        world_x = base_pos[:, 0:1] + cos_y * ox - sin_y * oy
        world_y = base_pos[:, 1:2] + sin_y * ox + cos_y * oy
        ground_z = self.query_height(world_x, world_y)
        return (base_pos[:, 2:3] - ground_z).clamp(-1.0, 1.0)
