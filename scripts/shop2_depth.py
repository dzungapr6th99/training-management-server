"""Depth encoding and overhead obstacle memory for the Shop2 work surface."""

import numpy as np
from shelf_perception import backproject


def depth_mm(depth):
    """Encode optical-axis metres as uint16 millimetres; zero means invalid."""
    valid = np.isfinite(depth) & (depth > 0) & (depth <= 65.535)
    return np.rint(np.where(valid, depth, 0) * 1000).astype(np.uint16)


def depth_rgb(depth_mm, lo, hi, min_valid):
    """uint16 mm -> (H, W, 3) uint8 grey, near = bright; 0 where there is no depth (or nearer than min_valid m, the
    sensor's minimum range). The dataset's camera1_depth video (npz_to_lerobot.py) and the policy's depth image in
    evaluation (shop2_sim.py --agent-cameras) both use this, so training and inference see the same encoding."""
    d = depth_mm.astype(np.float32) / 1000.0
    valid = (d > max(min_valid, 1e-6))
    g = np.where(valid, 255.0 * (1.0 - (np.clip(d, lo, hi) - lo) / (hi - lo)), 0.0)
    return np.repeat(np.rint(g).astype(np.uint8)[..., None], 3, axis=2)


class CounterMemory:
    """Accumulate visible surfaces in a fixed overhead grid during the head scan."""

    def __init__(self, bay_half, counter_top, image_size):
        self.bay_half = bay_half
        self.counter_top = counter_top
        self.image_size = image_size
        self.left = -bay_half - 0.39
        self.front = -1.05
        self.cell = 0.02
        self.width = int(np.ceil(-2 * self.left / self.cell))
        self.height = int(np.ceil((0.57 - self.front) / self.cell))
        self.clear()

    def clear(self):
        self.cells = np.zeros((self.height, self.width), dtype=np.uint8)
        self.rendered = None

    def observe(self, depth, calibration, camera_to_world):
        stride = 4
        fx, fy, cx, cy = calibration
        # Sample pixel centers of the original image, not the reduced image.
        sampled_k = (fx / stride, fy / stride, (cx - 0.5) / stride + 0.5,
                     (cy - 0.5) / stride + 0.5)
        points = backproject(depth[::stride, ::stride], sampled_k, camera_to_world[:3, 3],
                             camera_to_world[:3, :3]).reshape(-1, 3)
        x, y, z = points.T
        above = z - self.counter_top
        on_counter = (x >= self.left) & (x < -self.left) & (y >= self.front) & (y < 0.57)
        on_counter &= (np.abs(x) >= self.bay_half) | (y >= 0.19)
        visible = on_counter & (above >= -0.012) & (above <= 0.35)
        cols = ((x[visible] - self.left) / self.cell).astype(int)
        rows = ((y[visible] - self.front) / self.cell).astype(int)
        evidence = np.where(above[visible] > 0.015, 2, 1)
        np.maximum.at(self.cells, (rows, cols), evidence)
        self.rendered = None

    def image(self):
        """RGB map: dark unknown, grey observed tabletop, orange raised surface."""
        if self.rendered is None:
            colors = np.array([[16, 16, 16], [100, 100, 100], [255, 145, 32]], dtype=np.uint8)
            rows = self.height - 1 - np.arange(self.image_size) * self.height // self.image_size
            cols = np.arange(self.image_size) * self.width // self.image_size
            self.rendered = colors[self.cells[np.ix_(rows, cols)]]
        return self.rendered
