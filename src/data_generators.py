"""Generate synthetic datasets for the six TDA test cases."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh


def make_noisy_circle(n: int = 100, noise: float = 0.10, seed: int = 0) -> np.ndarray:
    """TC-1: N points around the unit circle plus Gaussian noise."""
    rng = np.random.default_rng(seed)
    theta = rng.uniform(0, 2 * np.pi, size=n)
    pts = np.column_stack([np.cos(theta), np.sin(theta)])
    pts += rng.normal(scale=noise, size=pts.shape)
    return pts


def make_annulus(n: int = 200, r_in: float = 0.5, r_out: float = 1.0,
                 seed: int = 1) -> np.ndarray:
    """TC-2: a square-ish annulus (ring) — points uniform between r_in and r_out."""
    rng = np.random.default_rng(seed)
    pts = []
    while len(pts) < n:
        xy = rng.uniform(-r_out, r_out, size=(n, 2))
        radii = np.linalg.norm(xy, axis=1)
        keep = (radii >= r_in) & (radii <= r_out)
        pts.extend(xy[keep].tolist())
    return np.asarray(pts[:n])


def make_sphere(n: int = 500, seed: int = 2) -> np.ndarray:
    """TC-3: N points uniform on the unit 2-sphere."""
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(n, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return v


def make_torus(n: int = 1000, R: float = 2.0, r: float = 1.0,
               seed: int = 3) -> np.ndarray:
    """TC-4: N points on the surface of a torus (R: major, r: minor radius)."""
    rng = np.random.default_rng(seed)
    # Rejection sampling so points are *uniform on the surface*, not in (u, v).
    pts = []
    while len(pts) < n:
        u = rng.uniform(0, 2 * np.pi, size=n)
        v = rng.uniform(0, 2 * np.pi, size=n)
        accept_prob = (R + r * np.cos(v)) / (R + r)
        keep = rng.uniform(size=n) < accept_prob
        u, v = u[keep], v[keep]
        x = (R + r * np.cos(v)) * np.cos(u)
        y = (R + r * np.cos(v)) * np.sin(u)
        z = r * np.sin(v)
        pts.extend(np.column_stack([x, y, z]).tolist())
    return np.asarray(pts[:n])


def make_cube_mesh(out_path: Path) -> trimesh.Trimesh:
    """TC-5: a closed cube mesh saved as .obj."""
    mesh = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(out_path)
    return mesh


def make_circle_image(size: int = 256, radius: int = 90,
                      thickness: int = 4) -> np.ndarray:
    """TC-6: grayscale image of a circle ring on a white background.

    Pixels are floats in [0, 1] where 0 is the dark ring and 1 is background.
    Sublevel set filtration grows from low (the ring) up, so the loop appears.
    """
    yy, xx = np.mgrid[0:size, 0:size].astype(float)
    cx = cy = size / 2.0
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    img = np.ones((size, size), dtype=float)
    ring = np.abs(dist - radius) <= thickness
    img[ring] = 0.0
    return img


def generate_all(data_dir: Path) -> dict:
    """Materialize every test fixture under ``data_dir``."""
    data_dir.mkdir(parents=True, exist_ok=True)
    paths = {}

    tc1 = make_noisy_circle()
    np.save(data_dir / "tc1_circle.npy", tc1)
    paths["tc1"] = data_dir / "tc1_circle.npy"

    tc2 = make_annulus()
    np.save(data_dir / "tc2_annulus.npy", tc2)
    paths["tc2"] = data_dir / "tc2_annulus.npy"

    tc3 = make_sphere()
    np.save(data_dir / "tc3_sphere.npy", tc3)
    paths["tc3"] = data_dir / "tc3_sphere.npy"

    tc4 = make_torus()
    np.save(data_dir / "tc4_torus.npy", tc4)
    paths["tc4"] = data_dir / "tc4_torus.npy"

    cube_path = data_dir / "tc5_cube.obj"
    make_cube_mesh(cube_path)
    paths["tc5"] = cube_path

    tc6 = make_circle_image()
    np.save(data_dir / "tc6_circle.npy", tc6)
    paths["tc6"] = data_dir / "tc6_circle.npy"

    return paths


if __name__ == "__main__":
    here = Path(__file__).resolve().parent.parent / "data"
    out = generate_all(here)
    for k, v in out.items():
        print(f"{k}: {v}")
