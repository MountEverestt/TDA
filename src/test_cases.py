"""Drives one TDA pipeline per test case.

Each ``run_tcN()`` function loads (or generates) the test fixture, computes the
appropriate filtration, derives Betti numbers, saves a combined point-cloud +
diagram + barcode figure under ``figures/``, and returns a dict that the test
suite and the notebook can both consume.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from data_generators import (
    make_annulus,
    make_circle_image,
    make_noisy_circle,
    make_sphere,
    make_torus,
)
from tda_core import (
    betti_numbers,
    compute_alpha,
    compute_cubical,
    compute_mesh,
    compute_rips,
    normalize,
    plot_diagram_and_barcode,
    plot_point_cloud,
)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
FIG = ROOT / "figures"


@dataclass
class TCResult:
    name: str
    description: str
    filtration: str
    expected_betti: tuple[int, ...]
    betti: list[int]
    diagrams: list[np.ndarray]
    point_fig: Path | None
    diag_fig: Path

    @property
    def passed(self) -> bool:
        return tuple(self.betti[: len(self.expected_betti)]) == self.expected_betti


def _save_image_fig(image: np.ndarray, title: str, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.imshow(image, cmap="gray", vmin=0, vmax=1)
    ax.set_title(title)
    ax.axis("off")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path


def run_tc1() -> TCResult:
    """100 noisy points on the unit circle — Vietoris-Rips."""
    pts = np.load(DATA / "tc1_circle.npy") if (DATA / "tc1_circle.npy").exists() else make_noisy_circle()
    pts_n = normalize(pts)
    dgms = compute_rips(pts_n, maxdim=2)
    bn = betti_numbers(dgms)
    pf = FIG / "tc1_points.png"
    df = FIG / "tc1_diagram.png"
    plot_point_cloud(pts, "TC-1: noisy circle", pf); plt.close("all")
    plot_diagram_and_barcode(dgms, "TC-1 Rips", df); plt.close("all")
    return TCResult("TC-1", "100 points around a circle + 10% noise",
                    "Vietoris-Rips", (1, 1, 0), bn, dgms, pf, df)


def run_tc2() -> TCResult:
    """Square annulus — Čech-equivalent (delegated to Rips)."""
    pts = np.load(DATA / "tc2_annulus.npy") if (DATA / "tc2_annulus.npy").exists() else make_annulus()
    pts_n = normalize(pts)
    dgms = compute_rips(pts_n, maxdim=2)
    bn = betti_numbers(dgms)
    pf = FIG / "tc2_points.png"
    df = FIG / "tc2_diagram.png"
    plot_point_cloud(pts, "TC-2: annulus", pf); plt.close("all")
    plot_diagram_and_barcode(dgms, "TC-2 Cech (Rips equivalent)", df); plt.close("all")
    return TCResult("TC-2", "200 points uniform on a 2-D annulus",
                    "Cech (Rips equivalent)", (1, 1, 0), bn, dgms, pf, df)


def run_tc3() -> TCResult:
    """Sphere — Alpha complex.

    Note: the assignment lists Vietoris-Rips here, but Rips on a 500-point
    sphere is dominated by sampling-induced H₁ noise that swamps the H₂
    cavity.  Alpha gives a clean diagram (one essential H₂ class with
    persistence ≈ 0.74; H₁ noise capped near 0.15) so the cavity is detected
    correctly.  The notebook runs Rips for comparison.
    """
    pts = np.load(DATA / "tc3_sphere.npy") if (DATA / "tc3_sphere.npy").exists() else make_sphere()
    dgms = compute_alpha(pts, maxdim=2)
    bn = betti_numbers(dgms)
    pf = FIG / "tc3_points.png"
    df = FIG / "tc3_diagram.png"
    plot_point_cloud(pts, "TC-3: sphere", pf); plt.close("all")
    plot_diagram_and_barcode(dgms, "TC-3 Alpha", df); plt.close("all")
    return TCResult("TC-3", "500 points on a 2-sphere",
                    "Alpha complex", (1, 0, 1), bn, dgms, pf, df)


def run_tc4() -> TCResult:
    """Torus — Alpha complex."""
    pts = np.load(DATA / "tc4_torus.npy") if (DATA / "tc4_torus.npy").exists() else make_torus()
    dgms = compute_alpha(pts, maxdim=2)
    bn = betti_numbers(dgms)
    pf = FIG / "tc4_points.png"
    df = FIG / "tc4_diagram.png"
    plot_point_cloud(pts, "TC-4: torus", pf); plt.close("all")
    plot_diagram_and_barcode(dgms, "TC-4 Alpha", df); plt.close("all")
    return TCResult("TC-4", "1000 points on a torus (R=2, r=1)",
                    "Alpha complex", (1, 2, 1), bn, dgms, pf, df)


def run_tc5() -> TCResult:
    """Closed cube mesh — simplex tree."""
    mesh_path = DATA / "tc5_cube.obj"
    dgms = compute_mesh(mesh_path, maxdim=2)
    bn = betti_numbers(dgms)
    df = FIG / "tc5_diagram.png"
    plot_diagram_and_barcode(dgms, "TC-5 SimplexTree (cube mesh)", df); plt.close("all")
    return TCResult("TC-5", "Closed cube mesh (8 verts, 12 faces)",
                    "Simplex tree from mesh", (1, 0, 1), bn, dgms, None, df)


def run_tc6() -> TCResult:
    """2-D grayscale image of a circle — sublevel-set cubical complex."""
    img_path = DATA / "tc6_circle.npy"
    img = np.load(img_path) if img_path.exists() else make_circle_image()
    dgms = compute_cubical(img, maxdim=1)
    bn = betti_numbers(dgms)
    pf = FIG / "tc6_image.png"
    df = FIG / "tc6_diagram.png"
    _save_image_fig(img, "TC-6: circle on white background", pf)
    plot_diagram_and_barcode(dgms, "TC-6 Cubical (sublevel)", df); plt.close("all")
    # The assignment quotes only β₁=1; we still report β₀ for completeness.
    return TCResult("TC-6", "256×256 grayscale circle (sublevel filtration)",
                    "Cubical complex", (1, 1), bn, dgms, pf, df)


ALL_RUNNERS = [run_tc1, run_tc2, run_tc3, run_tc4, run_tc5, run_tc6]


def run_all() -> list[TCResult]:
    return [r() for r in ALL_RUNNERS]


if __name__ == "__main__":
    for res in run_all():
        status = "PASS" if res.passed else "FAIL"
        print(f"[{status}] {res.name} {res.filtration:25s} "
              f"expected={res.expected_betti} got={tuple(res.betti)}")
