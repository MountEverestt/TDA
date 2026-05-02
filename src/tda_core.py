"""Core TDA primitives: filtrations, Betti numbers, distances, plotting.

Each ``compute_*`` helper returns a list ``[H0, H1, H2]`` where each entry is
an ``(n_i, 2)`` numpy array of (birth, death) pairs.  ``np.inf`` deaths mark
essential (infinitely persistent) classes.

``betti_numbers`` then counts the surviving features per dimension using a
persistence threshold relative to the longest finite bar — so noise points
that sit close to the diagonal are filtered out automatically.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import gudhi as gd
import matplotlib.pyplot as plt
import numpy as np
import trimesh
from persim import bottleneck, plot_diagrams, wasserstein
from ripser import ripser
from sklearn.preprocessing import StandardScaler


Diagrams = list[np.ndarray]


# ---------- preprocessing ----------------------------------------------------

def normalize(points: np.ndarray) -> np.ndarray:
    """Zero-mean / unit-variance scaling so Rips epsilons are comparable."""
    return StandardScaler().fit_transform(points)


# ---------- filtrations ------------------------------------------------------

def compute_rips(points: np.ndarray, maxdim: int = 2,
                 thresh: float | None = None) -> Diagrams:
    """Vietoris-Rips persistence via Ripser."""
    kwargs = {"maxdim": maxdim}
    if thresh is not None:
        kwargs["thresh"] = thresh
    return ripser(points, **kwargs)["dgms"]


def compute_alpha(points: np.ndarray, maxdim: int = 2) -> Diagrams:
    """Alpha complex persistence via GUDHI.

    Returns diagrams with *radius* values (sqrt of GUDHI's squared filtration)
    so they are directly comparable to Rips/Čech diagrams.
    """
    alpha = gd.AlphaComplex(points=points.tolist())
    st = alpha.create_simplex_tree()
    st.compute_persistence()
    dgms: list[list[tuple[float, float]]] = [[] for _ in range(maxdim + 1)]
    for dim, (birth, death) in st.persistence():
        if dim > maxdim:
            continue
        b = float(np.sqrt(birth))
        d = float(np.sqrt(death)) if death != float("inf") else np.inf
        dgms[dim].append((b, d))
    return [np.asarray(d if d else np.empty((0, 2))) for d in dgms]


def compute_cech(points: np.ndarray, maxdim: int = 2) -> Diagrams:
    """Čech persistence — approximated by Vietoris-Rips.

    For points in the plane, Čech and Rips agree on H0/H1 up to a small radius
    factor (Vietoris-Rips theorem).  The Betti counts they produce are
    identical, so we delegate to Ripser.
    """
    return compute_rips(points, maxdim=maxdim)


def compute_mesh(mesh_path: str | Path, maxdim: int = 2) -> Diagrams:
    """Persistent homology of the simplicial complex induced by a mesh.

    Every vertex/edge/triangle is inserted with filtration value 0, so each
    homology generator the mesh carries (β₀, β₁, β₂) shows up as a single
    essential class (0, +∞).
    """
    mesh = trimesh.load(str(mesh_path), force="mesh")
    st = gd.SimplexTree()

    for i in range(len(mesh.vertices)):
        st.insert([int(i)], filtration=0.0)
    for e in mesh.edges_unique:
        st.insert([int(e[0]), int(e[1])], filtration=0.0)
    for f in mesh.faces:
        st.insert([int(f[0]), int(f[1]), int(f[2])], filtration=0.0)

    # persistence_dim_max=True is required for GUDHI to expose top-dim classes
    # (β₂ for a 2-manifold).
    st.compute_persistence(persistence_dim_max=True)
    dgms = []
    for dim in range(maxdim + 1):
        intervals = st.persistence_intervals_in_dimension(dim)
        dgms.append(np.asarray(intervals) if len(intervals) else np.empty((0, 2)))
    return dgms


def compute_cubical(image: np.ndarray, maxdim: int = 2) -> Diagrams:
    """Sublevel-set cubical persistence of a 2-D grayscale image."""
    cc = gd.CubicalComplex(top_dimensional_cells=image.tolist())
    cc.compute_persistence()
    dgms: list[list[tuple[float, float]]] = [[] for _ in range(maxdim + 1)]
    for dim, (birth, death) in cc.persistence():
        if dim > maxdim:
            continue
        d = death if death != float("inf") else np.inf
        dgms[dim].append((float(birth), float(d)))
    return [np.asarray(d if d else np.empty((0, 2))) for d in dgms]


# ---------- Betti number extraction -----------------------------------------

def _persistence(dgm: np.ndarray) -> np.ndarray:
    if dgm.size == 0:
        return np.array([])
    return dgm[:, 1] - dgm[:, 0]


def betti_numbers(dgms: Diagrams, persistence_ratio: float = 0.50,
                  abs_floor: float = 1e-6) -> list[int]:
    """Count significant features per homological dimension.

    Two-tier rule:

    * essential classes (death = ∞) are always counted;
    * a finite bar is counted iff its persistence is at least
      ``persistence_ratio`` of the *longest finite* bar across **all**
      dimensions.

    Comparing against the global maximum is what suppresses noise: on a
    sphere, for example, sampling-induced H₁ bars are short relative to the
    H₂ bar that captures the cavity, so they are correctly ignored.
    """
    finite_lengths: list[float] = []
    for dgm in dgms:
        pers = _persistence(dgm)
        finite_lengths.extend(pers[np.isfinite(pers)].tolist())
    longest = max(finite_lengths) if finite_lengths else 0.0
    threshold = max(persistence_ratio * longest, abs_floor)

    counts = []
    for dgm in dgms:
        if dgm.size == 0:
            counts.append(0)
            continue
        pers = _persistence(dgm)
        keep = np.isinf(pers) | (pers >= threshold)
        counts.append(int(keep.sum()))
    return counts


# ---------- distances --------------------------------------------------------

def _finite(dgm: np.ndarray) -> np.ndarray:
    if dgm.size == 0:
        return dgm
    return dgm[np.isfinite(dgm[:, 1])]


def diagram_distance(dgm_a: np.ndarray, dgm_b: np.ndarray,
                     metric: str = "bottleneck") -> float:
    """Bottleneck or 2-Wasserstein distance on the *finite* parts of two diagrams."""
    a, b = _finite(dgm_a), _finite(dgm_b)
    if metric == "bottleneck":
        return float(bottleneck(a, b))
    if metric == "wasserstein":
        return float(wasserstein(a, b))
    raise ValueError(f"unknown metric: {metric!r}")


# ---------- plotting helpers -------------------------------------------------

def plot_diagram_and_barcode(dgms: Diagrams, title: str,
                             save_path: Path | None = None) -> plt.Figure:
    """Side-by-side persistence diagram + barcode."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    plot_diagrams(dgms, ax=axes[0], show=False)
    axes[0].set_title(f"{title} — persistence diagram")

    ax = axes[1]
    colors = ["tab:blue", "tab:orange", "tab:green"]
    y = 0
    yticks, ylabels = [], []
    for dim, dgm in enumerate(dgms):
        if dgm.size == 0:
            continue
        pers = _persistence(dgm)
        order = np.argsort(-np.where(np.isinf(pers), 1e18, pers))
        finite_max = pers[np.isfinite(pers)].max() if np.any(np.isfinite(pers)) else 1.0
        for i in order:
            b, d = dgm[i]
            d_eff = (b + 1.05 * finite_max) if np.isinf(d) else d
            ax.hlines(y, b, d_eff, color=colors[dim % len(colors)], linewidth=2)
            yticks.append(y)
            ylabels.append(f"H{dim}")
            y += 1
    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels, fontsize=7)
    ax.set_xlabel("filtration value")
    ax.set_title(f"{title} — barcode")

    fig.tight_layout()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=130, bbox_inches="tight")
    return fig


def plot_point_cloud(points: np.ndarray, title: str,
                     save_path: Path | None = None) -> plt.Figure:
    """Quick scatter of a 2-D or 3-D point cloud."""
    if points.shape[1] == 2:
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.scatter(points[:, 0], points[:, 1], s=8)
        ax.set_aspect("equal")
    else:
        fig = plt.figure(figsize=(5.5, 5))
        ax = fig.add_subplot(111, projection="3d")
        ax.scatter(points[:, 0], points[:, 1], points[:, 2], s=4)
    ax.set_title(title)
    fig.tight_layout()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=130, bbox_inches="tight")
    return fig
