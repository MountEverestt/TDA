"""Render report.pdf — one cover page + one page per test case + summary.

Uses only matplotlib so we do not depend on LaTeX or a separate PDF toolchain.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image

from tda_core import compute_rips, normalize, diagram_distance
from data_generators import make_noisy_circle
from test_cases import run_all

ROOT = Path(__file__).resolve().parent.parent


def _add_text_page(pdf: PdfPages, lines: list[str], title: str) -> None:
    fig = plt.figure(figsize=(8.27, 11.69))  # A4
    fig.suptitle(title, fontsize=16, fontweight="bold", y=0.97)
    ax = fig.add_axes([0.08, 0.05, 0.84, 0.86])
    ax.axis("off")
    ax.text(0.0, 1.0, "\n".join(lines), va="top", ha="left",
            fontsize=10, family="monospace", wrap=True)
    pdf.savefig(fig); plt.close(fig)


def _add_case_page(pdf: PdfPages, result, page_no: int) -> None:
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.suptitle(f"{result.name} — {result.description}",
                 fontsize=14, fontweight="bold", y=0.97)
    info = (
        f"Filtration : {result.filtration}\n"
        f"Expected   : beta = {result.expected_betti}\n"
        f"Computed   : beta = {tuple(result.betti)}\n"
        f"Status     : {'PASS' if result.passed else 'FAIL'}"
    )
    fig.text(0.08, 0.90, info, fontsize=10, family="monospace", va="top")

    # point cloud / image (top-half) if available
    if result.point_fig is not None:
        ax_img = fig.add_axes([0.08, 0.45, 0.84, 0.40])
        ax_img.imshow(Image.open(result.point_fig)); ax_img.axis("off")

    # persistence diagram + barcode (always)
    bottom_y = 0.05 if result.point_fig is None else 0.05
    bottom_h = 0.78 if result.point_fig is None else 0.36
    ax_diag = fig.add_axes([0.05, bottom_y, 0.90, bottom_h])
    ax_diag.imshow(Image.open(result.diag_fig)); ax_diag.axis("off")

    fig.text(0.5, 0.02, f"page {page_no}", ha="center", fontsize=8, color="gray")
    pdf.savefig(fig); plt.close(fig)


def main() -> Path:
    out = ROOT / "report.pdf"
    results = run_all()

    cover_lines = [
        "TDA Assignment — Persistent Homology over Six Test Cases",
        "",
        "Course      : Computing Topology, Department of Computer Engineering",
        "              Chulalongkorn University",
        "Submission  : May 6, 2026",
        "",
        "This report covers six test cases that sweep the standard input",
        "modalities for TDA pipelines: 2-D and 3-D point clouds, a closed",
        "mesh, and a grayscale image. Each case computes a persistence",
        "diagram with the most appropriate filtration, derives Betti numbers,",
        "and is verified against ground truth.",
        "",
        "Pipeline summary:",
        "",
        "  - 2-D / 3-D point clouds   -> Vietoris-Rips or Alpha (ripser/GUDHI)",
        "  - Closed triangle mesh     -> SimplexTree from vertices/edges/faces",
        "  - 2-D grayscale image      -> sublevel-set CubicalComplex (GUDHI)",
        "",
        "Significance rule (Betti counting):",
        "  Essential classes (death = inf) are always counted. Finite bars",
        "  count only when their persistence is at least 0.5 x the longest",
        "  finite bar across ALL dimensions. Comparing against the global",
        "  maximum is what suppresses sampling-induced H1 noise on the",
        "  sphere -- those bars are short relative to the H2 cavity bar,",
        "  so the cavity is recovered correctly.",
        "",
        "Filtration choice notes:",
        "  - TC-3 uses Alpha (not Rips) for the 500-point sphere because",
        "    Rips H1 noise rivals the H2 cavity persistence at this density.",
        "    The notebook runs Rips alongside Alpha for comparison.",
        "  - TC-2 uses Vietoris-Rips as the Cech-equivalent (Vietoris-Rips",
        "    Theorem: in the plane the two complexes agree on H0/H1 up to a",
        "    small radius rescale).",
        "",
        "Reproducibility:",
        "  python src/data_generators.py    # rebuild data/",
        "  python src/test_cases.py         # PASS/FAIL summary",
        "  python -m pytest tests -v        # 7 automated tests",
        "  jupyter nbconvert --execute notebook.ipynb --inplace",
        "",
        "Results summary (also on the last page):",
    ]
    for r in results:
        ok = "PASS" if r.passed else "FAIL"
        cover_lines.append(
            f"  {r.name}  expected {r.expected_betti}  got {tuple(r.betti)}  {ok}"
        )

    with PdfPages(out) as pdf:
        _add_text_page(pdf, cover_lines, "TDA Assignment — Report")
        for i, r in enumerate(results, start=2):
            _add_case_page(pdf, r, page_no=i)

        # comparison page
        h1_a, h1_b = results[0].diagrams[1], results[1].diagrams[1]
        h1_a2 = compute_rips(normalize(make_noisy_circle(seed=42)), maxdim=1)[1]
        bottleneck_ab = diagram_distance(h1_a, h1_b, "bottleneck")
        wasserstein_ab = diagram_distance(h1_a, h1_b, "wasserstein")
        bottleneck_aa = diagram_distance(h1_a, h1_a2, "bottleneck")

        analysis = [
            "Persistence-diagram comparison",
            "",
            "TC-1 (noisy circle) and TC-2 (annulus) are topologically the same",
            "(beta_0 = beta_1 = 1) but have different geometry. We measure",
            "the geometric gap on H1 with two metrics that act on persistence",
            "diagrams: bottleneck and 2-Wasserstein.",
            "",
            f"  bottleneck (TC-1 vs TC-2)        : {bottleneck_ab:.4f}",
            f"  2-Wasserstein (TC-1 vs TC-2)     : {wasserstein_ab:.4f}",
            f"  bottleneck (TC-1 vs another      : {bottleneck_aa:.4f}",
            "                noisy circle, seed=42)",
            "",
            "Reading: the same-shape comparison is much smaller than the",
            "cross-shape one, which is what we want -- the metric is small",
            "when the underlying topology AND geometry agree, and grows",
            "when they diverge.",
            "",
            "Per-case computed Betti numbers (full):",
            "",
        ]
        for r in results:
            analysis.append(
                f"  {r.name}: {r.filtration:25s} expected={r.expected_betti}  got={tuple(r.betti)}"
            )
        _add_text_page(pdf, analysis, "Comparison & Summary")

    print("wrote", out)
    return out


if __name__ == "__main__":
    main()
