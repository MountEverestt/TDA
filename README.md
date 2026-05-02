# TDA Assignment — Topological Analysis of Six Datasets

Persistent homology over six fixtures (point clouds, a closed mesh, and a grayscale image). Each case is run end to end, asserts the expected Betti numbers, and saves a persistence diagram + barcode under `figures/`.

## Layout

```
TDA/
├── src/
│   ├── data_generators.py   # build TC-1..TC-6 inputs from scratch
│   ├── tda_core.py          # filtrations, Betti counting, distances, plots
│   └── test_cases.py        # one runner per test case (returns TCResult)
├── tests/
│   ├── conftest.py
│   └── test_betti.py        # pytest assertions + bottleneck distance check
├── data/                    # generated .npy / .obj fixtures
├── figures/                 # persistence diagrams + barcodes (one per TC)
├── notebook.ipynb           # walks through every case with embedded plots
├── report.pdf               # writeup
├── requirements.txt
└── README.md
```

## Setup

```bash
python -m venv .venv
.venv/Scripts/activate          # PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run

```bash
python src/data_generators.py        # (re)build data/
python src/test_cases.py             # run all six cases, print PASS/FAIL
python -m pytest tests -v            # automated test suite
python -m jupyter nbconvert --to notebook --execute notebook.ipynb --inplace
```

## Test cases

| #     | Input                            | Filtration   | Expected Betti |
|-------|----------------------------------|--------------|----------------|
| TC-1  | 100 noisy points on a circle     | Vietoris–Rips| (1, 1, 0)      |
| TC-2  | 200 points in a 2-D annulus      | Cech ≅ Rips  | (1, 1, 0)      |
| TC-3  | 500 points on a 2-sphere         | Alpha¹       | (1, 0, 1)      |
| TC-4  | 1000 points on a torus           | Alpha        | (1, 2, 1)      |
| TC-5  | Closed cube mesh (`.obj`)        | Simplex tree | (1, 0, 1)      |
| TC-6  | 256×256 circle image             | Cubical      | (1, 1)         |

¹ Vietoris–Rips on a 500-point sphere is dominated by sampling-induced H₁ noise that is comparable in persistence to the H₂ cavity, so the cavity is hard to read off with a fixed threshold. Alpha gives a clean diagram and is what the `run_tc3()` runner uses; the notebook also runs Rips for comparison so the failure mode is visible.

## How significance is decided

`betti_numbers()` in `src/tda_core.py` counts:

* every essential class (death = ∞), plus
* every finite bar whose persistence is at least `0.5 ×` the *longest* finite bar across **all** dimensions.

Comparing to the global maximum is what suppresses noise. On a sphere, finite H₁ bars from sampling are short relative to the H₂ class that captures the cavity, so they are correctly ignored.
