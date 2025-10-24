# MINE (Mutual Information Neural Estimation) — PyTorch reproductions

This repository contains a PyTorch implementation of Mutual Information Neural Estimation (MINE) and a set of experiments reproducing results and demonstrations from the MINE literature.

The codebase provides:

- A flexible MINE estimator (biased/unbiased/f-div variants) and example statistics networks (`mine/models/mine.py`).
- Dataset generators for synthetic experiments: correlated Gaussians, 25 Gaussians, two-spirals, function-based datasets, and Stacked MNIST scaffolding (`mine/datasets.py`).
- Example uses of MINE:
	- Analytic MI vs correlation (rho experiment) with ground-truth comparison
	- Non-linear function experiments (x, x^3, sin(x) with noise)
	- MINE as a regularizer for conditional GANs (25 Gaussians demo)
	- BiGAN + MINE demonstrations
	- Information Bottleneck tooling and layerwise MI estimation (Tishby-style)
- A notebook holding the experiments: `mine/All Experiments.ipynb`.
---


## Quick start — prerequisites

- Python 3.7 (this project was developed and tested with Python 3.7)
- PyTorch (install the matching CUDA or CPU build for your machine)
- PyTorch Lightning (use the version pinned in `requirements.txt` when available)
- Other Python packages: numpy, matplotlib, scikit-learn, jupyterlab, etc.

This repository includes a `requirements.txt` file with dependency pins used when the project was developed. Prefer using that file to ensure compatibility (especially with PyTorch Lightning versions).

We recommend creating a virtual environment using Python 3.7 and installing dependencies from `requirements.txt`.

Example (PowerShell):

```powershell
# create venv with the Python 3.7 interpreter that exists on your machine
# Windows commonly provides the py launcher; the following creates a venv using Python 3.7
py -3.7 -m venv .venv
.\.venv\Scripts\Activate.ps1

# install package in editable mode (optional)
pip install -e .

# install pinned dependencies from requirements.txt
pip install -r requirements.txt
```


## Before running the notebook (`mine/All Experiments.ipynb`)

1. Install requirements and the package (see Quick start above).
2. Open Jupyter/Lab with the working directory set to the `mine/` directory. The notebook uses local imports like `from models.mine import ...` and `from datasets import ...`, so running the notebook from inside the `mine/` folder avoids import problems.

Alternative: run the notebook from repo root but ensure `mine/` is in `PYTHONPATH` or modify `sys.path` in the first cell.

3. Ensure `figures/` exists (the notebook saves output to `../figures/` relative to `mine/`). If it doesn't exist, create it from the repo root:

```powershell
mkdir figures
```

4. Adjust `num_gpus` at the top of the notebook if you don't have a GPU. Default notebook checks `torch.cuda.is_available()` and sets `device = 'cuda' if available`:

- For CPU-only runs, set `num_gpus = 0` in the first code cell.

5. (Optional) Set random seeds in the notebook if you need exact repeatability.

---

## Experiments in the notebook and where they live in the code

- Rho experiment: analytic MI vs correlation (`MutualInformationEstimator` in `mine/models/mine.py`). Plots saved to `figures/mi_estimation.png`.
- Function experiments: evaluates MI for functions f(x)=x, x^3, sin(x) across noise levels (heatmap generation) — `mine/models/mine.py` and notebook cells.
- GAN experiments: conditional GAN trained with/without MI regularizer to visualize clustering behavior on 25 Gaussians — `mine/models/gan.py` and notebook cells (saves `25gaussians.png`, `25gaussians_gan.png`, `25gaussians_mine.png`).
- BiGAN / Information Bottleneck: code under `mine/models/bidirectional.py` and `mine/models/information_bottleneck.py` provides networks and utilities; Tishby-style info plane computations are implemented in `TishbyNet`.

---

## Reproducible quick verification

To verify the environment quickly, open the notebook and run the first small cell that prints `device` and sets `num_gpus`. Then run the rho experiment (it's the MI vs correlation experiment) with reduced `steps` and `epochs` to get a fast smoke test.

Example quick smoke test (inside `mine/All Experiments.ipynb` modify these for speed):

- set `steps = 5`, `epochs = 20`, and `N = 1000` before running the rho experiment.

---