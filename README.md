# XPS DeCharge — Differential Charging Correction Workbench

A community-oriented web application (Python FastAPI + standalone zero-install HTML edition) for inspecting, modeling, and correcting **differential charging** in X-ray Photoelectron Spectroscopy (XPS) VAMAS (`.vms`) datasets, while **preserving all spectrometer transmission function metadata and block-level `Transmission` data**.

## Features
- **Lossless VAMAS (`.vms`) I/O**: Reads and writes ISO 14976 VAMAS files, preserving CasaXPS calibration comments (`Calib M = ... A = ...`), `DS_ANPROPID_TXFN_*` transmission header coefficients, and per-point `Transmission` columns.
- **Flexible Reference Selection**: Use an uncharged reference spectrum from **within the same VAMAS file** (e.g., `2AuPd TiO2 Fresh` vs `2NiPd TiO2 Fresh`) or **load a separate reference VAMAS file**.
- **Differential Charging Kernel Estimation**:
  - **Two-Component Shift Model**: Automatically finds the main peak offset $\Delta_0$, differential charging shift $\Delta_1$ (negative or positive BE), and charged fraction.
  - **Continuous Distribution (NNLS)**: Estimates a non-negative charging kernel $K(\Delta)$ across a configurable energy shift window.
- **Four Deconvolution & Correction Algorithms** (documented in [`docs/MATHEMATICAL_MANUAL.md`](docs/MATHEMATICAL_MANUAL.md)):
  1. **Gauss–Hermite Reciprocal-Space Fourier Deconvolution** (with reversible endpoint-discontinuity odd reflection, automated two-line white-noise cutoff $n_c$, and maximally flat $H_{\text{GH}}(n)$ passband inspired by Aspnes & Linford / Fourier-AI)
  2. **Tikhonov-Regularized NNLS** (smooth, non-negative, area-conserving)
  3. **Richardson-Lucy Iterative Deconvolution**
  4. **2-Component Shift & Subtract**
  - Optional **shared shift $\Delta$ with per-region fraction fitting** across elements.
- **Reciprocal-Space Diagnostics & Binary Residual Map**: Live $\ln|F_n|$ spectrum with two-line signal/noise intersection, overlaid $H_{\text{GH}}(n)$ transfer function, and a full-sweep **Binary / Magnitude-Weighted Residual Map** across candidate cutoffs.
- **CSV Export**: Export individual regions with `Binding_Energy_Calibrated_eV`, `Binding_Energy_Raw_eV`, `Kinetic_Energy_eV`, `Counts_Original`, `Counts_Corrected`, and `Transmission`.

## Quick Start

### Option A: Zero-Install Standalone Browser Edition
Open `standalone/xps_decharge.html` directly in Chrome, Edge, or Firefox.

### Option B: Python FastAPI Server
```bash
pip install -r requirements.txt
python run.py
```
Then open `http://127.0.0.1:8000` in your browser.
