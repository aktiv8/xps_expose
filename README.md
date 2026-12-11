# XPS DeCharge — Differential Charging Correction Workbench

A community-oriented web application for inspecting, modeling, and correcting **differential charging** in X-ray Photoelectron Spectroscopy (XPS) VAMAS (`.vms`) datasets, while **preserving all spectrometer transmission function metadata and block-level `Transmission` data**.

## Features
- **Lossless VAMAS (`.vms`) I/O**: Reads and writes ISO 14976 VAMAS files, preserving CasaXPS calibration comments (`Calib M = ... A = ...`), `DS_ANPROPID_TXFN_*` transmission header coefficients, and per-point `Transmission` columns.
- **Flexible Reference Selection**: Use an uncharged reference spectrum from **within the same VAMAS file** (e.g., `2AuPd TiO2 Fresh` vs `2NiPd TiO2 Fresh`) or **load a separate reference VAMAS file**.
- **Differential Charging Kernel Estimation**:
  - **Two-Component Shift Model**: Automatically finds the main peak offset $\Delta_0$, differential charging shift $\Delta_1$ (negative or positive BE), and charged fraction.
  - **Continuous Distribution (NNLS)**: Estimates a non-negative charging kernel $K(\Delta)$ across a configurable energy shift window.
- **Multiple Deconvolution Algorithms**:
  - **Tikhonov-Regularized NNLS** (smooth, non-negative, area-conserving)
  - **Richardson-Lucy Iterative Deconvolution**
  - **2-Component Shift & Subtract**
  - Optional **shared shift $\Delta$ with per-region fraction fitting** (useful when e.g. C 1s has a different charged-patch coverage than Ti 2p / O 1s, while sharing the same charging magnitude).
- **CSV Export**: Export individual regions with `Binding_Energy_Calibrated_eV`, `Binding_Energy_Raw_eV`, `Kinetic_Energy_eV`, `Counts_Original`, `Counts_Corrected`, and `Transmission`.

## Quick Start
```bash
pip install -r requirements.txt
python run.py
```
Then open `http://127.0.0.1:8000` in your browser.
