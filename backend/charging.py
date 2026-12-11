"""
Differential Charging Analysis & Correction Engine for XPS Spectra.

Supports:
1. Reference-driven kernel estimation:
   - Two-component shift model (uncharged + differentially charged, either -BE or +BE)
   - Continuous charging distribution via regularized NNLS
2. Deconvolution / correction methods:
   - Tikhonov-regularized NNLS deconvolution (smooth, non-negative, area-preserving)
   - Richardson-Lucy iterative deconvolution (non-negative, count-conserving)
   - Two-component damped shift-and-subtract (algebraic stripping for discrete shifts)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy.optimize import minimize, nnls


@dataclass
class KernelEstimate:
    mode: str  # "two_component" | "continuous" | "manual"
    deltas: List[float]
    weights: List[float]
    primary_shift: float
    charged_shift: float
    charged_fraction: float
    r2: float
    rmse: float
    reconstructed_be: List[float]
    reconstructed_counts: List[float]


@dataclass
class CorrectionResult:
    be: np.ndarray
    original_counts: np.ndarray
    corrected_counts: np.ndarray
    reconstructed_counts: np.ndarray
    residual: np.ndarray
    r2_reconstruction: float
    area_ratio: float
    deltas_used: List[float]
    weights_used: List[float]
    method: str


def _ensure_ascending(be: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray, bool]:
    """Return arrays sorted in ascending BE order, plus a flag indicating if reversed."""
    if len(be) >= 2 and be[0] > be[-1]:
        return be[::-1].copy(), y[::-1].copy(), True
    return be.copy(), y.copy(), False


def estimate_two_component_kernel(
    ref_be: np.ndarray,
    ref_counts: np.ndarray,
    chg_be: np.ndarray,
    chg_counts: np.ndarray,
    shift_min: float = -5.0,
    shift_max: float = 5.0,
    min_abs_shift: float = 0.25,
) -> KernelEstimate:
    """
    Fit y_chg(E) ≈ w0 * y_ref(E - d0) + w1 * y_ref(E - d1) + bg
    where d0 is near 0 (main peak alignment) and d1 is the differential charging shift
    (negative for lower BE charging, positive for higher BE charging).
    """
    be_r, y_r, _ = _ensure_ascending(ref_be, ref_counts)
    be_c, y_c, was_desc = _ensure_ascending(chg_be, chg_counts)

    # Subtract edge baselines for cleaner shape matching, then allow residual bg in NNLS
    bg_r = float(min(y_r[0], y_r[-1]))
    y_r_sub = np.maximum(y_r - bg_r, 0.0)

    def eval_pair(d0: float, d1: float) -> Tuple[float, np.ndarray, np.ndarray]:
        r0 = np.interp(be_c - d0, be_r, y_r_sub, left=y_r_sub[0], right=y_r_sub[-1])
        r1 = np.interp(be_c - d1, be_r, y_r_sub, left=y_r_sub[0], right=y_r_sub[-1])
        A = np.column_stack([r0, r1, np.ones_like(be_c)])
        w, _ = nnls(A, y_c)
        pred = A @ w
        mse = float(np.mean((y_c - pred) ** 2))
        return mse, w, pred

    # Coarse grid search over d0 in [-0.5, 0.5] and d1 in [shift_min, shift_max]
    d0_grid = np.linspace(-0.5, 0.5, 11)
    d1_grid = np.linspace(shift_min, shift_max, int(round((shift_max - shift_min) / 0.2)) + 1)
    best_mse = float("inf")
    best_d0, best_d1 = 0.0, -1.5

    for d0 in d0_grid:
        for d1 in d1_grid:
            if abs(d1 - d0) < min_abs_shift:
                continue
            mse, _, _ = eval_pair(float(d0), float(d1))
            if mse < best_mse:
                best_mse = mse
                best_d0, best_d1 = float(d0), float(d1)

    # Local Nelder-Mead refinement
    def obj(params: np.ndarray) -> float:
        d0, d1 = float(params[0]), float(params[1])
        if abs(d0) > 1.0 or d1 < shift_min - 0.5 or d1 > shift_max + 0.5 or abs(d1 - d0) < min_abs_shift:
            return 1e30
        return eval_pair(d0, d1)[0]

    res = minimize(obj, np.array([best_d0, best_d1]), method="Nelder-Mead", options={"xatol": 1e-3, "maxiter": 120})
    d0_opt, d1_opt = float(res.x[0]), float(res.x[1])
    mse, w, pred = eval_pair(d0_opt, d1_opt)

    w_sum = float(w[0] + w[1])
    if w_sum > 0:
        w0_norm = float(w[0] / w_sum)
        w1_norm = float(w[1] / w_sum)
    else:
        w0_norm, w1_norm = 1.0, 0.0

    # Ensure primary component is the larger one
    if w1_norm > w0_norm:
        d0_opt, d1_opt = d1_opt, d0_opt
        w0_norm, w1_norm = w1_norm, w0_norm

    ss_tot = float(np.sum((y_c - np.mean(y_c)) ** 2))
    r2 = 1.0 - float(np.sum((y_c - pred) ** 2)) / ss_tot if ss_tot > 0 else 1.0
    rmse = float(np.sqrt(mse))

    if was_desc:
        be_out = be_c[::-1]
        pred_out = pred[::-1]
    else:
        be_out = be_c
        pred_out = pred

    return KernelEstimate(
        mode="two_component",
        deltas=[round(d0_opt, 4), round(d1_opt, 4)],
        weights=[round(w0_norm, 5), round(w1_norm, 5)],
        primary_shift=round(d0_opt, 4),
        charged_shift=round(d1_opt - d0_opt, 4),
        charged_fraction=round(w1_norm, 5),
        r2=round(r2, 6),
        rmse=round(rmse, 3),
        reconstructed_be=be_out.tolist(),
        reconstructed_counts=pred_out.tolist(),
    )


def estimate_continuous_kernel(
    ref_be: np.ndarray,
    ref_counts: np.ndarray,
    chg_be: np.ndarray,
    chg_counts: np.ndarray,
    shift_min: float = -4.0,
    shift_max: float = 4.0,
    step: float = 0.1,
    reg_lambda: float = 1e-3,
) -> KernelEstimate:
    """
    Estimate a continuous non-negative charging kernel K(delta) via regularized NNLS.
    """
    be_r, y_r, _ = _ensure_ascending(ref_be, ref_counts)
    be_c, y_c, was_desc = _ensure_ascending(chg_be, chg_counts)

    bg_r = float(min(y_r[0], y_r[-1]))
    y_r_sub = np.maximum(y_r - bg_r, 0.0)

    deltas = np.round(np.arange(shift_min, shift_max + step * 0.5, step), 3)
    cols = [np.interp(be_c - d, be_r, y_r_sub, left=y_r_sub[0], right=y_r_sub[-1]) for d in deltas]
    A_spec = np.column_stack(cols)
    A = np.column_stack([A_spec, np.ones_like(be_c)])

    # Mild L2 regularization on kernel weights (excluding constant background)
    n_k = len(deltas)
    scale = float(np.max(y_r_sub)) if np.max(y_r_sub) > 0 else 1.0
    reg_block = np.zeros((n_k, n_k + 1))
    reg_block[:, :n_k] = np.sqrt(reg_lambda) * scale * np.eye(n_k)

    A_aug = np.vstack([A, reg_block])
    b_aug = np.concatenate([y_c, np.zeros(n_k)])

    w, _ = nnls(A_aug, b_aug)
    kw = w[:n_k]
    pred = A @ w

    kw_sum = float(np.sum(kw))
    kw_norm = kw / kw_sum if kw_sum > 0 else kw

    # Keep significant weights (> 0.5%) for clean kernel representation
    mask = kw_norm > 0.005
    if not np.any(mask):
        mask[int(np.argmax(kw_norm))] = True
    sel_deltas = deltas[mask]
    sel_weights = kw_norm[mask]
    sel_weights = sel_weights / np.sum(sel_weights)

    idx_primary = int(np.argmax(sel_weights))
    primary_shift = float(sel_deltas[idx_primary])
    # Weighted mean of non-primary shifts
    other_mask = np.ones(len(sel_deltas), dtype=bool)
    other_mask[idx_primary] = False
    if np.any(other_mask) and np.sum(sel_weights[other_mask]) > 0:
        charged_shift = float(
            np.sum((sel_deltas[other_mask] - primary_shift) * sel_weights[other_mask])
            / np.sum(sel_weights[other_mask])
        )
        charged_fraction = float(np.sum(sel_weights[other_mask]))
    else:
        charged_shift = 0.0
        charged_fraction = 0.0

    ss_tot = float(np.sum((y_c - np.mean(y_c)) ** 2))
    r2 = 1.0 - float(np.sum((y_c - pred) ** 2)) / ss_tot if ss_tot > 0 else 1.0
    rmse = float(np.sqrt(np.mean((y_c - pred) ** 2)))

    if was_desc:
        be_out = be_c[::-1]
        pred_out = pred[::-1]
    else:
        be_out = be_c
        pred_out = pred

    return KernelEstimate(
        mode="continuous",
        deltas=[round(float(d), 4) for d in sel_deltas],
        weights=[round(float(wt), 5) for wt in sel_weights],
        primary_shift=round(primary_shift, 4),
        charged_shift=round(charged_shift, 4),
        charged_fraction=round(charged_fraction, 5),
        r2=round(r2, 6),
        rmse=round(rmse, 3),
        reconstructed_be=be_out.tolist(),
        reconstructed_counts=pred_out.tolist(),
    )


def build_convolution_matrix(n: int, step: float, deltas: List[float], weights: List[float]) -> np.ndarray:
    """
    Build the linear operator M such that (M @ y_true)[i] = sum_k w_k * y_true(E_i - delta_k).
    Assumes uniform ascending BE grid with spacing `step > 0`.
    """
    w_arr = np.asarray(weights, dtype=float)
    w_sum = np.sum(w_arr)
    if w_sum > 0:
        w_arr = w_arr / w_sum

    M = np.zeros((n, n), dtype=float)
    indices = np.arange(n, dtype=float)
    for d, w in zip(deltas, w_arr):
        if w <= 0:
            continue
        shift_pts = d / step
        src = indices - shift_pts
        lo = np.floor(src).astype(int)
        frac = src - lo
        for row in range(n):
            i0 = int(np.clip(lo[row], 0, n - 1))
            i1 = int(np.clip(lo[row] + 1, 0, n - 1))
            f = float(frac[row])
            M[row, i0] += w * (1.0 - f)
            M[row, i1] += w * f
    return M


def fit_fraction_for_locked_shift(
    ref_be: np.ndarray,
    ref_counts: np.ndarray,
    chg_be: np.ndarray,
    chg_counts: np.ndarray,
    primary_shift: float,
    charged_shift: float,
) -> Tuple[List[float], List[float]]:
    """
    Keep the differential charging shift (charged_shift) locked and fit only the
    region-specific charged fraction using the reference spectrum.
    """
    be_r, y_r, _ = _ensure_ascending(ref_be, ref_counts)
    be_c, y_c, _ = _ensure_ascending(chg_be, chg_counts)
    bg_r = float(min(y_r[0], y_r[-1]))
    y_r_sub = np.maximum(y_r - bg_r, 0.0)

    d0 = primary_shift
    d1 = primary_shift + charged_shift
    r0 = np.interp(be_c - d0, be_r, y_r_sub, left=y_r_sub[0], right=y_r_sub[-1])
    r1 = np.interp(be_c - d1, be_r, y_r_sub, left=y_r_sub[0], right=y_r_sub[-1])
    A = np.column_stack([r0, r1, np.ones_like(be_c)])
    w, _ = nnls(A, y_c)
    w_sum = float(w[0] + w[1])
    if w_sum <= 0:
        return [d0, d1], [1.0, 0.0]
    return [d0, d1], [float(w[0] / w_sum), float(w[1] / w_sum)]


def correct_spectrum(
    be: np.ndarray,
    counts: np.ndarray,
    deltas: List[float],
    weights: List[float],
    method: str = "tikhonov_nnls",
    reg_lambda: float = 0.05,
    rl_iterations: int = 25,
) -> CorrectionResult:
    """
    Invert the differential charging operator K on a target spectrum.

    Methods:
    - "tikhonov_nnls": Smoothness-regularized non-negative least squares deconvolution.
    - "richardson_lucy": Iterative Richardson-Lucy non-negative deconvolution.
    - "shift_subtract": Two-component iterative shift-and-subtract stripping.
    """
    be_asc, y_asc, was_desc = _ensure_ascending(be, counts)
    n = len(y_asc)
    step = float(abs(be_asc[1] - be_asc[0])) if n > 1 else 0.1

    bg = float(min(y_asc[0], y_asc[-1]))
    y_sub = np.maximum(y_asc - bg, 0.0)

    M = build_convolution_matrix(n, step, deltas, weights)

    if method == "richardson_lucy":
        x = np.maximum(y_sub.copy(), 1e-6)
        MT = M.T
        norm_factor = np.maximum(MT @ np.ones(n), 1e-12)
        for _ in range(max(1, rl_iterations)):
            conv = np.maximum(M @ x, 1e-12)
            ratio = y_sub / conv
            x = x * ((MT @ ratio) / norm_factor)
        x_sub = x

    elif method == "shift_subtract":
        # Iterative algebraic stripping for 2-component or multi-component dominant peak
        w_arr = np.asarray(weights, dtype=float)
        w_arr = w_arr / np.sum(w_arr) if np.sum(w_arr) > 0 else w_arr
        idx_dom = int(np.argmax(w_arr))
        w_dom = float(w_arr[idx_dom])
        d_dom = float(deltas[idx_dom])

        # Shift y_sub by -d_dom first if d_dom != 0
        if abs(d_dom) > 1e-6:
            y_work = np.interp(be_asc + d_dom, be_asc, y_sub, left=y_sub[0], right=y_sub[-1])
        else:
            y_work = y_sub.copy()

        x_est = y_work.copy()
        for _ in range(12):
            charged_contrib = np.zeros_like(x_est)
            for k, (d_k, w_k) in enumerate(zip(deltas, w_arr)):
                if k == idx_dom or w_k <= 0:
                    continue
                rel_d = d_k - d_dom
                charged_contrib += w_k * np.interp(be_asc - rel_d, be_asc, x_est, left=x_est[0], right=x_est[-1])
            x_est = np.maximum((y_work - charged_contrib) / max(w_dom, 0.1), 0.0)
        x_sub = x_est

    else:
        # Default: tikhonov_nnls
        if n >= 3:
            D2 = np.zeros((n - 2, n), dtype=float)
            idx_r = np.arange(n - 2)
            D2[idx_r, idx_r] = 1.0
            D2[idx_r, idx_r + 1] = -2.0
            D2[idx_r, idx_r + 2] = 1.0
            A_aug = np.vstack([M, np.sqrt(max(reg_lambda, 1e-6)) * D2])
            b_aug = np.concatenate([y_sub, np.zeros(n - 2)])
        else:
            A_aug = M
            b_aug = y_sub
        x_sub, _ = nnls(A_aug, b_aug)

    corr_asc = x_sub + bg
    recon_asc = (M @ x_sub) + bg
    resid_asc = y_asc - recon_asc

    ss_tot = float(np.sum((y_asc - np.mean(y_asc)) ** 2))
    r2 = 1.0 - float(np.sum(resid_asc ** 2)) / ss_tot if ss_tot > 0 else 1.0

    orig_area = float(np.trapezoid(y_asc, be_asc))
    corr_area = float(np.trapezoid(corr_asc, be_asc))
    area_ratio = corr_area / orig_area if orig_area > 0 else 1.0

    if was_desc:
        be_out = be_asc[::-1]
        orig_out = y_asc[::-1]
        corr_out = corr_asc[::-1]
        recon_out = recon_asc[::-1]
        resid_out = resid_asc[::-1]
    else:
        be_out = be_asc
        orig_out = y_asc
        corr_out = corr_asc
        recon_out = recon_asc
        resid_out = resid_asc

    return CorrectionResult(
        be=be_out,
        original_counts=orig_out,
        corrected_counts=corr_out,
        reconstructed_counts=recon_out,
        residual=resid_out,
        r2_reconstruction=round(r2, 6),
        area_ratio=round(area_ratio, 5),
        deltas_used=[float(d) for d in deltas],
        weights_used=[float(w) for w in weights],
        method=method,
    )
