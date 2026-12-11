"""
Differential Charging Analysis, Reciprocal-Space Fourier Diagnostics, & Correction Engine for XPS Spectra.

Supports:
1. Reference-driven kernel estimation:
   - Two-component shift model (uncharged + differentially charged, either -BE or +BE)
   - Continuous charging distribution via regularized NNLS
2. Reciprocal-Space (Fourier-AI / Aspnes-Linford) Analysis:
   - Reversible endpoint-discontinuity & slope removal (linear ramp + odd periodic reflection)
   - Two-line automated white-noise cutoff detection on ln|F_n|
   - Gauss-Hermite maximally flat transfer function H_GH(n; n_GH, M)
   - Full-sweep Binary Residual Map (sign & normalized residual views across cutoffs)
3. Deconvolution / correction methods:
   - Gauss-Hermite Reciprocal-Space Fourier Deconvolution (maximally flat signal preservation, auto-cutoff)
   - Tikhonov-regularized NNLS deconvolution (smooth, non-negative, area-preserving)
   - Richardson-Lucy iterative deconvolution (non-negative, count-conserving)
   - Two-component damped shift-and-subtract (algebraic stripping for discrete shifts)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple
import numpy as np
from scipy.optimize import brentq, minimize, nnls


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
class FourierDiagnostics:
    freq_indices: List[float]
    log_magnitudes: List[float]
    auto_cutoff_nc: float
    auto_n_gh: float
    active_cutoff_nc: float
    active_n_gh: float
    gh_order: int
    signal_line_intercept: float
    signal_line_slope: float
    noise_floor_log: float
    transfer_function: List[float]
    sweep_be: List[float]
    sweep_cutoffs_nc: List[float]
    binary_residual_map: List[List[int]]
    weighted_residual_map: List[List[float]]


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
    gh_cutoff_nc_used: Optional[float] = None
    auto_cutoff_nc: Optional[float] = None


def _ensure_ascending(be: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray, bool]:
    """Return arrays sorted in ascending BE order, plus a flag indicating if reversed."""
    if len(be) >= 2 and be[0] > be[-1]:
        return be[::-1].copy(), y[::-1].copy(), True
    return be.copy(), y.copy(), False


def gauss_hermite_transfer_function(
    freq_indices: np.ndarray,
    n_gh: float,
    order_m: int = 4,
) -> np.ndarray:
    """
    Hoffman-Kouri-Pollak / Aspnes-Linford Gauss-Hermite transfer function:
        H_GH(n; n_GH, M) = exp(-(n / n_GH)^2) * sum_{m=0}^{M} (1 / m!) * (n / n_GH)^{2m}

    Maximally flat (first 2M+1 derivatives vanish at n = 0) and monotonically decays to 0.
    """
    n_gh_safe = max(float(n_gh), 0.25)
    u2 = (np.asarray(freq_indices, dtype=float) / n_gh_safe) ** 2
    poly = np.ones_like(u2, dtype=float)
    term = np.ones_like(u2, dtype=float)
    for m in range(1, max(0, int(order_m)) + 1):
        term = term * u2 / float(m)
        poly = poly + term
    return np.exp(-u2) * poly


def gh_half_power_ratio(order_m: int = 4) -> float:
    """
    Solve for u_{1/2} such that H_GH(u_{1/2}; n_GH=1, M) = 0.5, linking an effective
    reciprocal-space brick-wall cutoff n_c to n_GH = n_c / u_{1/2}
    (for M=4, u_{1/2} ≈ 2.1604, matching Aspnes & Linford: n_c=7 <-> n_GH=3.24).
    """
    if order_m <= 0:
        return float(np.sqrt(np.log(2.0)))

    def f(u: float) -> float:
        return float(gauss_hermite_transfer_function(np.array([u]), 1.0, order_m)[0] - 0.5)

    try:
        return float(brentq(f, 0.5, 10.0))
    except ValueError:
        return 2.1604


def remove_endpoint_discontinuity_odd_extension(y_asc: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Reversible endpoint-discontinuity removal for XPS spectra with inelastic steps:
    1. Subtract exact linear ramp connecting y_asc[0] and y_asc[-1] so endpoints are 0.
    2. Construct odd (anti-symmetric) periodic reflection of length 2*(N-1), eliminating
       both 0th-order value jumps (1/n) and 1st-order slope jumps (1/n^2) in DFT space.
    """
    n = len(y_asc)
    if n < 3:
        return y_asc.copy(), np.zeros_like(y_asc), y_asc.copy()
    ramp = np.linspace(float(y_asc[0]), float(y_asc[-1]), n)
    y_detrend = y_asc - ramp
    y_odd = np.concatenate([y_detrend, -y_detrend[-2:0:-1]])
    return y_detrend, ramp, y_odd


def estimate_two_line_cutoff(
    freq_indices: np.ndarray,
    log_magnitudes: np.ndarray,
) -> Tuple[float, float, float, float]:
    """
    Two-line piecewise regression on reciprocal-space ln|F(n)| (excluding DC n=0):
    - Signal region (n <= n_c): exponential decay -> linear in ln|F(n)|: a_1 + b_1 * n (b_1 < 0)
    - Noise region  (n >  n_c): white-noise floor -> flat constant c_2

    Returns (auto_nc, intercept_a1, slope_b1, noise_floor_c2).
    """
    m = len(freq_indices)
    if m < 8:
        c_floor = float(np.mean(log_magnitudes)) if m > 0 else 0.0
        return 4.0, c_floor + 1.0, -0.25, c_floor

    best_sse = float("inf")
    best_params: Optional[Tuple[float, float, float, float]] = None

    min_k = 4
    max_k = max(min_k + 2, int(m * 0.70))
    for k in range(min_k, max_k):
        x1 = freq_indices[:k]
        y1 = log_magnitudes[:k]
        y2 = log_magnitudes[k:]
        if len(y2) < 3:
            break
        # Closed-form linear regression on (x1, y1)
        xm = float(np.mean(x1))
        ym = float(np.mean(y1))
        dx = x1 - xm
        denom = float(np.sum(dx * dx))
        if denom <= 1e-12:
            continue
        slope = float(np.sum(dx * (y1 - ym)) / denom)
        if slope >= -1e-5:
            continue
        intercept = ym - slope * xm
        c2 = float(np.mean(y2))
        if intercept + slope * x1[0] <= c2:
            continue

        sse = float(np.sum((y1 - (intercept + slope * x1)) ** 2) + np.sum((y2 - c2) ** 2))
        if sse < best_sse:
            best_sse = sse
            n_inter = (c2 - intercept) / slope
            nc_clamped = float(np.clip(n_inter, float(freq_indices[2]), float(freq_indices[max_k - 1])))
            best_params = (nc_clamped, intercept, slope, c2)

    if best_params is None:
        c2 = float(np.median(log_magnitudes[m // 2 :]))
        a1 = float(np.max(log_magnitudes[:4]))
        nc_fallback = float(freq_indices[min(m - 1, max(4, m // 5))])
        b1 = (c2 - a1) / max(nc_fallback, 1.0)
        return nc_fallback, a1, b1, c2

    return best_params


def analyze_reciprocal_space(
    be: np.ndarray,
    counts: np.ndarray,
    gh_order: int = 4,
    active_cutoff_nc: Optional[float] = None,
    n_sweep: int = 20,
) -> FourierDiagnostics:
    """
    Compute reciprocal-space ln|F_n|, automated two-line cutoff n_c, Gauss-Hermite
    transfer function H_GH(n), and full-sweep Binary & Magnitude-Weighted Residual Maps.
    """
    be_asc, y_asc, was_desc = _ensure_ascending(be, counts)
    n = len(y_asc)
    _, ramp, y_odd = remove_endpoint_discontinuity_odd_extension(y_asc)

    F_odd = np.fft.rfft(y_odd)
    # Odd extension has length 2*(n-1); mode k corresponds to k/2 full cycles across length n
    max_k = min(len(F_odd), max(16, int(n * 1.0)))
    k_vals = np.arange(1, max_k, dtype=float)
    freq_indices = k_vals / 2.0
    mags = np.abs(F_odd[1:max_k])
    log_mags = np.log(np.maximum(mags, 1e-9))

    auto_nc, a1, b1, c2 = estimate_two_line_cutoff(freq_indices, log_mags)
    u_half = gh_half_power_ratio(gh_order)
    auto_ngh = max(1.0, auto_nc / u_half)

    use_nc = auto_nc if (active_cutoff_nc is None or active_cutoff_nc <= 0) else float(active_cutoff_nc)
    use_ngh = max(1.0, use_nc / u_half)

    tf_curve = gauss_hermite_transfer_function(freq_indices, use_ngh, order_m=gh_order)

    # Full-sweep Binary Residual Map & Weighted Residual Map across candidate cutoffs
    max_sweep_nc = float(min(max(auto_nc * 1.8, 25.0), max(10.0, n * 0.42)))
    sweep_cutoffs = np.linspace(2.5, max_sweep_nc, max(8, n_sweep))
    all_k = np.arange(len(F_odd), dtype=float) / 2.0

    # Estimate high-frequency shot-noise standard deviation from highest cutoff residual
    ngh_hi = max(1.0, max_sweep_nc / u_half)
    H_hi = gauss_hermite_transfer_function(all_k, ngh_hi, order_m=gh_order)
    y_hi = np.fft.irfft(F_odd * H_hi, n=len(y_odd))[:n] + ramp
    sigma_noise = float(np.std(y_asc - y_hi))
    if sigma_noise <= 1e-9:
        sigma_noise = 1.0

    # Downsample BE slightly ONLY if huge survey (>600 pts) so JSON stays nimble
    stride = 1 if n <= 600 else int(np.ceil(n / 500))
    be_plot = (be_asc[::-1] if was_desc else be_asc)[::stride]

    bin_map: List[List[int]] = []
    wt_map: List[List[float]] = []
    for nc_cand in sweep_cutoffs:
        ngh_cand = max(0.8, float(nc_cand) / u_half)
        H_c = gauss_hermite_transfer_function(all_k, ngh_cand, order_m=gh_order)
        y_filt = np.fft.irfft(F_odd * H_c, n=len(y_odd))[:n] + ramp
        resid = y_asc - y_filt
        if was_desc:
            resid = resid[::-1]
        resid_ds = resid[::stride]
        signs = [1 if v >= 0 else -1 for v in resid_ds]
        weighted = [round(float(np.tanh(v / (1.5 * sigma_noise))), 3) for v in resid_ds]
        bin_map.append(signs)
        wt_map.append(weighted)

    return FourierDiagnostics(
        freq_indices=[round(float(x), 2) for x in freq_indices],
        log_magnitudes=[round(float(v), 4) for v in log_mags],
        auto_cutoff_nc=round(auto_nc, 2),
        auto_n_gh=round(auto_ngh, 2),
        active_cutoff_nc=round(use_nc, 2),
        active_n_gh=round(use_ngh, 2),
        gh_order=gh_order,
        signal_line_intercept=round(a1, 4),
        signal_line_slope=round(b1, 5),
        noise_floor_log=round(c2, 4),
        transfer_function=[round(float(h), 5) for h in tf_curve],
        sweep_be=[round(float(e), 3) for e in be_plot],
        sweep_cutoffs_nc=[round(float(c), 2) for c in sweep_cutoffs],
        binary_residual_map=bin_map,
        weighted_residual_map=wt_map,
    )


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
    where d0 is near 0 (main peak alignment) and d1 is the differential charging shift.
    """
    be_r, y_r, _ = _ensure_ascending(ref_be, ref_counts)
    be_c, y_c, was_desc = _ensure_ascending(chg_be, chg_counts)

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

    if w1_norm > w0_norm:
        d0_opt, d1_opt = d1_opt, d0_opt
        w0_norm, w1_norm = w1_norm, w0_norm

    ss_tot = float(np.sum((y_c - np.mean(y_c)) ** 2))
    r2 = 1.0 - float(np.sum((y_c - pred) ** 2)) / ss_tot if ss_tot > 0 else 1.0
    rmse = float(np.sqrt(mse))

    be_out = be_c[::-1] if was_desc else be_c
    pred_out = pred[::-1] if was_desc else pred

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
    """Estimate a continuous non-negative charging kernel K(delta) via regularized NNLS."""
    be_r, y_r, _ = _ensure_ascending(ref_be, ref_counts)
    be_c, y_c, was_desc = _ensure_ascending(chg_be, chg_counts)

    bg_r = float(min(y_r[0], y_r[-1]))
    y_r_sub = np.maximum(y_r - bg_r, 0.0)

    deltas = np.round(np.arange(shift_min, shift_max + step * 0.5, step), 3)
    cols = [np.interp(be_c - d, be_r, y_r_sub, left=y_r_sub[0], right=y_r_sub[-1]) for d in deltas]
    A_spec = np.column_stack(cols)
    A = np.column_stack([A_spec, np.ones_like(be_c)])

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

    mask = kw_norm > 0.005
    if not np.any(mask):
        mask[int(np.argmax(kw_norm))] = True
    sel_deltas = deltas[mask]
    sel_weights = kw_norm[mask]
    sel_weights = sel_weights / np.sum(sel_weights)

    idx_primary = int(np.argmax(sel_weights))
    primary_shift = float(sel_deltas[idx_primary])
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

    be_out = be_c[::-1] if was_desc else be_c
    pred_out = pred[::-1] if was_desc else pred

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
    gh_cutoff_nc: Optional[float] = None,
    gh_order: int = 4,
    wiener_eps: float = 1e-4,
) -> CorrectionResult:
    """
    Invert the differential charging operator K on a target spectrum.

    Methods:
    - "gauss_hermite_fourier": Reciprocal-space deconvolution regularized with a maximally flat
      Gauss-Hermite transfer function H_GH(n), automated two-line cutoff n_c, and reversible
      asymptotic + raised-cosine endpoint extension.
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

    used_nc: Optional[float] = None
    auto_nc_val: Optional[float] = None

    if method == "gauss_hermite_fourier":
        # 1. Determine optimal cutoff n_c via endpoint-detrended odd extension + two-line noise fit
        _, _, y_odd = remove_endpoint_discontinuity_odd_extension(y_asc)
        F_odd = np.fft.rfft(y_odd)
        max_k = min(len(F_odd), max(16, n))
        freq_idx = np.arange(1, max_k, dtype=float) / 2.0
        log_mags = np.log(np.maximum(np.abs(F_odd[1:max_k]), 1e-9))
        auto_nc, _, _, _ = estimate_two_line_cutoff(freq_idx, log_mags)
        auto_nc_val = round(auto_nc, 2)

        use_nc = auto_nc if (gh_cutoff_nc is None or gh_cutoff_nc <= 0) else float(gh_cutoff_nc)
        used_nc = round(use_nc, 2)
        u_half = gh_half_power_ratio(gh_order)
        n_gh_window = max(1.0, use_nc / u_half)

        # 2. Construct C^1-smooth periodic extension preserving flat XPS inelastic plateaus
        max_shift_pts = int(np.ceil(max((abs(d) for d in deltas), default=1.0) / max(step, 1e-6)))
        pad = max(32, max_shift_pts + 20)
        y_left = float(np.mean(y_asc[: min(3, n)]))
        y_right = float(np.mean(y_asc[max(0, n - 3) :]))
        bridge = 0.5 * (y_right + y_left) + 0.5 * (y_right - y_left) * np.cos(np.linspace(0.0, np.pi, pad))
        y_ext = np.concatenate([np.full(pad, y_left), y_asc, np.full(pad, y_right), bridge])
        n_ext = len(y_ext)

        F_ext = np.fft.rfft(y_ext)
        freqs_cpp = np.fft.rfftfreq(n_ext, d=1.0)
        w_arr = np.asarray(weights, dtype=float)
        w_arr = w_arr / np.sum(w_arr) if np.sum(w_arr) > 0 else w_arr

        K_hat = np.zeros_like(F_ext, dtype=complex)
        for d, w in zip(deltas, w_arr):
            if w > 0:
                K_hat = K_hat + w * np.exp(-2j * np.pi * freqs_cpp * (d / step))

        # Scale window cutoff n_gh_window from length-n cycles to length-n_ext cycles
        n_gh_ext = n_gh_window * (float(n_ext) / float(max(n, 1)))
        H_gh = gauss_hermite_transfer_function(np.arange(len(F_ext), dtype=float), n_gh_ext, order_m=gh_order)

        inv_filter = H_gh * np.conj(K_hat) / (np.abs(K_hat) ** 2 + max(wiener_eps, 1e-9))
        x_ext = np.fft.irfft(F_ext * inv_filter, n=n_ext)
        corr_asc = np.maximum(x_ext[pad : pad + n], 0.0)

        # Forward reconstruction using matching padded domain
        x_pad_ext = np.concatenate([np.full(pad, y_left), corr_asc, np.full(pad, y_right), bridge])
        recon_asc = np.fft.irfft(np.fft.rfft(x_pad_ext) * K_hat, n=n_ext)[pad : pad + n]

    elif method == "richardson_lucy":
        x = np.maximum(y_sub.copy(), 1e-6)
        MT = M.T
        norm_factor = np.maximum(MT @ np.ones(n), 1e-12)
        for _ in range(max(1, rl_iterations)):
            conv = np.maximum(M @ x, 1e-12)
            ratio = y_sub / conv
            x = x * ((MT @ ratio) / norm_factor)
        corr_asc = x + bg
        recon_asc = (M @ x) + bg

    elif method == "shift_subtract":
        w_arr = np.asarray(weights, dtype=float)
        w_arr = w_arr / np.sum(w_arr) if np.sum(w_arr) > 0 else w_arr
        idx_dom = int(np.argmax(w_arr))
        w_dom = float(w_arr[idx_dom])
        d_dom = float(deltas[idx_dom])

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
        corr_asc = x_est + bg
        recon_asc = (M @ x_est) + bg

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
        gh_cutoff_nc_used=used_nc,
        auto_cutoff_nc=auto_nc_val,
    )
