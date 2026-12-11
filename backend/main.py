"""
FastAPI backend for XPS Differential Charging Correction Workbench.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel

from backend.charging import (
    CorrectionResult,
    analyze_reciprocal_space,
    correct_spectrum,
    estimate_continuous_kernel,
    estimate_two_component_kernel,
    fit_fraction_for_locked_shift,
)
from backend.vamas import VamasBlock, VamasDataset, block_to_csv, parse_vamas_text

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"
SAMPLE_VMS = BASE_DIR / "sample_data" / "Dom_Conway_TiO2_Sampels.vms"

app = FastAPI(title="XPS Differential Charging Workbench", version="0.2.0")

# In-memory session state (single-user / local workbench)
STATE: Dict[str, object] = {
    "main_dataset": None,          # Optional[VamasDataset]
    "ref_dataset": None,           # Optional[VamasDataset] (separate reference file)
    "corrected_blocks": {},        # Dict[int, CorrectionResult] keyed by main block index
}


def _block_summary(blk: VamasBlock, idx: int, source: str, is_corrected: bool = False) -> dict:
    be_cal = blk.binding_energy_calibrated
    return {
        "index": idx,
        "source": source,
        "block_id": blk.block_id,
        "sample_id": blk.sample_id,
        "n_points": blk.n_points,
        "step_ev": round(abs(blk.abscissa_inc), 4),
        "be_min": round(float(np.min(be_cal)), 2),
        "be_max": round(float(np.max(be_cal)), 2),
        "calib_offset": round(blk.calib_offset, 4),
        "photon_energy": blk.photon_energy,
        "has_transmission": blk.transmission_col is not None,
        "vars": [v[0] for v in blk.vars],
        "is_corrected": is_corrected,
    }


def _get_block(source: str, idx: int) -> VamasBlock:
    ds: Optional[VamasDataset] = STATE["main_dataset"] if source == "main" else STATE["ref_dataset"]  # type: ignore
    if ds is None:
        raise HTTPException(status_code=404, detail=f"No {source} dataset loaded.")
    if idx < 0 or idx >= len(ds.blocks):
        raise HTTPException(status_code=404, detail=f"Block index {idx} out of range.")
    return ds.blocks[idx]


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    html_path = FRONTEND_DIR / "index.html"
    if not html_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/api/state")
def get_state() -> dict:
    main_ds: Optional[VamasDataset] = STATE["main_dataset"]  # type: ignore
    ref_ds: Optional[VamasDataset] = STATE["ref_dataset"]    # type: ignore
    corrected: Dict[int, CorrectionResult] = STATE["corrected_blocks"]  # type: ignore

    return {
        "demo_available": SAMPLE_VMS.exists(),
        "main": None if main_ds is None else {
            "filename": main_ds.filename,
            "transmission_comments": main_ds.transmission_comments,
            "blocks": [_block_summary(b, i, "main", i in corrected) for i, b in enumerate(main_ds.blocks)],
        },
        "reference": None if ref_ds is None else {
            "filename": ref_ds.filename,
            "transmission_comments": ref_ds.transmission_comments,
            "blocks": [_block_summary(b, i, "reference", False) for i, b in enumerate(ref_ds.blocks)],
        },
    }


@app.post("/api/load-demo")
def load_demo() -> dict:
    if not SAMPLE_VMS.exists():
        raise HTTPException(status_code=404, detail="Demo VAMAS file not found.")
    text = SAMPLE_VMS.read_text(encoding="utf-8", errors="replace")
    ds = parse_vamas_text(text, filename=SAMPLE_VMS.name)
    STATE["main_dataset"] = ds
    STATE["corrected_blocks"] = {}
    return get_state()


@app.post("/api/upload")
async def upload_main(file: UploadFile = File(...)) -> dict:
    raw = await file.read()
    text = raw.decode("utf-8", errors="replace")
    try:
        ds = parse_vamas_text(text, filename=file.filename or "uploaded.vms")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse VAMAS file: {exc}") from exc
    STATE["main_dataset"] = ds
    STATE["corrected_blocks"] = {}
    return get_state()


@app.post("/api/upload-reference")
async def upload_reference(file: UploadFile = File(...)) -> dict:
    raw = await file.read()
    text = raw.decode("utf-8", errors="replace")
    try:
        ds = parse_vamas_text(text, filename=file.filename or "reference.vms")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse reference VAMAS file: {exc}") from exc
    STATE["ref_dataset"] = ds
    return get_state()


@app.get("/api/block/{source}/{idx}")
def get_block_data(source: str, idx: int, use_calibrated_be: bool = True) -> dict:
    blk = _get_block(source, idx)
    be = blk.binding_energy_calibrated if use_calibrated_be else blk.binding_energy_raw
    tx = blk.transmission
    corrected: Dict[int, CorrectionResult] = STATE["corrected_blocks"]  # type: ignore
    corr_res = corrected.get(idx) if source == "main" else None

    return {
        "summary": _block_summary(blk, idx, source, corr_res is not None),
        "be": be.tolist(),
        "be_raw": blk.binding_energy_raw.tolist(),
        "ke": blk.kinetic_energy.tolist(),
        "counts": blk.counts.tolist(),
        "transmission": None if tx is None else tx.tolist(),
        "corrected": None if corr_res is None else {
            "counts": corr_res.corrected_counts.tolist(),
            "reconstructed": corr_res.reconstructed_counts.tolist(),
            "residual": corr_res.residual.tolist(),
            "r2_reconstruction": corr_res.r2_reconstruction,
            "area_ratio": corr_res.area_ratio,
            "deltas_used": corr_res.deltas_used,
            "weights_used": corr_res.weights_used,
            "method": corr_res.method,
            "gh_cutoff_nc_used": corr_res.gh_cutoff_nc_used,
            "auto_cutoff_nc": corr_res.auto_cutoff_nc,
        },
    }


@app.get("/api/fourier-diagnostics/{source}/{idx}")
def get_fourier_diagnostics(
    source: str,
    idx: int,
    use_calibrated_be: bool = True,
    gh_order: int = 4,
    active_cutoff_nc: Optional[float] = None,
) -> dict:
    blk = _get_block(source, idx)
    be = blk.binding_energy_calibrated if use_calibrated_be else blk.binding_energy_raw
    diag = analyze_reciprocal_space(
        be=be,
        counts=blk.counts,
        gh_order=gh_order,
        active_cutoff_nc=active_cutoff_nc,
    )
    return {
        "freq_indices": diag.freq_indices,
        "log_magnitudes": diag.log_magnitudes,
        "auto_cutoff_nc": diag.auto_cutoff_nc,
        "auto_n_gh": diag.auto_n_gh,
        "active_cutoff_nc": diag.active_cutoff_nc,
        "active_n_gh": diag.active_n_gh,
        "gh_order": diag.gh_order,
        "signal_line_intercept": diag.signal_line_intercept,
        "signal_line_slope": diag.signal_line_slope,
        "noise_floor_log": diag.noise_floor_log,
        "transfer_function": diag.transfer_function,
        "sweep_be": diag.sweep_be,
        "sweep_cutoffs_nc": diag.sweep_cutoffs_nc,
        "binary_residual_map": diag.binary_residual_map,
        "weighted_residual_map": diag.weighted_residual_map,
    }


class EstimateKernelRequest(BaseModel):
    ref_source: str = "main"
    ref_index: int
    target_index: int
    kernel_mode: str = "two_component"  # "two_component" | "continuous"
    shift_min: float = -4.5
    shift_max: float = 4.5
    use_calibrated_be: bool = True


@app.post("/api/estimate-kernel")
def api_estimate_kernel(req: EstimateKernelRequest) -> dict:
    ref_blk = _get_block(req.ref_source, req.ref_index)
    tgt_blk = _get_block("main", req.target_index)

    ref_be = ref_blk.binding_energy_calibrated if req.use_calibrated_be else ref_blk.binding_energy_raw
    tgt_be = tgt_blk.binding_energy_calibrated if req.use_calibrated_be else tgt_blk.binding_energy_raw

    if req.kernel_mode == "continuous":
        est = estimate_continuous_kernel(
            ref_be,
            ref_blk.counts,
            tgt_be,
            tgt_blk.counts,
            shift_min=req.shift_min,
            shift_max=req.shift_max,
        )
    else:
        est = estimate_two_component_kernel(
            ref_be,
            ref_blk.counts,
            tgt_be,
            tgt_blk.counts,
            shift_min=req.shift_min,
            shift_max=req.shift_max,
        )

    return {
        "mode": est.mode,
        "deltas": est.deltas,
        "weights": est.weights,
        "primary_shift": est.primary_shift,
        "charged_shift": est.charged_shift,
        "charged_fraction": est.charged_fraction,
        "r2": est.r2,
        "rmse": est.rmse,
        "reconstructed_be": est.reconstructed_be,
        "reconstructed_counts": est.reconstructed_counts,
    }


class ApplyCorrectionRequest(BaseModel):
    target_indices: List[int]
    deltas: List[float]
    weights: List[float]
    method: str = "gauss_hermite_fourier"  # "gauss_hermite_fourier" | "tikhonov_nnls" | "richardson_lucy" | "shift_subtract"
    reg_lambda: float = 0.05
    rl_iterations: int = 25
    gh_cutoff_nc: Optional[float] = None  # None or <= 0 means Auto (Two-Line)
    gh_order: int = 4
    wiener_eps: float = 1e-4
    use_calibrated_be: bool = True
    per_region_fraction: bool = False
    ref_source: str = "main"
    ref_sample_id: Optional[str] = None
    primary_shift: float = 0.0
    charged_shift: float = -1.8


@app.post("/api/apply-correction")
def api_apply_correction(req: ApplyCorrectionRequest) -> dict:
    main_ds: Optional[VamasDataset] = STATE["main_dataset"]  # type: ignore
    ref_ds: Optional[VamasDataset] = STATE["ref_dataset"] if req.ref_source == "reference" else main_ds  # type: ignore
    if main_ds is None:
        raise HTTPException(status_code=404, detail="No main dataset loaded.")

    corrected_map: Dict[int, CorrectionResult] = STATE["corrected_blocks"]  # type: ignore
    summaries = []

    for idx in req.target_indices:
        blk = _get_block("main", idx)
        be = blk.binding_energy_calibrated if req.use_calibrated_be else blk.binding_energy_raw
        deltas_use = list(req.deltas)
        weights_use = list(req.weights)

        if req.per_region_fraction and ref_ds is not None:
            match = None
            for rb in ref_ds.blocks:
                if rb.block_id == blk.block_id and (req.ref_sample_id is None or rb.sample_id == req.ref_sample_id):
                    match = rb
                    break
            if match is not None:
                r_be = match.binding_energy_calibrated if req.use_calibrated_be else match.binding_energy_raw
                deltas_use, weights_use = fit_fraction_for_locked_shift(
                    r_be, match.counts, be, blk.counts, req.primary_shift, req.charged_shift
                )

        res = correct_spectrum(
            be=be,
            counts=blk.counts,
            deltas=deltas_use,
            weights=weights_use,
            method=req.method,
            reg_lambda=req.reg_lambda,
            rl_iterations=req.rl_iterations,
            gh_cutoff_nc=req.gh_cutoff_nc,
            gh_order=req.gh_order,
            wiener_eps=req.wiener_eps,
        )
        corrected_map[idx] = res
        summaries.append({
            "index": idx,
            "block_id": blk.block_id,
            "sample_id": blk.sample_id,
            "r2_reconstruction": res.r2_reconstruction,
            "area_ratio": res.area_ratio,
            "deltas_used": res.deltas_used,
            "weights_used": res.weights_used,
            "gh_cutoff_nc_used": res.gh_cutoff_nc_used,
            "auto_cutoff_nc": res.auto_cutoff_nc,
        })

    return {"applied": summaries, "state": get_state()}


@app.post("/api/clear-corrections")
def api_clear_corrections() -> dict:
    STATE["corrected_blocks"] = {}
    return get_state()


@app.get("/api/export/vamas")
def export_vamas() -> Response:
    main_ds: Optional[VamasDataset] = STATE["main_dataset"]  # type: ignore
    if main_ds is None:
        raise HTTPException(status_code=404, detail="No main dataset loaded.")
    corrected_map: Dict[int, CorrectionResult] = STATE["corrected_blocks"]  # type: ignore

    new_blocks: List[VamasBlock] = []
    for idx, blk in enumerate(main_ds.blocks):
        if idx in corrected_map:
            res = corrected_map[idx]
            extra = f" nc={res.gh_cutoff_nc_used}" if res.gh_cutoff_nc_used is not None else ""
            note = (
                f"DiffChargeCorr method={res.method}{extra} "
                f"deltas={res.deltas_used} weights={[round(w, 4) for w in res.weights_used]}"
            )
            new_blocks.append(blk.with_updated_counts(res.corrected_counts, note=note))
        else:
            new_blocks.append(blk)

    out_ds = VamasDataset(
        format_id=main_ds.format_id,
        institute_id=main_ds.institute_id,
        instrument_model_id=main_ds.instrument_model_id,
        operator_id=main_ds.operator_id,
        experiment_id=main_ds.experiment_id,
        comments=list(main_ds.comments),
        exp_mode=main_ds.exp_mode,
        scan_mode=main_ds.scan_mode,
        num_spectral_regions=main_ds.num_spectral_regions,
        exp_vars=list(main_ds.exp_vars),
        exp_mode_params=list(main_ds.exp_mode_params),
        blocks=new_blocks,
        filename=main_ds.filename,
    )
    stem = Path(main_ds.filename).stem
    out_name = f"{stem}_decharged.vms"
    return Response(
        content=out_ds.to_vamas_text(),
        media_type="text/plain; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{out_name}"'},
    )


@app.get("/api/export/csv/{idx}")
def export_csv(idx: int) -> Response:
    blk = _get_block("main", idx)
    corrected_map: Dict[int, CorrectionResult] = STATE["corrected_blocks"]  # type: ignore
    corr_counts = corrected_map[idx].corrected_counts if idx in corrected_map else None
    csv_text = block_to_csv(blk, corrected_counts=corr_counts, include_metadata_header=True)
    safe_sample = blk.sample_id.replace(" ", "_")
    safe_region = blk.block_id.replace(" ", "_")
    out_name = f"{safe_sample}_{safe_region}.csv"
    return Response(
        content=csv_text,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{out_name}"'},
    )
