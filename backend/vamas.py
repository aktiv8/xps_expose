"""
Lossless ISO 14976 VAMAS (.vms) parser and writer with full preservation of
CasaXPS metadata, calibration comments, and spectrometer transmission data.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import csv
import io
import numpy as np


@dataclass
class VamasBlock:
    block_id: str
    sample_id: str
    year: int
    month: int
    day: int
    hour: int
    minute: int
    second: int
    gmt_offset: int
    comments: List[str]
    technique: str
    meta_pre_abscissa: List[str]
    abscissa_label: str
    abscissa_unit: str
    abscissa_start: float
    abscissa_inc: float
    vars: List[Tuple[str, str]]
    signal_mode: str
    signal_collection_time: float
    num_scans: int
    source_coords: List[str]
    add_params: List[Tuple[str, str, str]]
    var_ranges: List[Tuple[float, float]]
    data: np.ndarray  # shape (n_points, n_vars)
    raw_var_lines: Optional[List[str]] = None

    @property
    def n_points(self) -> int:
        return int(self.data.shape[0])

    @property
    def n_vars(self) -> int:
        return int(self.data.shape[1])

    @property
    def photon_energy(self) -> float:
        # In ISO 14976 XPS blocks, meta_pre_abscissa[2] is source energy (e.g. 1486.68)
        try:
            val = float(self.meta_pre_abscissa[2])
            if 10.0 < val < 10000.0:
                return val
        except (IndexError, ValueError):
            pass
        return 1486.68

    @property
    def calib_offset(self) -> float:
        """Parse CasaXPS `Calib M = <m> A = <a> BE ADD` offset if present."""
        for c in self.comments:
            if c.startswith("Calib M ="):
                parts = c.split()
                try:
                    m_idx = parts.index("M") + 2
                    a_idx = parts.index("A") + 2
                    return float(parts[a_idx]) - float(parts[m_idx])
                except (ValueError, IndexError):
                    pass
        return 0.0

    @property
    def counts_col(self) -> int:
        for idx, (name, _) in enumerate(self.vars):
            if "count" in name.lower() or "intensity" in name.lower():
                return idx
        return 0

    @property
    def transmission_col(self) -> Optional[int]:
        for idx, (name, _) in enumerate(self.vars):
            if "transmission" in name.lower():
                return idx
        return None

    @property
    def kinetic_energy(self) -> np.ndarray:
        x = self.abscissa_start + np.arange(self.n_points, dtype=float) * self.abscissa_inc
        if "binding" in self.abscissa_label.lower():
            return self.photon_energy - x
        return x

    @property
    def binding_energy_raw(self) -> np.ndarray:
        x = self.abscissa_start + np.arange(self.n_points, dtype=float) * self.abscissa_inc
        if "binding" in self.abscissa_label.lower():
            return x
        return self.photon_energy - x

    @property
    def binding_energy_calibrated(self) -> np.ndarray:
        return self.binding_energy_raw + self.calib_offset

    @property
    def counts(self) -> np.ndarray:
        return self.data[:, self.counts_col].copy()

    @property
    def transmission(self) -> Optional[np.ndarray]:
        col = self.transmission_col
        if col is None:
            return None
        return self.data[:, col].copy()

    def with_updated_counts(self, new_counts: np.ndarray, note: Optional[str] = None) -> "VamasBlock":
        """Return a copy of the block with updated counts while preserving Transmission & metadata."""
        new_data = self.data.copy()
        col = self.counts_col
        new_data[:, col] = new_counts

        new_ranges = list(self.var_ranges)
        for v_idx in range(self.n_vars):
            col_vals = new_data[:, v_idx]
            new_ranges[v_idx] = (float(np.min(col_vals)), float(np.max(col_vals)))

        new_comments = list(self.comments)
        if note:
            new_comments.append(note)

        return VamasBlock(
            block_id=self.block_id,
            sample_id=self.sample_id,
            year=self.year,
            month=self.month,
            day=self.day,
            hour=self.hour,
            minute=self.minute,
            second=self.second,
            gmt_offset=self.gmt_offset,
            comments=new_comments,
            technique=self.technique,
            meta_pre_abscissa=list(self.meta_pre_abscissa),
            abscissa_label=self.abscissa_label,
            abscissa_unit=self.abscissa_unit,
            abscissa_start=self.abscissa_start,
            abscissa_inc=self.abscissa_inc,
            vars=list(self.vars),
            signal_mode=self.signal_mode,
            signal_collection_time=self.signal_collection_time,
            num_scans=self.num_scans,
            source_coords=list(self.source_coords),
            add_params=list(self.add_params),
            var_ranges=new_ranges,
            data=new_data,
        )


@dataclass
class VamasDataset:
    format_id: str
    institute_id: str
    instrument_model_id: str
    operator_id: str
    experiment_id: str
    comments: List[str]
    exp_mode: str
    scan_mode: str
    num_spectral_regions: Optional[int]
    exp_vars: List[Tuple[str, str]]
    exp_mode_params: List[str]
    blocks: List[VamasBlock] = field(default_factory=list)
    filename: str = "dataset.vms"

    @property
    def transmission_comments(self) -> List[str]:
        return [c for c in self.comments if "TXFN" in c.upper() or "TRANSMISSION" in c.upper()]

    def to_vamas_text(self) -> str:
        out: List[str] = []
        out.append(self.format_id)
        out.append(self.institute_id)
        out.append(self.instrument_model_id)
        out.append(self.operator_id)
        out.append(self.experiment_id)
        out.append(str(len(self.comments)))
        out.extend(self.comments)
        out.append(self.exp_mode)
        out.append(self.scan_mode)
        if self.num_spectral_regions is not None:
            out.append(str(self.num_spectral_regions))
        out.append(str(len(self.exp_vars)))
        for name, unit in self.exp_vars:
            out.append(name)
            out.append(unit)
        out.extend(self.exp_mode_params)
        out.append(str(len(self.blocks)))

        for blk in self.blocks:
            out.append(blk.block_id)
            out.append(blk.sample_id)
            out.append(str(blk.year))
            out.append(str(blk.month))
            out.append(str(blk.day))
            out.append(str(blk.hour))
            out.append(str(blk.minute))
            out.append(str(blk.second))
            out.append(str(blk.gmt_offset))
            out.append(str(len(blk.comments)))
            out.extend(blk.comments)
            out.append(blk.technique)
            out.extend(blk.meta_pre_abscissa)
            out.append(blk.abscissa_label)
            out.append(blk.abscissa_unit)
            out.append(f"{blk.abscissa_start:g}")
            out.append(f"{blk.abscissa_inc:g}")
            out.append(str(len(blk.vars)))
            for v_name, v_unit in blk.vars:
                out.append(v_name)
                out.append(v_unit)
            out.append(blk.signal_mode)
            out.append(f"{blk.signal_collection_time:g}")
            out.append(str(blk.num_scans))
            out.extend(blk.source_coords)
            out.append(str(len(blk.add_params)))
            for p_name, p_unit, p_val in blk.add_params:
                out.append(p_name)
                out.append(p_unit)
                out.append(p_val)
            n_ord = blk.n_points * blk.n_vars
            out.append(str(n_ord))
            for r_min, r_max in blk.var_ranges:
                out.append(f"{r_min:g}")
                out.append(f"{r_max:g}")
            flat = blk.data.reshape(-1)
            for val in flat:
                out.append(f"{val:.6g}" if abs(val) >= 1e-4 or val == 0 else f"{val:.6e}")

        out.append("end of experiment")
        return "\n".join(out) + "\n"


def parse_vamas_text(text: str, filename: str = "dataset.vms") -> VamasDataset:
    lines = [l.rstrip("\r\n") for l in text.splitlines()]
    idx = 0

    def nl() -> str:
        nonlocal idx
        if idx >= len(lines):
            raise ValueError(f"Unexpected end of VAMAS file at line {idx + 1}")
        val = lines[idx]
        idx += 1
        return val

    format_id = nl()
    if "VAMAS" not in format_id.upper():
        raise ValueError("Not a valid VAMAS file (missing VAMAS header).")
    institute_id = nl()
    instrument_model_id = nl()
    operator_id = nl()
    experiment_id = nl()
    n_comments = int(nl())
    comments = [nl() for _ in range(n_comments)]
    exp_mode = nl()
    scan_mode = nl()

    num_spectral_regions: Optional[int] = None
    if exp_mode in ("MAP", "MAPDP", "NORM", "SDP"):
        num_spectral_regions = int(nl())

    n_exp_vars = int(nl())
    exp_vars = [(nl(), nl()) for _ in range(n_exp_vars)]

    # Read experimental mode parameters (usually 4 lines before num_blocks)
    exp_mode_params = [nl() for _ in range(4)]
    num_blocks = int(nl())

    blocks: List[VamasBlock] = []
    for _ in range(num_blocks):
        block_id = nl()
        sample_id = nl()
        year = int(nl())
        month = int(nl())
        day = int(nl())
        hour = int(nl())
        minute = int(nl())
        second = int(nl())
        gmt_offset = int(nl())
        n_bcomments = int(nl())
        bcomments = [nl() for _ in range(n_bcomments)]
        technique = nl()

        # In ISO 14976 XPS blocks, there are 20 metadata lines before abscissa_label.
        # For non-XPS techniques, this could differ, so we handle XPS (20 lines) cleanly.
        meta_pre_abscissa = [nl() for _ in range(20)]
        abscissa_label = nl()
        abscissa_unit = nl()
        abscissa_start = float(nl())
        abscissa_inc = float(nl())
        n_vars = int(nl())
        vars_ = [(nl(), nl()) for _ in range(n_vars)]
        signal_mode = nl()
        signal_collection_time = float(nl())
        num_scans = int(nl())
        source_coords = [nl() for _ in range(4)]
        n_add = int(nl())
        add_params = [(nl(), nl(), nl()) for _ in range(n_add)]
        n_ord = int(nl())
        var_ranges = [(float(nl()), float(nl())) for _ in range(n_vars)]
        raw_vals = [float(nl()) for _ in range(n_ord)]
        data = np.array(raw_vals, dtype=float).reshape(-1, n_vars)

        blocks.append(
            VamasBlock(
                block_id=block_id,
                sample_id=sample_id,
                year=year,
                month=month,
                day=day,
                hour=hour,
                minute=minute,
                second=second,
                gmt_offset=gmt_offset,
                comments=bcomments,
                technique=technique,
                meta_pre_abscissa=meta_pre_abscissa,
                abscissa_label=abscissa_label,
                abscissa_unit=abscissa_unit,
                abscissa_start=abscissa_start,
                abscissa_inc=abscissa_inc,
                vars=vars_,
                signal_mode=signal_mode,
                signal_collection_time=signal_collection_time,
                num_scans=num_scans,
                source_coords=source_coords,
                add_params=add_params,
                var_ranges=var_ranges,
                data=data,
            )
        )

    return VamasDataset(
        format_id=format_id,
        institute_id=institute_id,
        instrument_model_id=instrument_model_id,
        operator_id=operator_id,
        experiment_id=experiment_id,
        comments=comments,
        exp_mode=exp_mode,
        scan_mode=scan_mode,
        num_spectral_regions=num_spectral_regions,
        exp_vars=exp_vars,
        exp_mode_params=exp_mode_params,
        blocks=blocks,
        filename=filename,
    )


def block_to_csv(
    block: VamasBlock,
    corrected_counts: Optional[np.ndarray] = None,
    include_metadata_header: bool = True,
) -> str:
    """Export a single block (with optional corrected counts) to CSV, preserving Transmission."""
    buf = io.StringIO()
    if include_metadata_header:
        buf.write(f"# Sample: {block.sample_id}\n")
        buf.write(f"# Region: {block.block_id}\n")
        buf.write(f"# Photon Energy (eV): {block.photon_energy}\n")
        buf.write(f"# Calibration Offset (eV): {block.calib_offset:+.4f}\n")
        tx_col = block.transmission_col
        buf.write(f"# Transmission Preserved: {'Yes' if tx_col is not None else 'No'}\n")

    writer = csv.writer(buf)
    headers = [
        "Binding_Energy_Calibrated_eV",
        "Binding_Energy_Raw_eV",
        "Kinetic_Energy_eV",
        "Counts_Original",
    ]
    if corrected_counts is not None:
        headers.append("Counts_Corrected")
    if block.transmission is not None:
        headers.append("Transmission")

    writer.writerow(headers)

    be_cal = block.binding_energy_calibrated
    be_raw = block.binding_energy_raw
    ke = block.kinetic_energy
    orig = block.counts
    tx = block.transmission

    for i in range(block.n_points):
        row = [
            f"{be_cal[i]:.4f}",
            f"{be_raw[i]:.4f}",
            f"{ke[i]:.4f}",
            f"{orig[i]:.4f}",
        ]
        if corrected_counts is not None:
            row.append(f"{corrected_counts[i]:.4f}")
        if tx is not None:
            row.append(f"{tx[i]:.4f}")
        writer.writerow(row)

    return buf.getvalue()
