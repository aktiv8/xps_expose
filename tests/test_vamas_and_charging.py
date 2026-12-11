"""Verification tests for VAMAS lossless round-trip, Transmission preservation, CSV export, Fourier diagnostics, and all four differential charging correction methods."""
from pathlib import Path
import unittest
import numpy as np

from backend.vamas import parse_vamas_text, block_to_csv
from backend.charging import (
    analyze_reciprocal_space,
    correct_spectrum,
    estimate_continuous_kernel,
    estimate_two_component_kernel,
    gauss_hermite_transfer_function,
    gh_half_power_ratio,
)

SAMPLE_VMS = Path(__file__).resolve().parent.parent / "sample_data" / "Dom_Conway_TiO2_Sampels.vms"


class TestVamasAndCharging(unittest.TestCase):
    def test_vamas_round_trip_preserves_transmission(self):
        raw_text = SAMPLE_VMS.read_text(encoding="utf-8", errors="replace")
        ds = parse_vamas_text(raw_text, filename=SAMPLE_VMS.name)
        self.assertEqual(len(ds.blocks), 8)
        self.assertTrue(len(ds.transmission_comments) >= 5)

        out_text = ds.to_vamas_text()
        ds2 = parse_vamas_text(out_text, filename="roundtrip.vms")
        self.assertEqual(len(ds2.blocks), 8)
        self.assertEqual(ds2.transmission_comments, ds.transmission_comments)

        for b1, b2 in zip(ds.blocks, ds2.blocks):
            self.assertEqual(b1.block_id, b2.block_id)
            self.assertEqual(b1.sample_id, b2.sample_id)
            self.assertIsNotNone(b2.transmission)
            np.testing.assert_allclose(b1.transmission, b2.transmission, rtol=1e-5)
            np.testing.assert_allclose(b1.counts, b2.counts, rtol=1e-5)

    def test_gauss_hermite_and_reciprocal_diagnostics(self):
        # Verify Aspnes & Linford 4th-order GH equivalence: n_c = 7 <-> n_GH ≈ 3.24 (exact root u_{1/2} ≈ 2.1612)
        ratio = gh_half_power_ratio(order_m=4)
        self.assertAlmostEqual(ratio, 2.1612, places=3)
        self.assertAlmostEqual(7.0 / ratio, 3.24, places=2)

        tf = gauss_hermite_transfer_function(np.array([0.0, 0.5, ratio, 10.0]), n_gh=1.0, order_m=4)
        self.assertAlmostEqual(float(tf[0]), 1.0, places=7)
        self.assertGreater(float(tf[1]), 0.9999)  # Maximally flat near n = 0
        self.assertAlmostEqual(float(tf[2]), 0.5, places=6)
        self.assertLess(float(tf[3]), 1e-10)

        ds = parse_vamas_text(SAMPLE_VMS.read_text(encoding="utf-8", errors="replace"))
        chg_ti = [b for b in ds.blocks if b.sample_id == "2NiPd TiO2 Fresh" and b.block_id == "Ti2p Scan"][0]
        chg_c = [b for b in ds.blocks if b.sample_id == "2NiPd TiO2 Fresh" and b.block_id == "C1s Scan"][0]

        diag_ti = analyze_reciprocal_space(chg_ti.binding_energy_calibrated, chg_ti.counts, gh_order=4)
        diag_c = analyze_reciprocal_space(chg_c.binding_energy_calibrated, chg_c.counts, gh_order=4)

        self.assertGreater(diag_ti.auto_cutoff_nc, 15.0)
        self.assertLess(diag_ti.signal_line_slope, 0.0)
        # Higher S/N Ti2p scan should naturally support a higher reciprocal cutoff than noisier C1s scan
        self.assertGreater(diag_ti.auto_cutoff_nc, diag_c.auto_cutoff_nc)
        self.assertEqual(len(diag_ti.binary_residual_map), len(diag_ti.sweep_cutoffs_nc))
        self.assertEqual(len(diag_ti.binary_residual_map[0]), len(diag_ti.sweep_be))

    def test_kernel_estimation_and_all_four_corrections_on_tio2(self):
        ds = parse_vamas_text(SAMPLE_VMS.read_text(encoding="utf-8", errors="replace"))
        ref_ti = [b for b in ds.blocks if b.sample_id == "2AuPd TiO2 Fresh" and b.block_id == "Ti2p Scan"][0]
        chg_ti = [b for b in ds.blocks if b.sample_id == "2NiPd TiO2 Fresh" and b.block_id == "Ti2p Scan"][0]

        k2 = estimate_two_component_kernel(
            ref_ti.binding_energy_calibrated,
            ref_ti.counts,
            chg_ti.binding_energy_calibrated,
            chg_ti.counts,
        )
        self.assertGreater(k2.r2, 0.99)
        self.assertLess(k2.charged_shift, -1.5)
        self.assertGreater(k2.charged_shift, -2.2)

        kc = estimate_continuous_kernel(
            ref_ti.binding_energy_calibrated,
            ref_ti.counts,
            chg_ti.binding_energy_calibrated,
            chg_ti.counts,
        )
        self.assertGreater(kc.r2, 0.995)

        for method in ("gauss_hermite_fourier", "tikhonov_nnls", "richardson_lucy", "shift_subtract"):
            res = correct_spectrum(
                chg_ti.binding_energy_calibrated,
                chg_ti.counts,
                k2.deltas,
                k2.weights,
                method=method,
            )
            self.assertTrue(np.all(res.corrected_counts >= 0))
            self.assertGreater(res.r2_reconstruction, 0.99)
            self.assertAlmostEqual(res.area_ratio, 1.0, delta=0.03)
            if method == "gauss_hermite_fourier":
                self.assertIsNotNone(res.gh_cutoff_nc_used)
                self.assertIsNotNone(res.auto_cutoff_nc)

            updated_blk = chg_ti.with_updated_counts(res.corrected_counts, note="test")
            np.testing.assert_allclose(updated_blk.transmission, chg_ti.transmission)

            csv_str = block_to_csv(chg_ti, corrected_counts=res.corrected_counts)
            self.assertIn("Counts_Corrected", csv_str)
            self.assertIn("Transmission", csv_str)


if __name__ == "__main__":
    unittest.main()
