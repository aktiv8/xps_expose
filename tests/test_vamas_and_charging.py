"""Verification tests for VAMAS lossless round-trip, Transmission preservation, CSV export, and differential charging correction."""
from pathlib import Path
import unittest
import numpy as np

from backend.vamas import parse_vamas_text, block_to_csv
from backend.charging import (
    estimate_two_component_kernel,
    estimate_continuous_kernel,
    correct_spectrum,
)

SAMPLE_VMS = Path(__file__).resolve().parent.parent / "sample_data" / "Dom_Conway_TiO2_Sampels.vms"


class TestVamasAndCharging(unittest.TestCase):
    def test_vamas_round_trip_preserves_transmission(self):
        raw_text = SAMPLE_VMS.read_text(encoding="utf-8", errors="replace")
        ds = parse_vamas_text(raw_text, filename=SAMPLE_VMS.name)
        self.assertEqual(len(ds.blocks), 8)
        self.assertTrue(len(ds.transmission_comments) >= 5)

        # Round-trip write & re-parse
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

    def test_kernel_estimation_and_correction_on_tio2(self):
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

        for method in ("tikhonov_nnls", "richardson_lucy", "shift_subtract"):
            res = correct_spectrum(
                chg_ti.binding_energy_calibrated,
                chg_ti.counts,
                k2.deltas,
                k2.weights,
                method=method,
            )
            self.assertTrue(np.all(res.corrected_counts >= 0))
            self.assertGreater(res.r2_reconstruction, 0.99)

            # Verify VAMAS update preserves Transmission
            updated_blk = chg_ti.with_updated_counts(res.corrected_counts, note="test")
            np.testing.assert_allclose(updated_blk.transmission, chg_ti.transmission)

            # Verify CSV includes Transmission and Counts_Corrected
            csv_str = block_to_csv(chg_ti, corrected_counts=res.corrected_counts)
            self.assertIn("Counts_Corrected", csv_str)
            self.assertIn("Transmission", csv_str)


if __name__ == "__main__":
    unittest.main()
