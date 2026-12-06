"""Standalone zero-dependency unit tests for gpu-carfax-lite."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import gpu_carfax_lite as gcfx

ROOT = Path(__file__).resolve().parent
MINT_EXAMPLE = ROOT / "examples" / "hgx_h100_mint_a_plus.json"
LEMON_EXAMPLE = ROOT / "examples" / "hgx_h100_lemon_fail.json"


class GpuCarfaxLiteTests(unittest.TestCase):
    def _load_mint(self) -> dict:
        return json.loads(MINT_EXAMPLE.read_text(encoding="utf-8"))

    def test_standalone_stdlib_only(self) -> None:
        src = (ROOT / "gpu_carfax_lite.py").read_text(encoding="utf-8")
        self.assertNotIn("sovereign" + "_core", src)
        self.assertNotIn("/" + "Users/", src)

    def test_mint_example_grades_a_plus_and_exits_zero(self) -> None:
        snap = self._load_mint()
        res = gcfx.grade_node_snapshot(snap)
        self.assertEqual(res["grade"], "A+")
        self.assertEqual(res["escrow_action"], "RELEASE")
        self.assertFalse(res["escrow_hold"])
        self.assertEqual(res["exit_code"], 0)
        self.assertEqual(res["summary"]["valuation_multiplier"], 1.0)
        self.assertEqual(res["summary"]["escrow_risk_exposure_usd"], 0.0)

        proc = subprocess.run(
            [sys.executable, str(ROOT / "gpu_carfax_lite.py"), "--input", str(MINT_EXAMPLE), "--format", "json"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        parsed = json.loads(proc.stdout)
        self.assertEqual(parsed["grade"], "A+")
        self.assertEqual(parsed["escrow_action"], "RELEASE")

    def test_lemon_example_grades_fail_and_exits_two(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(ROOT / "gpu_carfax_lite.py"), "--input", str(LEMON_EXAMPLE), "--format", "json"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 2, proc.stderr)
        parsed = json.loads(proc.stdout)
        self.assertEqual(parsed["grade"], "FAIL")
        self.assertEqual(parsed["escrow_action"], "REJECT")
        self.assertTrue(parsed["escrow_hold"])
        self.assertTrue(parsed["summary"]["any_remapping_failure"])
        self.assertTrue(parsed["summary"]["any_remapping_pending"])
        self.assertGreater(parsed["summary"]["ecc_fault_count"], 0)
        self.assertGreater(parsed["summary"]["thermal_outlier_count"], 0)
        self.assertGreater(parsed["summary"]["nvlink_degraded_count"], 0)
        self.assertGreater(parsed["summary"]["pcie_degraded_count"], 0)

        md_proc = subprocess.run(
            [sys.executable, str(ROOT / "gpu_carfax_lite.py"), "--input", str(LEMON_EXAMPLE), "--format", "md"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(md_proc.returncode, 2)
        self.assertIn("HBM_REMAPPING_FAILURE_OCCURRED", md_proc.stdout)
        self.assertIn("THERMAL_RTH_SEVERE_OUTLIER", md_proc.stdout)
        self.assertIn("NVLINK_SEVERE_DEGRADATION", md_proc.stdout)
        self.assertIn("PCIE_LINK_SEVERE_DEGRADATION", md_proc.stdout)

    def test_minor_wear_grade_a_releases_escrow(self) -> None:
        snap = self._load_mint()
        snap["gpus"][0]["remapped_rows"]["corr_rows"] = 12
        snap["gpus"][1]["nvlink_bw_gbps"] = 810.0  # 90% of 900 GB/s -> Grade A
        res = gcfx.grade_node_snapshot(snap)
        self.assertEqual(res["grade"], "A")
        self.assertEqual(res["escrow_action"], "RELEASE")
        self.assertEqual(res["exit_code"], 0)
        self.assertEqual(res["summary"]["valuation_multiplier"], 0.95)

    def test_grade_b_thermal_rth_outlier_holds_escrow_exit_two(self) -> None:
        snap = self._load_mint()
        # Peer median R_th ~= 0.0600 K/W -> +15% => 0.0690 K/W => T = 25 + 700*0.069 = 73.3 C
        snap["gpus"][3]["t_steady_c"] = 73.3
        res = gcfx.grade_node_snapshot(snap)
        self.assertEqual(res["grade"], "B")
        self.assertEqual(res["escrow_action"], "HOLD")
        self.assertEqual(res["exit_code"], 2)
        self.assertEqual(res["summary"]["thermal_outlier_count"], 1)
        self.assertTrue(any("THERMAL_RTH_OUTLIER" in f for f in res["gpus"][3]["findings"]))

    def test_grade_b_and_c_nvlink_and_pcie_degradation_hold_exit_two(self) -> None:
        # NVLink degraded to 78% -> Grade B HOLD (exit 2)
        snap_b = self._load_mint()
        snap_b["gpus"][2]["nvlink_bw_gbps"] = 700.0
        res_b = gcfx.grade_node_snapshot(snap_b)
        self.assertEqual(res_b["grade"], "B")
        self.assertEqual(res_b["exit_code"], 2)

        # PCIe width degraded Gen5 x8 (instead of x16) -> Grade C HOLD (exit 2)
        snap_c = self._load_mint()
        snap_c["gpus"][5]["pcie"] = {"gen_current": 5, "gen_max": 5, "width_current": 8, "width_max": 16}
        res_c = gcfx.grade_node_snapshot(snap_c)
        self.assertEqual(res_c["grade"], "C")
        self.assertEqual(res_c["escrow_action"], "HOLD")
        self.assertEqual(res_c["exit_code"], 2)
        self.assertEqual(res_c["summary"]["pcie_degraded_count"], 1)
        self.assertEqual(res_c["summary"]["valuation_multiplier"], 0.60)

    def test_uncorrectable_ecc_and_hbm_bank_exhaustion_fail_closed(self) -> None:
        # Single SRAM uncorrectable ECC error => hard FAIL + exit 2
        snap_ecc = self._load_mint()
        snap_ecc["gpus"][4]["ecc_errors"]["sram_uncorrectable"] = 1
        res_ecc = gcfx.grade_node_snapshot(snap_ecc)
        self.assertEqual(res_ecc["grade"], "FAIL")
        self.assertEqual(res_ecc["exit_code"], 2)
        self.assertIn("SRAM_ECC_UNCORRECTED(1)", res_ecc["gpus"][4]["findings"])

        # HBM unc_rows == 4 => hard FAIL + exit 2
        snap_unc = self._load_mint()
        snap_unc["gpus"][6]["remapped_rows"]["unc_rows"] = 4
        res_unc = gcfx.grade_node_snapshot(snap_unc)
        self.assertEqual(res_unc["grade"], "FAIL")
        self.assertEqual(res_unc["exit_code"], 2)
        self.assertIn("HBM_UNC_ROWS_CRITICAL(4)", res_unc["gpus"][6]["findings"])

        # Explicit spdm_verified: false => hard FAIL + exit 2
        snap_spdm = self._load_mint()
        snap_spdm["gpus"][0]["spdm_verified"] = False
        res_spdm = gcfx.grade_node_snapshot(snap_spdm)
        self.assertEqual(res_spdm["grade"], "FAIL")
        self.assertEqual(res_spdm["exit_code"], 2)
        self.assertIn("SPDM_ATTESTATION_FAILED", res_spdm["gpus"][0]["findings"])

    def test_a100_sku_baseline_resolution_and_out_file(self) -> None:
        snap = copy.deepcopy(self._load_mint())
        for g in snap["gpus"]:
            g["model"] = "NVIDIA A100-SXM4-80GB"
            g["p_avg_w"] = 400.0
            g["t_steady_c"] = 57.0
            g["nvlink_bw_gbps"] = 590.0
            g["nvlink_active_links"] = 12
            g["nvlink_expected_links"] = 12
            g["pcie"] = {"gen_current": 4, "gen_max": 4, "width_current": 16, "width_max": 16}

        with tempfile.TemporaryDirectory() as td:
            in_path = Path(td) / "a100.json"
            out_path = Path(td) / "report.md"
            in_path.write_text(json.dumps(snap), encoding="utf-8")
            rc = gcfx.main(["--input", str(in_path), "--format", "md", "--out", str(out_path)])
            self.assertEqual(rc, 0)
            report = out_path.read_text(encoding="utf-8")
            self.assertIn("A100-SXM4", report)
            self.assertIn("[A+]", report)

    def test_invalid_input_returns_exit_three(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "bad.json"
            bad.write_text("{not valid json", encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, str(ROOT / "gpu_carfax_lite.py"), "--input", str(bad), "--format", "json"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 3)

    def test_browser_demo_html_is_self_contained(self) -> None:
        html_path = ROOT / "docs" / "index.html"
        self.assertTrue(html_path.exists())
        text = html_path.read_text(encoding="utf-8")
        self.assertIn("gpu-carfax-lite", text)
        self.assertIn("HBM_REMAPPING_FAILURE_OCCURRED", text)
        self.assertIn("github.com/pjrpjr/gpu-carfax-lite/issues", text)
        self.assertNotIn("https://cdn.", text)
        self.assertNotIn("/" + "Users/", text)


if __name__ == "__main__":
    unittest.main()
