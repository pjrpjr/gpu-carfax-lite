#!/usr/bin/env python3
"""gpu-carfax-lite — Secondary-Market H100/A100/H200 Escrow Grader & Lemon Detector.

100% standalone, zero-dependency Python 3 standard-library CLI (MIT License).
Grades NVIDIA `nvidia-smi` / DCGM telemetry JSON snapshots into A+ / A / B / C / FAIL
with fail-closed exit code 2 on HBM remapped-row bank exhaustion, uncorrectable ECC,
NVLink degraded lanes, thermal resistance (R_th) outliers, or PCIe link degradation.

Usage:
  python3 gpu_carfax_lite.py --input examples/hgx_h100_mint_a_plus.json
  python3 gpu_carfax_lite.py --input examples/hgx_h100_lemon_fail.json --format json
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path
import re
import statistics
import sys
from typing import Any, Mapping, Sequence

__version__ = "1.0.0"

# ---------------------------------------------------------------------------
# Hardware Physics & Forensic Grading Thresholds
# ---------------------------------------------------------------------------

GRADE_ORDER: dict[str, int] = {"A+": 0, "A": 1, "B": 2, "C": 3, "FAIL": 4}

# Nominal bidirectional aggregate NVLink bandwidth (GB/s), per-link BW, TDP (W),
# and expected PCIe host link (Gen, lane width) per NVIDIA datacenter SKU class.
GPU_MODEL_BASELINES: dict[str, dict[str, float]] = {
    "H200-SXM": {
        "nvlink_gbps": 900.0,
        "per_link_gbps": 50.0,
        "nvlink_links": 18.0,
        "tdp_w": 700.0,
        "pcie_gen": 5.0,
        "pcie_width": 16.0,
    },
    "H100-SXM5": {
        "nvlink_gbps": 900.0,
        "per_link_gbps": 50.0,
        "nvlink_links": 18.0,
        "tdp_w": 700.0,
        "pcie_gen": 5.0,
        "pcie_width": 16.0,
    },
    "H100-NVL": {
        "nvlink_gbps": 600.0,
        "per_link_gbps": 50.0,
        "nvlink_links": 12.0,
        "tdp_w": 400.0,
        "pcie_gen": 5.0,
        "pcie_width": 16.0,
    },
    "H100-PCIE": {
        "nvlink_gbps": 600.0,
        "per_link_gbps": 50.0,
        "nvlink_links": 12.0,
        "tdp_w": 350.0,
        "pcie_gen": 5.0,
        "pcie_width": 16.0,
    },
    "A100-SXM4": {
        "nvlink_gbps": 600.0,
        "per_link_gbps": 50.0,
        "nvlink_links": 12.0,
        "tdp_w": 400.0,
        "pcie_gen": 4.0,
        "pcie_width": 16.0,
    },
    "A100-PCIE": {
        "nvlink_gbps": 600.0,
        "per_link_gbps": 50.0,
        "nvlink_links": 12.0,
        "tdp_w": 300.0,
        "pcie_gen": 4.0,
        "pcie_width": 16.0,
    },
}

DEFAULT_MODEL_BASELINE: dict[str, float] = {
    "nvlink_gbps": 600.0,
    "per_link_gbps": 50.0,
    "nvlink_links": 12.0,
    "tdp_w": 400.0,
    "pcie_gen": 4.0,
    "pcie_width": 16.0,
}

# HBM Remapped Rows & ECC thresholds
HBM_UNC_FAIL_THRESHOLD = 4          # >= 4 uncorrectable remapped rows => FAIL
HBM_UNC_GRADE_C_THRESHOLD = 2       # 2-3 uncorrectable remapped rows => Grade C
HBM_CORR_GRADE_C_THRESHOLD = 64     # >= 64 correctable remapped rows => Grade C
HBM_CORR_GRADE_B_THRESHOLD = 32     # >= 32 correctable remapped rows => Grade B
HBM_CORR_GRADE_A_THRESHOLD = 8      # >= 8 correctable remapped rows => Grade A

# Cross-node steady-state thermal resistance drift: R_th = (T_steady - T_inlet) / P_avg
RTH_SEVERE_FAIL_PCT_THRESHOLD = 25.0   # > 25% vs node median => FAIL (severe cold-plate blockage)
RTH_HEAVY_GRADE_C_PCT_THRESHOLD = 18.0 # > 18% vs node median => Grade C (heavy TIM degradation)
RTH_OUTLIER_PCT_THRESHOLD = 12.0       # > 12% vs node median => Grade B (TIM dry-out / fouling)
RTH_MINOR_WARN_PCT_THRESHOLD = 6.0     # > 6% vs node median => Grade A (minor thermal variance)

# NVLink aggregate bandwidth ratio vs SKU nominal baseline
NVLINK_SEVERE_FAIL_RATIO = 0.50        # < 50% baseline => FAIL (severe NVLink / NVSwitch fault)
NVLINK_HEAVY_GRADE_C_RATIO = 0.70      # < 70% baseline => Grade C (multiple dead NVLink lanes)
NVLINK_DEGRADED_RATIO = 0.85           # < 85% baseline => Grade B (NVLink lane degradation)
NVLINK_MINOR_WARN_RATIO = 0.93         # < 93% baseline => Grade A (minor NVLink variance)

# Escrow Valuation Guidance: (multiplier, verdict_code, description)
VALUATION_GUIDANCE: dict[str, tuple[float, str, str]] = {
    "A+": (
        1.00,
        "RELEASE_MINT",
        "CERTIFIABLE_MINT: Full secondary-market value; zero HBM/ECC/thermal/NVLink/PCIe defects.",
    ),
    "A": (
        0.95,
        "RELEASE_MINOR_WEAR",
        "CERTIFIABLE_MINOR_WEAR: Accept on standard escrow terms (<=5% wear allowance).",
    ),
    "B": (
        0.80,
        "HOLD_CONCESSION",
        "DEGRADED_CONCESSION: Hold escrow; require TIM repaste / link inspection and 15-20% discount.",
    ),
    "C": (
        0.60,
        "HOLD_MAJOR_DEFECT",
        "MAJOR_DEGRADATION: Hold escrow; material silicon/interconnect wear requiring 35-45% discount or swap.",
    ),
    "FAIL": (
        0.00,
        "REJECT_LEMON",
        "REJECT_DELIVERY: Hard physical/ECC/HBM/link failure; refuse acceptance and trigger RMA/escrow return.",
    ),
}

DEFAULT_NODE_VALUE_USD = 260000.0


def _utc_now_iso() -> str:
    return (
        dt.datetime.now(dt.timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def _worst_grade(current: str, candidate: str) -> str:
    return candidate if GRADE_ORDER[candidate] > GRADE_ORDER[current] else current


def resolve_model_baseline(model_name: str) -> tuple[str, dict[str, float]]:
    """Map raw NVIDIA product name (e.g. 'NVIDIA H100 80GB HBM3') to canonical SKU baseline."""
    norm = re.sub(r"[^A-Z0-9]+", " ", model_name.upper()).strip()
    if "H200" in norm:
        return "H200-SXM", GPU_MODEL_BASELINES["H200-SXM"]
    if "H100" in norm:
        if "NVL" in norm:
            return "H100-NVL", GPU_MODEL_BASELINES["H100-NVL"]
        if "PCIE" in norm:
            return "H100-PCIE", GPU_MODEL_BASELINES["H100-PCIE"]
        return "H100-SXM5", GPU_MODEL_BASELINES["H100-SXM5"]
    if "A100" in norm:
        if "PCIE" in norm:
            return "A100-PCIE", GPU_MODEL_BASELINES["A100-PCIE"]
        return "A100-SXM4", GPU_MODEL_BASELINES["A100-SXM4"]
    return "GENERIC-GPU", DEFAULT_MODEL_BASELINE


def _parse_bool(value: Any, *, field_name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        low = value.strip().lower()
        if low in ("true", "yes", "1", "pass", "passed", "verified"):
            return True
        if low in ("false", "no", "0", "fail", "failed", "unverified", "none", ""):
            return False
    raise ValueError(f"Invalid boolean value for {field_name}: {value!r}")


def _parse_int(value: Any, *, default: int = 0) -> int:
    if value is None:
        return default
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        return int(value)
    text = str(value).strip()
    if not text or text.upper() in ("[N/A]", "N/A", "NA", "NONE"):
        return default
    return int(float(text))


def _parse_float(value: Any, *, field_name: str) -> float:
    if value is None or isinstance(value, bool):
        raise ValueError(f"Missing or non-numeric field {field_name}: {value!r}")
    text = str(value).strip()
    if not text or text.upper() in ("[N/A]", "N/A", "NA"):
        raise ValueError(f"Unavailable numeric telemetry for {field_name}: {value!r}")
    return float(text)


def _normalize_remapped_rows(gpu: Mapping[str, Any]) -> dict[str, Any]:
    raw = gpu.get("remapped_rows")
    if isinstance(raw, Mapping):
        corr = raw.get("corr_rows", raw.get("correctable", raw.get("corr", 0)))
        unc = raw.get("unc_rows", raw.get("uncorrectable", raw.get("unc", 0)))
        pending = raw.get("is_pending", raw.get("pending", False))
        failure = raw.get("failure_occurred", raw.get("failure", False))
    else:
        corr = gpu.get("remapped_rows_corr", gpu.get("corr_rows", 0))
        unc = gpu.get("remapped_rows_unc", gpu.get("unc_rows", 0))
        pending = gpu.get("remapped_rows_pending", gpu.get("is_pending", False))
        failure = gpu.get("remapped_rows_failure", gpu.get("failure_occurred", False))

    return {
        "corr_rows": max(0, _parse_int(corr, default=0)),
        "unc_rows": max(0, _parse_int(unc, default=0)),
        "is_pending": _parse_bool(pending, field_name="remapped_rows.is_pending"),
        "failure_occurred": _parse_bool(failure, field_name="remapped_rows.failure_occurred"),
    }


def _normalize_ecc(gpu: Mapping[str, Any]) -> dict[str, int]:
    raw = gpu.get("ecc_errors")
    if isinstance(raw, Mapping):
        sram_unc = raw.get("sram_uncorrectable", raw.get("sram_unc", 0))
        dram_unc = raw.get("dram_uncorrectable", raw.get("dram_unc", raw.get("uncorrectable", 0)))
        corr_total = raw.get("correctable", raw.get("corr", 0))
    else:
        sram_unc = gpu.get("sram_unc_errors", 0)
        dram_unc = gpu.get("dram_unc_errors", gpu.get("ecc_unc_errors", 0))
        corr_total = gpu.get("ecc_corr_errors", 0)
    return {
        "sram_unc": max(0, _parse_int(sram_unc, default=0)),
        "dram_unc": max(0, _parse_int(dram_unc, default=0)),
        "corr_total": max(0, _parse_int(corr_total, default=0)),
    }


def _normalize_pcie(gpu: Mapping[str, Any], baseline: Mapping[str, float]) -> dict[str, int | None]:
    raw = gpu.get("pcie")
    if isinstance(raw, Mapping):
        gen_cur = raw.get("gen_current", raw.get("link_gen_current", raw.get("gen")))
        gen_max = raw.get("gen_max", raw.get("link_gen_max"))
        wid_cur = raw.get("width_current", raw.get("link_width_current", raw.get("width")))
        wid_max = raw.get("width_max", raw.get("link_width_max"))
    else:
        gen_cur = gpu.get("pcie_gen_current", gpu.get("pcie_link_gen_current"))
        gen_max = gpu.get("pcie_gen_max", gpu.get("pcie_link_gen_max"))
        wid_cur = gpu.get("pcie_width_current", gpu.get("pcie_link_width_current"))
        wid_max = gpu.get("pcie_width_max", gpu.get("pcie_link_width_max"))

    if gen_cur is None and wid_cur is None:
        return {
            "gen_current": None,
            "gen_max": None,
            "width_current": None,
            "width_max": None,
        }

    resolved_gen_max = _parse_int(gen_max, default=int(baseline["pcie_gen"]))
    resolved_wid_max = _parse_int(wid_max, default=int(baseline["pcie_width"]))
    return {
        "gen_current": _parse_int(gen_cur, default=resolved_gen_max) if gen_cur is not None else resolved_gen_max,
        "gen_max": resolved_gen_max,
        "width_current": _parse_int(wid_cur, default=resolved_wid_max) if wid_cur is not None else resolved_wid_max,
        "width_max": resolved_wid_max,
    }


def grade_node_snapshot(
    snapshot: Mapping[str, Any],
    *,
    node_price_usd: float = DEFAULT_NODE_VALUE_USD,
) -> dict[str, Any]:
    """Run deterministic physical forensics over an NVIDIA `nvidia-smi`/DCGM JSON snapshot.

    Fail-closed escrow hold (`escrow_hold=True`, CLI exit code `2`) triggers on:
      - HBM remapped-row bank exhaustion (`failure_occurred`, `is_pending`, `unc_rows >= 4`)
      - Any uncorrectable SRAM/DRAM ECC error (`sram_unc > 0` or `dram_unc > 0`)
      - NVLink lane degradation (`nvlink_ratio < 0.85` or inactive/degraded lanes)
      - Thermal resistance R_th outlier (`|delta_r_th| > 12%` vs node median)
      - PCIe link generation or width degradation (`gen_current < gen_max` or `width_current < width_max`)
      - Explicit SPDM attestation failure (`spdm_verified is False`)
      - Any Grade `C` or `FAIL` node classification
    """
    if not isinstance(snapshot, Mapping):
        raise ValueError("Snapshot must be a JSON object.")
    raw_gpus = snapshot.get("gpus")
    if not isinstance(raw_gpus, list) or not raw_gpus:
        raise ValueError("Snapshot must contain a non-empty 'gpus' list.")

    node_id = str(
        snapshot.get("node_id")
        or snapshot.get("hostname")
        or snapshot.get("subject")
        or "unknown-gpu-node"
    ).strip()
    node_inlet = snapshot.get("t_inlet_c", snapshot.get("inlet_temp_c"))
    node_nvl_override = snapshot.get("nvlink_baseline_gbps")

    staged: list[dict[str, Any]] = []
    valid_r_th: list[float] = []

    for pos, raw in enumerate(raw_gpus):
        if not isinstance(raw, Mapping):
            raise ValueError(f"GPU entry at index {pos} must be a JSON object.")

        gpu_idx = _parse_int(raw.get("index", raw.get("gpu_index", pos)), default=pos)
        uuid = str(raw.get("uuid") or f"GPU-{node_id}-{gpu_idx}")
        serial = str(raw.get("serial") or "")
        model = str(raw.get("model") or raw.get("name") or "NVIDIA H100 80GB HBM3")
        model_class, baseline = resolve_model_baseline(model)

        spdm_raw = raw.get("spdm_verified")
        spdm_state: bool | None = None if spdm_raw is None else _parse_bool(spdm_raw, field_name="spdm_verified")

        remapped = _normalize_remapped_rows(raw)
        ecc = _normalize_ecc(raw)
        pcie = _normalize_pcie(raw, baseline)

        t_steady_raw = raw.get("t_steady_c", raw.get("temp_steady_c", raw.get("temperature_c")))
        t_inlet_raw = raw.get("t_inlet_c", raw.get("inlet_temp_c", node_inlet))
        p_avg_raw = raw.get("p_avg_w", raw.get("power_avg_w", raw.get("power_draw_w")))

        t_steady_c = _parse_float(t_steady_raw, field_name=f"gpu[{gpu_idx}].t_steady_c")
        t_inlet_c = _parse_float(t_inlet_raw, field_name=f"gpu[{gpu_idx}].t_inlet_c")
        p_avg_w = _parse_float(p_avg_raw, field_name=f"gpu[{gpu_idx}].p_avg_w")

        r_th: float | None = None
        if p_avg_w > 0.0 and t_steady_c > t_inlet_c:
            r_th = (t_steady_c - t_inlet_c) / p_avg_w
            valid_r_th.append(r_th)

        if raw.get("nvlink_baseline_gbps") is not None:
            nvl_baseline = float(raw["nvlink_baseline_gbps"])
        elif node_nvl_override is not None:
            nvl_baseline = float(node_nvl_override)
        else:
            nvl_baseline = baseline["nvlink_gbps"]

        nvl_bw_raw = raw.get("nvlink_bw_gbps", raw.get("nvlink_gbps"))
        nvl_active_raw = raw.get("nvlink_active_links")
        nvl_expected = int(raw.get("nvlink_expected_links", baseline["nvlink_links"]))
        nvl_degraded_lanes = max(0, _parse_int(raw.get("nvlink_degraded_lanes", 0), default=0))
        if nvl_active_raw is not None:
            active_links = max(0, _parse_int(nvl_active_raw, default=nvl_expected))
            nvl_degraded_lanes = max(nvl_degraded_lanes, max(0, nvl_expected - active_links))
            if nvl_bw_raw is None:
                nvl_bw_raw = round(active_links * baseline["per_link_gbps"], 2)

        nvl_bw_gbps: float | None = None if nvl_bw_raw is None else float(nvl_bw_raw)

        staged.append(
            {
                "index": gpu_idx,
                "uuid": uuid,
                "serial": serial,
                "pci_bus_id": str(raw.get("pci_bus_id") or ""),
                "model": model,
                "model_class": model_class,
                "spdm_verified": spdm_state,
                "remapped_rows": remapped,
                "ecc_errors": ecc,
                "pcie": pcie,
                "t_steady_c": round(t_steady_c, 3),
                "t_inlet_c": round(t_inlet_c, 3),
                "p_avg_w": round(p_avg_w, 3),
                "r_th_k_per_w": round(r_th, 6) if r_th is not None else None,
                "nvlink_bw_gbps": round(nvl_bw_gbps, 3) if nvl_bw_gbps is not None else None,
                "nvlink_baseline_gbps": round(nvl_baseline, 3),
                "nvlink_degraded_lanes": nvl_degraded_lanes,
                "hw_thermal_slowdown": _parse_bool(
                    raw.get("hw_thermal_slowdown", False),
                    field_name=f"gpu[{gpu_idx}].hw_thermal_slowdown",
                ),
            }
        )

    r_th_median: float | None = (
        round(statistics.median(valid_r_th), 6) if valid_r_th else None
    )

    gpu_results: list[dict[str, Any]] = []
    node_grade = "A+"
    node_fail_reasons: list[str] = []
    node_hold_triggers: list[str] = []
    node_warnings: list[str] = []
    thermal_outlier_count = 0
    nvlink_degraded_count = 0
    pcie_degraded_count = 0
    ecc_fault_count = 0
    max_abs_r_th_dev = 0.0

    for g in staged:
        grade = "A+"
        findings: list[str] = []
        fail_reasons: list[str] = []
        hold_triggers: list[str] = []
        warnings: list[str] = []

        # 1. Explicit SPDM Hardware Root-of-Trust Failure (if reported)
        if g["spdm_verified"] is False:
            grade = _worst_grade(grade, "FAIL")
            code = "SPDM_ATTESTATION_FAILED"
            findings.append(code)
            fail_reasons.append(code)
            hold_triggers.append(code)

        # 2. HBM Remapped-Row Bank Forensics
        rm = g["remapped_rows"]
        if rm["failure_occurred"]:
            grade = _worst_grade(grade, "FAIL")
            code = "HBM_REMAPPING_FAILURE_OCCURRED"
            findings.append(code)
            fail_reasons.append(code)
            hold_triggers.append(code)
        if rm["is_pending"]:
            grade = _worst_grade(grade, "FAIL")
            code = "HBM_REMAPPING_PENDING"
            findings.append(code)
            fail_reasons.append(code)
            hold_triggers.append(code)
        if rm["unc_rows"] >= HBM_UNC_FAIL_THRESHOLD:
            grade = _worst_grade(grade, "FAIL")
            code = f"HBM_UNC_ROWS_CRITICAL({rm['unc_rows']})"
            findings.append(code)
            fail_reasons.append(code)
            hold_triggers.append(code)
        elif rm["unc_rows"] >= HBM_UNC_GRADE_C_THRESHOLD:
            grade = _worst_grade(grade, "C")
            code = f"HBM_UNC_ROWS_ELEVATED({rm['unc_rows']})"
            findings.append(code)
            hold_triggers.append(code)
            warnings.append(code)
        elif rm["unc_rows"] > 0:
            grade = _worst_grade(grade, "A")
            code = f"HBM_UNC_ROWS_PRESENT({rm['unc_rows']})"
            findings.append(code)
            warnings.append(code)

        if rm["corr_rows"] >= HBM_CORR_GRADE_C_THRESHOLD:
            grade = _worst_grade(grade, "C")
            code = f"HBM_CORR_ROWS_HEAVY({rm['corr_rows']})"
            findings.append(code)
            hold_triggers.append(code)
            warnings.append(code)
        elif rm["corr_rows"] >= HBM_CORR_GRADE_B_THRESHOLD:
            grade = _worst_grade(grade, "B")
            code = f"HBM_CORR_ROWS_ELEVATED({rm['corr_rows']})"
            findings.append(code)
            warnings.append(code)
        elif rm["corr_rows"] >= HBM_CORR_GRADE_A_THRESHOLD:
            grade = _worst_grade(grade, "A")
            code = f"HBM_CORR_ROWS_MINOR({rm['corr_rows']})"
            findings.append(code)
            warnings.append(code)

        # 3. Uncorrectable SRAM / DRAM ECC Errors (Hard Fail-Closed)
        ecc = g["ecc_errors"]
        if ecc["sram_unc"] > 0:
            ecc_fault_count += 1
            grade = _worst_grade(grade, "FAIL")
            code = f"SRAM_ECC_UNCORRECTED({ecc['sram_unc']})"
            findings.append(code)
            fail_reasons.append(code)
            hold_triggers.append(code)
        if ecc["dram_unc"] > 0:
            ecc_fault_count += 1
            grade = _worst_grade(grade, "FAIL")
            code = f"DRAM_ECC_UNCORRECTED({ecc['dram_unc']})"
            findings.append(code)
            fail_reasons.append(code)
            hold_triggers.append(code)

        # 4. Cross-Node Steady-State Thermal Resistance Drift (R_th)
        r_th_delta_pct: float | None = None
        thermal_outlier = False
        if g["r_th_k_per_w"] is None or r_th_median is None or r_th_median <= 0.0:
            grade = _worst_grade(grade, "FAIL")
            code = "INVALID_THERMAL_TELEMETRY"
            findings.append(code)
            fail_reasons.append(code)
            hold_triggers.append(code)
        else:
            r_th_delta_pct = round(
                ((g["r_th_k_per_w"] - r_th_median) / r_th_median) * 100.0,
                2,
            )
            abs_dev = abs(r_th_delta_pct)
            if abs_dev > max_abs_r_th_dev:
                max_abs_r_th_dev = abs_dev

            if abs_dev > RTH_SEVERE_FAIL_PCT_THRESHOLD:
                thermal_outlier = True
                thermal_outlier_count += 1
                grade = _worst_grade(grade, "FAIL")
                code = f"THERMAL_RTH_SEVERE_OUTLIER({r_th_delta_pct:+.2f}%)"
                findings.append(code)
                fail_reasons.append(code)
                hold_triggers.append(code)
            elif abs_dev > RTH_HEAVY_GRADE_C_PCT_THRESHOLD:
                thermal_outlier = True
                thermal_outlier_count += 1
                grade = _worst_grade(grade, "C")
                code = f"THERMAL_RTH_HEAVY_OUTLIER({r_th_delta_pct:+.2f}%)"
                findings.append(code)
                hold_triggers.append(code)
                warnings.append(code)
            elif abs_dev > RTH_OUTLIER_PCT_THRESHOLD:
                thermal_outlier = True
                thermal_outlier_count += 1
                grade = _worst_grade(grade, "B")
                code = f"THERMAL_RTH_OUTLIER({r_th_delta_pct:+.2f}%)"
                findings.append(code)
                hold_triggers.append(code)
                warnings.append(code)
            elif abs_dev > RTH_MINOR_WARN_PCT_THRESHOLD:
                grade = _worst_grade(grade, "A")
                code = f"THERMAL_RTH_MINOR_DRIFT({r_th_delta_pct:+.2f}%)"
                findings.append(code)
                warnings.append(code)

        if g["hw_thermal_slowdown"]:
            grade = _worst_grade(grade, "B")
            code = "HW_THERMAL_SLOWDOWN"
            findings.append(code)
            hold_triggers.append(code)
            warnings.append(code)

        # 5. NVLink Bandwidth & Lane Degradation Check
        nvlink_ratio: float | None = None
        nvlink_degraded = False
        if g["nvlink_baseline_gbps"] > 0.0:
            if g["nvlink_bw_gbps"] is None:
                nvlink_degraded = True
                nvlink_degraded_count += 1
                grade = _worst_grade(grade, "B")
                code = "NVLINK_TELEMETRY_MISSING"
                findings.append(code)
                hold_triggers.append(code)
                warnings.append(code)
            else:
                nvlink_ratio = round(g["nvlink_bw_gbps"] / g["nvlink_baseline_gbps"], 4)
                if nvlink_ratio < NVLINK_SEVERE_FAIL_RATIO:
                    nvlink_degraded = True
                    nvlink_degraded_count += 1
                    grade = _worst_grade(grade, "FAIL")
                    code = f"NVLINK_SEVERE_DEGRADATION({nvlink_ratio * 100:.1f}%)"
                    findings.append(code)
                    fail_reasons.append(code)
                    hold_triggers.append(code)
                elif nvlink_ratio < NVLINK_HEAVY_GRADE_C_RATIO:
                    nvlink_degraded = True
                    nvlink_degraded_count += 1
                    grade = _worst_grade(grade, "C")
                    code = f"NVLINK_HEAVY_DEGRADATION({nvlink_ratio * 100:.1f}%)"
                    findings.append(code)
                    hold_triggers.append(code)
                    warnings.append(code)
                elif nvlink_ratio < NVLINK_DEGRADED_RATIO:
                    nvlink_degraded = True
                    nvlink_degraded_count += 1
                    grade = _worst_grade(grade, "B")
                    code = f"NVLINK_BANDWIDTH_DEGRADED({nvlink_ratio * 100:.1f}%)"
                    findings.append(code)
                    hold_triggers.append(code)
                    warnings.append(code)
                elif nvlink_ratio < NVLINK_MINOR_WARN_RATIO:
                    grade = _worst_grade(grade, "A")
                    code = f"NVLINK_MINOR_VARIANCE({nvlink_ratio * 100:.1f}%)"
                    findings.append(code)
                    warnings.append(code)

        if g["nvlink_degraded_lanes"] > 0 and not nvlink_degraded:
            nvlink_degraded = True
            nvlink_degraded_count += 1
            grade = _worst_grade(grade, "B")
            code = f"NVLINK_DEGRADED_LANES({g['nvlink_degraded_lanes']})"
            findings.append(code)
            hold_triggers.append(code)
            warnings.append(code)

        # 6. PCIe Host Link Degradation Check (Gen & Lane Width)
        pcie = g["pcie"]
        pcie_degraded = False
        if pcie["gen_current"] is not None and pcie["width_current"] is not None:
            g_cur, g_max = int(pcie["gen_current"]), int(pcie["gen_max"] or pcie["gen_current"])
            w_cur, w_max = int(pcie["width_current"]), int(pcie["width_max"] or pcie["width_current"])
            if w_cur <= 4 or (g_max - g_cur) >= 2:
                pcie_degraded = True
                pcie_degraded_count += 1
                grade = _worst_grade(grade, "FAIL")
                code = f"PCIE_LINK_SEVERE_DEGRADATION(Gen{g_cur}x{w_cur}<Gen{g_max}x{w_max})"
                findings.append(code)
                fail_reasons.append(code)
                hold_triggers.append(code)
            elif w_cur < w_max:
                pcie_degraded = True
                pcie_degraded_count += 1
                grade = _worst_grade(grade, "C")
                code = f"PCIE_WIDTH_DEGRADED(Gen{g_cur}x{w_cur}<Gen{g_max}x{w_max})"
                findings.append(code)
                hold_triggers.append(code)
                warnings.append(code)
            elif g_cur < g_max:
                pcie_degraded = True
                pcie_degraded_count += 1
                grade = _worst_grade(grade, "B")
                code = f"PCIE_GEN_DEGRADED(Gen{g_cur}x{w_cur}<Gen{g_max}x{w_max})"
                findings.append(code)
                hold_triggers.append(code)
                warnings.append(code)

        node_grade = _worst_grade(node_grade, grade)
        for r in fail_reasons:
            node_fail_reasons.append(f"gpu[{g['index']}]:{r}")
        for h in hold_triggers:
            node_hold_triggers.append(f"gpu[{g['index']}]:{h}")
        for w in warnings:
            node_warnings.append(f"gpu[{g['index']}]:{w}")

        gpu_results.append(
            {
                "index": g["index"],
                "uuid": g["uuid"],
                "serial": g["serial"],
                "pci_bus_id": g["pci_bus_id"],
                "model": g["model"],
                "model_class": g["model_class"],
                "grade": grade,
                "spdm_verified": g["spdm_verified"],
                "remapped_rows": rm,
                "ecc_errors": ecc,
                "pcie": pcie,
                "pcie_degraded": pcie_degraded,
                "t_steady_c": g["t_steady_c"],
                "t_inlet_c": g["t_inlet_c"],
                "p_avg_w": g["p_avg_w"],
                "r_th_k_per_w": g["r_th_k_per_w"],
                "r_th_delta_pct": r_th_delta_pct,
                "thermal_outlier": thermal_outlier,
                "nvlink_bw_gbps": g["nvlink_bw_gbps"],
                "nvlink_baseline_gbps": g["nvlink_baseline_gbps"],
                "nvlink_ratio": nvlink_ratio,
                "nvlink_degraded": nvlink_degraded,
                "findings": findings,
            }
        )

    grade_counts = {k: 0 for k in GRADE_ORDER}
    for g in gpu_results:
        grade_counts[g["grade"]] += 1

    valuation_mult, verdict_code, buyer_verdict = VALUATION_GUIDANCE[node_grade]
    escrow_hold = bool(node_hold_triggers) or node_grade in ("C", "FAIL")
    escrow_action = "REJECT" if node_grade == "FAIL" else ("HOLD" if escrow_hold else "RELEASE")
    risk_exposure_usd = round(max(0.0, node_price_usd * (1.0 - valuation_mult)), 2)

    spdm_states = [g["spdm_verified"] for g in gpu_results]
    if all(s is True for s in spdm_states):
        spdm_summary = "ALL_VERIFIED_SELF_REPORTED"
    elif any(s is False for s in spdm_states):
        spdm_summary = "FAILED"
    else:
        spdm_summary = "UNATTESTED_LITE_EDITION"

    summary: dict[str, Any] = {
        "gpu_count": len(gpu_results),
        "grade_counts": grade_counts,
        "r_th_median_k_per_w": r_th_median,
        "max_r_th_deviation_pct": round(max_abs_r_th_dev, 2),
        "total_corr_rows": sum(g["remapped_rows"]["corr_rows"] for g in gpu_results),
        "total_unc_rows": sum(g["remapped_rows"]["unc_rows"] for g in gpu_results),
        "any_remapping_failure": any(g["remapped_rows"]["failure_occurred"] for g in gpu_results),
        "any_remapping_pending": any(g["remapped_rows"]["is_pending"] for g in gpu_results),
        "ecc_fault_count": ecc_fault_count,
        "thermal_outlier_count": thermal_outlier_count,
        "nvlink_degraded_count": nvlink_degraded_count,
        "pcie_degraded_count": pcie_degraded_count,
        "spdm_status": spdm_summary,
        "fail_reasons": node_fail_reasons,
        "hold_triggers": node_hold_triggers,
        "warnings": node_warnings,
        "valuation_multiplier": valuation_mult,
        "verdict_code": verdict_code,
        "escrow_action": escrow_action,
        "escrow_hold": escrow_hold,
        "node_price_usd": round(node_price_usd, 2),
        "recommended_value_usd": round(node_price_usd * valuation_mult, 2),
        "escrow_risk_exposure_usd": risk_exposure_usd,
        "buyer_verdict": buyer_verdict,
    }

    return {
        "tool": "gpu-carfax-lite",
        "version": __version__,
        "evaluated_at": _utc_now_iso(),
        "node_id": node_id,
        "grade": node_grade,
        "escrow_action": escrow_action,
        "escrow_hold": escrow_hold,
        "exit_code": 2 if escrow_hold else 0,
        "summary": summary,
        "gpus": gpu_results,
    }


def render_markdown_report(result: Mapping[str, Any]) -> str:
    """Render a concise, escrow-ready Markdown forensic dossier."""
    s = result["summary"]
    lines: list[str] = [
        f"# GPU-Carfax Lite Escrow Report — `{result['node_id']}` [{result['grade']}]",
        "",
        f"- **Evaluated (UTC)**: `{result['evaluated_at']}` · **Tool**: `gpu-carfax-lite v{result['version']}`",
        f"- **Node Grade**: **`{result['grade']}`** · **Escrow Action**: **`{result['escrow_action']}`** (Exit Code `{result['exit_code']}`)",
        f"- **Verdict**: {s['buyer_verdict']}",
        "",
        "## 1. Executive Escrow Summary",
        "| Metric | Observed Value |",
        "|---|---|",
        f"| GPUs Audited | **{s['gpu_count']}** |",
        f"| Node Grade / Escrow Action | **{result['grade']}** (`{result['escrow_action']}`) |",
        f"| Valuation Guidance | **{s['valuation_multiplier']:.2f}x** (${s['recommended_value_usd']:,.2f} on ${s['node_price_usd']:,.2f} ask; risk exposure **${s['escrow_risk_exposure_usd']:,.2f}**) |",
        f"| Median Thermal Resistance (R_th) | **{s['r_th_median_k_per_w']:.5f} K/W** (Max abs ΔR_th: **{s['max_r_th_deviation_pct']:.2f}%**) |"
        if s["r_th_median_k_per_w"] is not None
        else "| Median Thermal Resistance (R_th) | **INVALID** |",
        f"| HBM Remapped Rows (Corr / Unc / Fail) | **{s['total_corr_rows']} / {s['total_unc_rows']} / {'YES' if s['any_remapping_failure'] else 'NO'}** |",
        f"| Uncorrectable ECC / Thermal Outliers / NVLink / PCIe | **{s['ecc_fault_count']} / {s['thermal_outlier_count']} / {s['nvlink_degraded_count']} / {s['pcie_degraded_count']}** |",
        f"| Hardware SPDM Root-of-Trust | `{s['spdm_status']}` |",
        "",
        "## 2. Per-GPU Silicon Forensic Matrix",
        "| GPU | Model Class | HBM (C/U/P/F) | Unc ECC | $R_{th}$ (K/W) | Δ$R_{th}$ | NVLink (GB/s) | PCIe | Grade | Findings |",
        "|---:|---|---|---:|---:|---:|---|---|---|---|",
    ]

    for g in result["gpus"]:
        rm = g["remapped_rows"]
        ecc = g["ecc_errors"]
        pcie = g["pcie"]
        hbm_str = (
            f"{rm['corr_rows']}/{rm['unc_rows']}/"
            f"{'Y' if rm['is_pending'] else 'N'}/{'Y' if rm['failure_occurred'] else 'N'}"
        )
        unc_ecc = ecc["sram_unc"] + ecc["dram_unc"]
        r_th_str = f"{g['r_th_k_per_w']:.5f}" if g["r_th_k_per_w"] is not None else "INVALID"
        delta_str = f"{g['r_th_delta_pct']:+.2f}%" if g["r_th_delta_pct"] is not None else "N/A"
        nvl_str = (
            f"{g['nvlink_bw_gbps']:.0f}/{g['nvlink_baseline_gbps']:.0f}"
            if g["nvlink_bw_gbps"] is not None
            else "N/A"
        )
        pcie_str = (
            f"Gen{pcie['gen_current']}x{pcie['width_current']}"
            if pcie["gen_current"] is not None
            else "N/A"
        )
        findings_str = ", ".join(f"`{f}`" for f in g["findings"]) if g["findings"] else "`CLEAN`"
        lines.append(
            f"| {g['index']} | `{g['model_class']}` | `{hbm_str}` | {unc_ecc} | "
            f"{r_th_str} | {delta_str} | {nvl_str} | `{pcie_str}` | **{g['grade']}** | {findings_str} |"
        )

    if s["hold_triggers"]:
        lines.extend(["", "## 3. Fail-Closed Escrow Hold Triggers"])
        for trig in s["hold_triggers"]:
            lines.append(f"- `{trig}`")

    lines.extend(
        [
            "",
            "---",
            "> **Note (Lite Edition)**: Grades self-supplied `nvidia-smi`/DCGM JSON telemetry offline.",
            "> For $250k+ secondary-market wire transfers requiring tamper-proof Air-Gapped iPXE/USB SPDM",
            "> Hardware Root-of-Trust & Ed25519 Escrow Certificates, see `github.com/pjrpjr/gpu-carfax-lite`.",
        ]
    )
    return "\n".join(lines) + "\n"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gpu-carfax-lite",
        description="Secondary-Market H100/A100/H200 Telemetry Grader & Lemon Detector (MIT, stdlib-only).",
    )
    parser.add_argument(
        "--input",
        "-i",
        type=Path,
        required=True,
        help="Path to NVIDIA nvidia-smi/DCGM telemetry JSON snapshot.",
    )
    parser.add_argument(
        "--format",
        "-f",
        choices=("md", "json"),
        default="md",
        help="Output format (default: md).",
    )
    parser.add_argument(
        "--node-price",
        type=float,
        default=DEFAULT_NODE_VALUE_USD,
        help=f"Reference node ask price in USD for escrow exposure sizing (default: {DEFAULT_NODE_VALUE_USD:.0f}).",
    )
    parser.add_argument(
        "--out",
        "-o",
        type=Path,
        default=None,
        help="Optional output file path to write the rendered report.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        raw_text = args.input.read_text(encoding="utf-8")
        snapshot = json.loads(raw_text)
        result = grade_node_snapshot(snapshot, node_price_usd=args.node_price)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        err = {"ok": False, "error": type(exc).__name__, "detail": str(exc)}
        if args.format == "json":
            print(json.dumps(err, indent=2))
        else:
            print(f"[gpu-carfax-lite ERROR] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 3

    rendered = (
        json.dumps(result, indent=2) + "\n"
        if args.format == "json"
        else render_markdown_report(result)
    )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")

    sys.stdout.write(rendered)
    return int(result["exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
