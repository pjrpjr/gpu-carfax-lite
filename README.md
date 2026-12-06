# `gpu-carfax-lite` — Secondary-Market H100/A100 Escrow Grader & Lemon Detector

[![CI](https://github.com/pjrpjr/gpu-carfax-lite/actions/workflows/ci.yml/badge.svg)](https://github.com/pjrpjr/gpu-carfax-lite/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B%20stdlib%20only-brightgreen.svg)](#3-second-quickstart)
[![Browser Demo](https://img.shields.io/badge/Demo-Interactive%20Browser%20Grader-38bdf8.svg)](./docs/index.html)

> **Catch $260,000 used H100/A100 lemons before wire release.**
> Single-file Python 3 stdlib CLI · Zero `pip` dependencies · Fail-closed exit code `2` · 100% client-side dark-mode browser grader (`docs/index.html`).

> **Live Interactive Browser Demo**: https://pjrpjr.github.io/gpu-carfax-lite/ · **CI**: ![CI](https://github.com/pjrpjr/gpu-carfax-lite/actions/workflows/ci.yml/badge.svg)

---

## Why Late 2026 Created a Used-GPU Lemon Crisis (The 3-Year OEM Warranty Cliff)

The massive 2023–2024 wave of **HGX H100 SXM5** and **A100** clusters is crossing **36 months of 700W continuous operation** — right as standard 3-year OEM warranties expire. As hyperscalers and early neo-clouds cycle into Blackwell, thousands of out-of-warranty $200k–$300k/node systems are hitting the secondary broker market.

A broker screenshot of idle `nvidia-smi` looks completely green even on a severely degraded node. Four silent physical defects destroy training throughput and residual value the moment you load a used cluster:

1. **HBM3 Remapped-Row Bank Exhaustion**: Once `remapped_rows.failure_occurred` trips (or `unc_rows >= 4` / `is_pending == true`), spare HBM redundancy is gone — one more memory fault turns an out-of-warranty SXM module into an unrepairable brick.
2. **Uncorrectable SRAM / DRAM ECC Errors**: Silent weight corruption and Xid 94/95 crashes under sustained FP8/BF16 GEMMs.
3. **Thermal Resistance ($R_{th}$) Drift from Dried TIM / Fouled Cold Plates**: Comparing steady-state peer-relative thermal resistance $R_{th} = (T_{steady} - T_{inlet}) / P_{avg}$ across all 8 sibling GPUs in the same chassis cancels out datacenter ambient temperature and immediately exposes `+12%` to `+40%` thermal outliers long before idle alarm temps trigger.
4. **Degraded NVLink Lanes & PCIe Link Downgrades**: Missing NVLink lanes (`< 85%` of 900 GB/s H100 SXM5 or 600 GB/s A100 baseline) or PCIe links quietly renegotiating down to `Gen3 x8` cut all-reduce and host-offload throughput in half.

`gpu-carfax-lite` turns raw `nvidia-smi` / DCGM telemetry JSON into a deterministic **`A+` / `A` / `B` / `C` / `FAIL`** escrow verdict with fail-closed exit code `2`.

---

## 3-Second Quickstart

No `pip install`. No API keys. Runs offline on any Python 3.10+ host — or open [`docs/index.html`](./docs/index.html) directly in your browser (100% client-side, zero network uploads).

### 1. Grade a Mint 8× H100 HGX Node (Expect Exit Code `0` — `RELEASE`)

```bash
python3 gpu_carfax_lite.py --input examples/hgx_h100_mint_a_plus.json
```

### 2. Catch a Secondary-Market Lemon (Expect Fail-Closed Exit Code `2` — `REJECT`)

```bash
python3 gpu_carfax_lite.py --input examples/hgx_h100_lemon_fail.json
```

Exact output:

```markdown
# GPU-Carfax Lite Escrow Report — `hgx-h100-ash01-broker-lot09` [FAIL]

- **Node Grade**: **`FAIL`** · **Escrow Action**: **`REJECT`** (Exit Code `2`)
- **Verdict**: REJECT_DELIVERY: Hard physical/ECC/HBM/link failure; refuse acceptance and trigger RMA/escrow return.

## 1. Executive Escrow Summary
| Metric | Observed Value |
|---|---|
| GPUs Audited | **8** |
| Node Grade / Escrow Action | **FAIL** (`REJECT`) |
| Valuation Guidance | **0.00x** ($0.00 on $260,000.00 ask; risk exposure **$260,000.00**) |
| Median Thermal Resistance (R_th) | **0.06066 K/W** (Max abs ΔR_th: **40.07%**) |
| HBM Remapped Rows (Corr / Unc / Fail) | **118 / 8 / YES** |
| Uncorrectable ECC / Thermal Outliers / NVLink / PCIe | **2 / 1 / 1 / 1** |
| Hardware SPDM Root-of-Trust | `UNATTESTED_LITE_EDITION` |

## 3. Fail-Closed Escrow Hold Triggers
- `gpu[2]:HBM_REMAPPING_FAILURE_OCCURRED`
- `gpu[2]:HBM_UNC_ROWS_CRITICAL(6)`
- `gpu[2]:SRAM_ECC_UNCORRECTED(2)`
- `gpu[2]:DRAM_ECC_UNCORRECTED(5)`
- `gpu[5]:THERMAL_RTH_SEVERE_OUTLIER(+40.07%)`
- `gpu[5]:HW_THERMAL_SLOWDOWN`
- `gpu[6]:NVLINK_SEVERE_DEGRADATION(44.4%)`
- `gpu[6]:PCIE_LINK_SEVERE_DEGRADATION(Gen3x8<Gen5x16)`
- `gpu[7]:HBM_REMAPPING_PENDING`
- `gpu[7]:HBM_UNC_ROWS_ELEVATED(2)`
```

### 3. Machine-Readable JSON Output (CI / Escrow Pipeline Gate)

```bash
python3 gpu_carfax_lite.py --input examples/hgx_h100_lemon_fail.json --format json --node-price 260000
```

---

## Grading Thresholds & Fail-Closed Exit Codes

| Grade | Escrow Action | Exit Code | Valuation Guide | Trigger Conditions (Worst GPU Governs Node Grade) |
|---|---|---:|---:|---|
| **`A+`** | `RELEASE` | `0` | `1.00x` | Zero HBM unc rows, `< 8` corr rows, `0` unc ECC, `<= 6%` ΔR_th, `>= 93%` NVLink BW, full PCIe Gen/width |
| **`A`** | `RELEASE` | `0` | `0.95x` | Minor wear only: `8–31` HBM corr rows, `1` unc row (no failure/pending), `6–12%` ΔR_th, or `85–93%` NVLink BW |
| **`B`** | `HOLD` | `2`* | `0.80x` | `32–63` HBM corr rows, `> 12%` thermal R_th outlier, `< 85%` NVLink BW / degraded lanes, `hw_thermal_slowdown`, or PCIe Gen downgrade (`Gen4` on `Gen5`) |
| **`C`** | `HOLD` | `2` | `0.60x` | `>= 64` HBM corr rows, `2–3` HBM unc rows, `> 18%` thermal R_th outlier, `< 70%` NVLink BW, or PCIe lane width downgrade (`x8` on `x16`) |
| **`FAIL`** | `REJECT` | `2` | `0.00x` | HBM `failure_occurred` or `is_pending` or `unc_rows >= 4`; any uncorrectable SRAM/DRAM ECC (`> 0`); `> 25%` thermal R_th outlier; `< 50%` NVLink BW; severe PCIe collapse (`<= x4` or `>= 2` gens down); or explicit `spdm_verified: false` |

*\*Note: Grade `B` returns exit code `2` (fail-closed) whenever triggered by thermal R_th outliers, NVLink degraded lanes, thermal slowdown, or PCIe degradation. Invalid/corrupt JSON returns exit code `3`.*

---

## Interactive Browser Grader (`docs/index.html`)

Open [`docs/index.html`](./docs/index.html) locally or via GitHub Pages for a zero-install dark-mode **H100/A100 Telemetry Grader & Escrow Risk Calculator**:
- 1-click **Mint `A+`**, **Concession `B/C` Hold**, and **Lemon `FAIL`** presets.
- Custom JSON paste or `.json` file upload (100% client-side, zero network traffic).
- Lot-level escrow exposure calculator (Node Ask Price × Lot Size) with per-GPU thermal $R_{th}$ deviation bars.

---

## Run Standalone Tests

```bash
python3 -W error::ResourceWarning -m unittest test_standalone.py -v
```

---

## Enterprise Ed25519 + Air-Gapped iPXE/USB SPDM Full Edition (`$600–$1,200/node`)

`gpu-carfax-lite` grades **self-supplied JSON telemetry**. When wiring **$250,000–$5,000,000+** for secondary-market HGX H100/H200/A100 lots, a broker-supplied JSON dump can be hand-edited and cannot prove silicon authenticity or catch tampered vBIOS / remarked hardware.

Our **Enterprise Pre-Escrow Certification Full Edition (`$600–$1,200/node`)** delivers tamper-proof physical and cryptographic assurance:

1. **Air-Gapped iPXE / Read-Only USB Forensic Boot Image**: Boots directly on the seller's bare-metal HGX chassis without trusting the seller's host OS or drivers.
2. **NVIDIA `nvattest` SPDM Hardware Root-of-Trust**: Cryptographically verifies NVIDIA silicon certificates and vBIOS measurements bound to a one-time escrow nonce — refusing to sign counterfeit or tampered GPUs (`SPDM_ATTESTATION_FAILED`).
3. **15-Minute Steady-State 700W Thermal & All-to-All NVLink Burn-In**: Measures real loaded $R_{th}$ (via IPMI inlet temp) and full bidirectional NVSwitch bandwidth rather than idle counters.
4. **Offline-Verifiable Ed25519 Escrow Certificate + Verification Portal**: Issues a signed 1-page MD/HTML Escrow Dossier & `.cert.json` ready to attach directly to hardware purchase agreements and escrow instructions.

**Request Pre-Escrow Certification or Broker Fleet Licensing:**
- Open an inquiry at [github.com/pjrpjr/gpu-carfax-lite/issues](https://github.com/pjrpjr/gpu-carfax-lite/issues) (label: `pre-escrow-certification`), or contact [@pjrpjr](https://github.com/pjrpjr).

---

## License

MIT License — see [LICENSE](./LICENSE).
