# Raw Data Hygiene Audit Report

**Raw Source**: raw Minalyzer XRF merged assay file (`merged_filtered_elements_Cu_pct.csv`, external raw input) (`N = 19,616` assays) + raw `Red Dome 997` calibrated scan file (external raw input, for `Mo_ppm`) (for `Mo_ppm`)  
**Scope**: All `Cu_pct >= 1.0 wt%` core assays (`N = 527` raw → **`N = 351` clean**, `176` rejected)  
**Visual Summary**: [`figures/01_data_hygiene_diagnostics.png`](../figures/01_data_hygiene_diagnostics.png)

---

## 1. General Structural Integrity Checks (`N = 19,616`)
- Exact duplicate rows: **`0`**
- Duplicate `(DDH_name, From_m)` keys: **`0`**
- Inverted intervals (`From_m >= To_m`): **`0`**
- Zero scan recovery (`Scan_recovery_pct == 0%`): **`701`**
- Low scan recovery (`Scan_recovery_pct < 85%`): **`5,773`**
- Excessive scan recovery (`Scan_recovery_pct > 110%`): **`86`**
- Short live time (`LT(secs) < 3.0 s`): **`1,435`**
- Impossible mass closure (`elem_sum_wt > 100 wt%`): **`9`** (all 9 in `Mungana 845`)

---

## 2. Six Hygiene Defects Identified & Remediated

### Issue 1 — Unfiltered Low Scan Recovery & Short Live Time (Root Cause of the Oxide `As` Outlier)
- In the raw `Cu >= 1.0%` subset (`N = 527`), **170** rows had `Scan_recovery_pct < 85%` (down to `1.97%`), **89** rows had `LT(secs) < 3.0 s` (down to `0.33 s`), and **0** rows had `Scan_recovery_pct > 110%`.
- **All `28` of `28`** previously flagged `Mungana 845` Cu-oxide High-As rows failed QA/QC (`27/28` had `Scan_recovery_pct < 80%`; `26/28` had `LT < 3.0 s`).
  - Peak annotated outlier: `Mungana 845 T029 356.0 m` (`Cu = 33.95%`, `As = 471,308 ppm`, `Scan_recovery = 4.09%`, `LT = 0.43 s`, `MassSum = 124.7%`).
  - Highest As row in `Cu >= 1%`: `Mungana 845 T029 355.9 m` (`As = 521,141 ppm`, `Scan_recovery = 6.09%`, `LT = 0.36 s`, `MassSum = 141.5%`).
- `RD-997` (`N = 85`) previously lacked the `Scan_recovery >= 85%` filter, retaining **`11`** low-recovery rows down to **`62.08%`**, including **3 curated positive rows**:

| Tray | From_m | Scan Recovery | LT | Cu | S | As (ppm) | Rejection Reason |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `T054` | `402.7` | `79.55%` | `4.22 s` | `16.85%` | `12.11%` | `37,956` | `Scan_recovery<85%(79.55%)` |
| `T055` | `410.2` | `81.55%` | `3.75 s` | `31.11%` | `29.18%` | `2,786` | `Scan_recovery<85%(81.55%)` |
| `T055` | `410.3` | `82.21%` | `4.94 s` | `10.11%` | `4.55%` | `6,221` | `Scan_recovery<85%(82.21%)` |

### Issue 2 — Impossible Mass Closure (`elem_sum_wt > 100 wt%`)
- **`9`** raw `Cu >= 1%` rows (all in `Mungana 845`, up to **`162.8 wt%`** at `T025 336.1 m` with `Pb = 93.0%`, `As = 31.3%`, `Cu = 29.1%`) exceed `100 wt%` from measured un-oxidized elements alone. All 9 are removed by the unified filter.

### Issue 3 — ED-XRF Spectral Interference (`Pb` Lα `10.551 keV` ↔ `As` Kα `10.544 keV`)
- **`12`** clean `Cu >= 1%` rows retain `Pb_ppm >= 10,000 ppm` (`1.0 wt%`) and are flagged with `Pb_As_Overlap_Flag = True` (plus `Low_Comp_Flag = True` where `Comp(c/s) < 100`):

| DDH | Tray | From_m | Cu | S | As (ppm) | Pb (ppm) | Comp (c/s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `MQ187` | `T097` | `500.2` | `1.51%` | `0.13%` | `83` | `26,784` | `763.4` |
| `MQ187` | `T097` | `500.4` | `2.35%` | `nan%` | `682` | `12,967` | `1000.8` |
| `MQ187` | `T097` | `501.9` | `19.99%` | `0.33%` | `1,220` | `20,632` | `727.8` |
| `MQ187` | `T102` | `523.8` | `3.06%` | `13.47%` | `2,401` | `148,057` | `82.4` |
| `MQ187` | `T102` | `524.1` | `1.23%` | `17.85%` | `6,444` | `197,543` | `107.0` |
| `MQ187` | `T105` | `535.3` | `9.17%` | `5.75%` | `3,412` | `86,820` | `36.8` |
| `MQ187` | `T105` | `535.5` | `5.87%` | `12.23%` | `15,568` | `86,672` | `99.3` |
| `MQ187` | `T105` | `535.6` | `4.31%` | `9.18%` | `5,055` | `103,883` | `93.4` |
| `MQ187` | `T105` | `535.7` | `3.33%` | `6.27%` | `1,481` | `78,866` | `64.6` |
| `MQ187` | `T105` | `536.1` | `1.06%` | `2.55%` | `1,450` | `68,732` | `56.9` |
| `Mungana 845` | `T030` | `356.2` | `1.23%` | `2.63%` | `79,449` | `13,772` | `693.4` |
| `Mungana 845` | `T030` | `357.7` | `2.36%` | `1.49%` | `33,385` | `16,182` | `829.3` |

### Issue 4 — Silent Loss of Sulfur-Free (`S_pct = NaN` / `< MDL`) Cu-Oxide Assays
- Previously, `Moles_Cu > Moles_S` returned `False` for `S_pct = NaN`, silently dropping **`5`** pristine High-As, S-free Cu-oxide intervals in `MQ187`:

| DDH | Tray | From_m | Scan Recovery | LT | Cu | S | As (ppm) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `MQ187` | `T064` | `352.3` | `99.94%` | `6.78 s` | `1.52%` | `<MDL` | `2,057` |
| `MQ187` | `T064` | `352.6` | `100.05%` | `6.47 s` | `1.76%` | `<MDL` | `13,738` |
| `MQ187` | `T064` | `352.8` | `100.44%` | `6.28 s` | `1.01%` | `<MDL` | `21,261` |
| `MQ187` | `T064` | `352.9` | `99.85%` | `6.16 s` | `1.27%` | `<MDL` | `24,011` |
| `MQ187` | `T097` | `501.3` | `100.13%` | `6.28 s` | `6.70%` | `<MDL` | `8,388` |

### Issue 5 — Train-vs-Test Imputation Mismatch, Exact Zeros & Sub-MDL Splitting
- Prior `RD-997` (`lrEM`) imputed BDL `Na_pct` to median **`0.470%`** (`[0.151, 9.835]%`), while prior `Cu_pct_other_drillcores_filtered.csv` (`Mult_input.py`) imputed BDL `Na_pct` to median **`2.705%`** (`[0.027, 14.674]%`) — a **5.7× train/test shift** — and introduced exact `0.0` values (`{'As_ppm': 1, 'Zr_ppm': 2, 'Ba_ppm': 4, 'Pb_ppm': 2}`).
- **Remediation**: Unified deterministic constant BDL replacement across all 4 clean drillcores: `const_imp = round(min(0.65 * median_MDL, 0.5 * min_observed), 6)`:

| Element | BDL (All 351) | BDL (RD-997, 74) | BDL (Other, 277) | Median MDL | Min Observed | Constant Imputed Value |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Na_pct` | 324 | 62 | 262 | `5.11` | `3.265` | **`1.63265`** |
| `S_pct` | 46 | 4 | 42 | `0.07165` | `0.0633` | **`0.03165`** |
| `K_pct` | 126 | 15 | 111 | `0.0134` | `0.0082` | **`0.0041`** |
| `Ca_pct` | 0 | 0 | 0 | `0.0105` | `0.0603` | **`0.006825`** |
| `Mn_ppm` | 0 | 0 | 0 | `44` | `105` | **`28.6`** |
| `Fe_pct` | 0 | 0 | 0 | `0.0042` | `0.2748` | **`0.00273`** |
| `As_ppm` | 119 | 22 | 97 | `55.5` | `42` | **`21`** |
| `Mo_ppm` | 301 | 24 | 277 | `54` | `57` | **`28.5`** |

### Issue 6 — Model Filename Drift & Negative-Class Sampling Variance
- Downstream steps use all **`63`** clean non-ore cluster rows in `RD-997` alongside all **`9`** clean curated positives (`N = 72`, `scale_pos_weight = 7.0`) and write the unified 8-feature model to both `xgboost_high_as_sulphosalts_model.json` and `xgboost_high_as_Cu_sulph_model.json`.

---

## 3. Before vs. After Retention Summary (`Cu_pct >= 1.0 wt%`)

| Drillhole | Raw (`Cu >= 1%`) | Rejected QA/QC | Clean Retained | Raw Oxide Flag | Clean Oxide Flag (incl. S < MDL) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `MQ187` | 288 | 80 | 208 | 10 | 15 |
| `Red Dome 997` | 85 | 11 | 74 | 4 | 3 |
| `Mungana 883` | 57 | 6 | 51 | 35 | 32 |
| `Mungana 845` | 97 | 79 | 18 | 28 | 0 |
| **Total** | **527** | **176** | **351** | **77** | **50** |

---

## 4. Clean Output Artifacts Generated
- `data/clean/drillhole_depth_limits.json`
- `data/outputs/data_hygiene_rejected_rows.csv` (`N = 176`)
- `data/clean/all_drillcores_Cu_1pct_clean_raw_bdl.csv` (`N = 351`)
- `data/clean/all_drillcores_Cu_1pct_clean_imputed.csv` (`N = 351`)
- `data/clean/Cu_pct_other_drillcores_clean.csv` (`N = 277`)
- `data/clean/RD_997_Cu_1_pct_clean_imputed.csv` (`N = 74`)
- `data/clean/RD_997_Cu_1_pct_clean_with_mdl.csv` (`N = 74`)
- `data/clean/cluster1_sulphosalts_train_high_As_clean.csv` (`N = 9`)
- `figures/01_data_hygiene_diagnostics.png`
