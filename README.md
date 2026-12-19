# Chillagoe High-As Cu-Sulphosalt Identification with XGBoost & SHAP

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![XGBoost](https://img.shields.io/badge/Model-XGBoost-189AB4)](https://xgboost.readthedocs.io/)
[![SHAP](https://img.shields.io/badge/Explainability-SHAP-FF6F00)](https://shap.readthedocs.io/)
[![scikit-learn](https://img.shields.io/badge/ML-scikit--learn-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

End-to-end **geochemical QA/QC audit, stoichiometric filtering, unsupervised lithofacies clustering, weighted XGBoost classification, and SHAP interpretability** on 10 cm Minalyzer ED-XRF drill-core scans across the Chillagoe Cu–Au skarn/breccia system (`Red Dome 997`, `MQ187`, `Mungana 883`, `Mungana 845`).

![High-grade copper-arsenic sulphide drill core from Red Dome 997 T054 at 402.7 m](figures/core_RD997_T054_402_7m.jpg)
*Representative high-grade Cu–S–As sulphide interval from `Red Dome 997`, Tray `T054`, `402.7 m` (scale bar = 5 cm). Note: during the strict QA/QC audit (`Scan_recovery >= 85%`), this specific 10 cm scan (`Scan_recovery = 79.55%`) was excluded from model training so that every training and inference assay meets uniform data hygiene criteria.*

---

## Project Motivation & Geological Context

In copper–arsenic skarn and breccia deposits, **arsenic deportment** drives both metallurgy and environmental risk:
- **Primary Cu–S–As sulphides / sulphosalts** (e.g., enargite, tennantite, chalcopyrite–arsenopyrite) can often be separated via differential froth flotation.
- **Oxidised high-As Cu-oxide / supergene zones** (`molar Cu > molar S`, `As >= 2,000 ppm`) bind arsenic within amorphous Fe/Cu-oxide matrices, creating severe hydrometallurgical and concentrate-penalty hazards.

This portfolio demonstrates a **QA/QC-first applied machine learning workflow**: instead of feeding raw core-scanner outputs straight into XGBoost, we audit the physical and spectral integrity of every assay first, quantify how cleaning overturns spurious anomalies, and use **SHAP beeswarm and partial dependence** (both with and without `Cu` & `As`) to verify that the model learns real ore chemistry rather than scanner artifacts.

---

## 1. Forensic Raw Data Hygiene Audit (`527` Raw → `351` Clean Assays)

Applying uniform QA/QC criteria across all `Cu >= 1.0 wt%` assays (`85% <= Scan_recovery_pct <= 110%`, `LT(secs) >= 3.0 s`, `Sum(measured elements) <= 100 wt%`) uncovered and fixed **six concrete data hygiene defects** (full details in [`reports/data_hygiene_audit_report.md`](reports/data_hygiene_audit_report.md)):

| Defect Found | Root Cause & Impact | Remediation Applied |
| :--- | :--- | :--- |
| **1. Extreme `As` outlier (`471,308 ppm`)** | All **28/28** previously flagged `Mungana 845` Cu-oxide rows had `Scan_recovery < 85%` (`T029 356.0 m`: `4.09%` recovery, `0.43 s` live time; `355.9 m`: `521,141 ppm As`, `6.09%` recovery). | Uniform filter: `85% <= Scan_recovery <= 110%` & `LT >= 3.0 s` (`176` rejected, `351` retained; `9/12` curated `RD-997` positives retained). |
| **2. Impossible mass closure (`> 100 wt%`)** | `9` raw `Mungana 845` rows exceeded `100 wt%` from measured un-oxidised elements alone (up to **`162.8 wt%`** at `T025 336.1 m`). | Hard physical closure filter: `elem_sum_wt <= 100.0 wt%`. |
| **3. ED-XRF `Pb Lα ↔ As Kα` overlap** | `Pb Lα (10.551 keV)` and `As Kα (10.544 keV)` overlap strongly in high-Pb breccias. `12` clean rows carry `Pb >= 10,000 ppm`. | Explicit `Pb_As_Overlap_Flag` retained through inference and visually separated on plots. |
| **4. Dropped sulfur-free (`S < MDL`) oxides** | `Moles_Cu > Moles_S` returned `False` on `S_pct = NaN`, silently hiding **5 pristine `MQ187` High-As Cu-oxide assays** (`Rec ~ 100%`, `LT > 6.1 s`). | Treated `S < MDL` as `Moles_S = 0` for the stoichiometric inequality and marked them as purple/gold diamonds. |
| **5. Train/test BDL imputation shift** | Prior `lrEM` (`RD-997`) vs. multiplicative uniform (`other`) shifted BDL `Na_pct` medians **5.7×** (`0.47%` vs. `2.71%`), created exact `0.0` values, and caused sub-MDL tree splits. | Unified deterministic constant BDL replacement (`min(0.65 * median_MDL, 0.5 * min_observed)`) across all 4 holes. |
| **6. Negative-class sampling variance** | Subsampling 12 random negatives risked dropping hard high-As skarn/oxide negatives in `RD-997`. | Trained on **all `9` clean positives + all `63` clean non-ore rows** (`N = 72`, `scale_pos_weight = 7.0`). |

![Data hygiene audit diagnostics](figures/01_data_hygiene_diagnostics.png)

### Non-ML Stoichiometric Cu-Oxide High-As Filter (`As >= 2,000 ppm` & `molar Cu > S`)

After cleaning, every spurious `Mungana 845` rubble spike disappears (`28 → 0`), peak clean `As` drops from `471,308 ppm` to **`40,057 ppm`**, and **5 genuine `S < MDL` Cu-oxides** in `MQ187` are recovered (`50` total clean flagged assays: `Mungana 883: 32`, `MQ187: 15`, `Red Dome 997: 3`, `Mungana 845: 0`).

![Clean downhole Cu-oxide High-As filter](figures/02_downhole_cu_oxide_high_as.png)

---

## 2. Unsupervised Clustering, Weighted XGBoost & SHAP Interpretability

### Model Summary (Clean Post-Hygiene Pipeline)

| Model | Features | Train Set (`RD-997`) | 5-Fold CV ROC AUC | PR AUC | Accuracy | Predictions |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Cross-Deposit XGBoost** | 8 shared elements | `9` pos vs. `63` neg (`spw=7.0`) | **`0.9965`** | `0.9798` | **`97.22%`** | `5 / 277` regional hits (**3 clean** `Mungana 883`, **2 Pb–As flagged** `MQ187`, `0` `Mungana 845`) |
| **`RD-997` Full Chemistry** | 9 elements (`+Mo_ppm`) | `9` pos vs. `63` neg (`spw=7.0`) | **`0.9947`** | `0.9722` | **`97.22%`** | `11 / 74` (`9/9` curated positives recalled) |
| **`RD-997` Proxy (No `Cu` & `As`)** | 7 proxy elements | `9` pos vs. `63` neg (`spw=7.0`) | **`0.8501`** | `0.4516` | **`88.89%`** | `12 / 74` (`9/9` curated positives recalled) |

![Clean XGBoost cross-validation evaluation and gain importance](figures/06_xgboost_cv_evaluation.png)

### Regional SHAP Attribution (`N = 277` Clean Assays)

Mean `|SHAP|` rankings are virtually identical between the training hole (`RD-997`) and unseen regional cores (`MQ187`, `Mungana 883`, `Mungana 845`), confirming strong physical generalization: **`As_ppm` (`1.77` / `1.75`) > `S_pct` (`1.33` / `1.43`) > `Cu_pct` (`1.18` / `1.22`)**.

![Regional SHAP beehive diagram across 277 clean assays](figures/09_regional_shap_beehive.png)

![Regional SHAP validation and downhole architecture](figures/11_regional_shap_validation_downhole.png)

> **Metallurgical / QA/QC Caution**: The two flagged hits in `MQ187` (`T105`, `535.3 m` and `535.5 m`) contain **`~8.7 wt% Pb`**, triggering `Pb_As_Overlap_Flag = True` (`Pb Lα ↔ As Kα` overlap). Laboratory ICP-MS / ICP-OES confirmation is required before interpreting reported `As` there as pure Cu-sulphosalt. By contrast, **`Mungana 883` (`882.2–882.4 m`, `n = 3`)** is completely free of Pb interference (`Cu = 8.52–12.48 wt%`, `As = 9,290–40,057 ppm`).

---

## 3. Characterising the `(High Cu, High As)` Cluster Without `Cu` & `As`

Omitting `Cu_pct` and `As_ppm` forces XGBoost (`RD-997`, `N = 74`) to identify the ore cluster strictly from co-genetic pathfinders and host-rock alteration chemistry:

![SHAP beeswarm for 7-element proxy model omitting Cu and As](figures/14_rd997_shap_beeswarm_7elem_no_Cu_As.png)

![SHAP partial dependence curves for all 7 proxy elements](figures/15_rd997_shap_partial_dependence_7elem_no_Cu_As.png)

**Key Proxy Signature (Mean `|SHAP|`)**:
1. **`S_pct` (`2.4031`, positive, split `~3.27 wt%`)** — primary discriminator separating sulfidic/sulphosalt ore from low-S Cu-oxides/carbonates.
2. **`Fe_pct` (`0.3848`, positive window, split `~15.01 wt%`)** — Fe-bearing calc-silicate/sulfide gangue vs. Fe-poor calcite/marble.
3. **`Mo_ppm` (`0.2506`, positive, split `~560 ppm`)** — co-genetic Cu–As–Mo endoskarn pathfinder.
4. **`Ca_pct` (`0.1999`, inverse, split `~12.85 wt%`)** — dilutes ore in barren massive calcite/marble.
5. **`K_pct` (`0.1802`, inverse, split `~0.0119 wt%`)** — separates K-depleted ore from potassic hornfels.
6. **`Na_pct` (`0.1572`, inverse, genuine above-MDL split `~3.265 wt%`)** — cleanly isolates barren albite-altered intrusive rock (`Na > 3.27 wt%`) with zero sub-MDL noise!
7. **`Mn_ppm` (`0.1114`, split `~1,070 ppm`)** — manganoan skarn gangue refinement.

---

## Quickstart

```bash
git clone <your-repo-url>
cd chillagoe-sulphosalt-xgboost-shap
pip install -r requirements.txt

# Re-run all 6 stages end-to-end from bundled clean QA/QC tables
python src/run_pipeline.py

# Optional: rebuild clean CSVs from external raw Minalyzer XRF scans
python src/01_data_hygiene_audit.py --raw-dir /path/to/raw_csvs
```

Open the interactive notebooks:
- [`notebooks/01_High_As_Cu_Sulph_Training_XGBoost.ipynb`](notebooks/01_High_As_Cu_Sulph_Training_XGBoost.ipynb) — weighted training, 5-fold CV, and cross-deposit predictions.
- [`notebooks/02_Regional_Drillcores_XGBoost_SHAP.ipynb`](notebooks/02_Regional_Drillcores_XGBoost_SHAP.ipynb) — regional SHAP beeswarm, per-drillhole comparisons, and Pb–As overlap diagnostics.

---

## Repository Structure

```text
chillagoe-sulphosalt-xgboost-shap/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── data/
│   ├── clean/          # QA/QC-cleaned tables (raw BDL, constant-imputed, clusters, depth limits)
│   └── outputs/        # Rejected-row log, oxide filter CSV, model predictions & SHAP values
├── src/
│   ├── 01_data_hygiene_audit.py
│   ├── 02_stoichiometric_oxide_filter.py
│   ├── 03_hierarchical_clustering_rd997.py
│   ├── 04_train_xgboost_and_predict.py
│   ├── 05_shap_beehive_analysis.py
│   ├── 06_shap_partial_dependence_rd997.py
│   └── run_pipeline.py
├── notebooks/
│   ├── 01_High_As_Cu_Sulph_Training_XGBoost.ipynb
│   └── 02_Regional_Drillcores_XGBoost_SHAP.ipynb
├── models/             # Serialized XGBoost JSON models (8-elem, 9-elem, 7-elem proxy)
├── figures/            # All 17 publication-ready diagnostic, clustering, SHAP & PDP plots + core photo
└── reports/
    └── data_hygiene_audit_report.md
```

---

## Additional Figures Gallery

| Stage | Figure |
| :--- | :--- |
| Clean Cu:S molar ratio & As profiles | [`figures/03_downhole_cu_s_molar_ratio_as.png`](figures/03_downhole_cu_s_molar_ratio_as.png) |
| RD-997 Ward dendrogram & cluster profiles | [`figures/04_rd997_hierarchical_dendrogram.png`](figures/04_rd997_hierarchical_dendrogram.png) · [`figures/05_rd997_cluster_profiles.png`](figures/05_rd997_cluster_profiles.png) |
| Regional downhole XGBoost predictions | [`figures/07_xgboost_regional_downhole_predictions.png`](figures/07_xgboost_regional_downhole_predictions.png) |
| RD-997 8-elem & per-drillhole SHAP beeswarms | [`figures/08_rd997_shap_beehive_8elem.png`](figures/08_rd997_shap_beehive_8elem.png) · [`figures/10_regional_shap_by_drillcore.png`](figures/10_regional_shap_by_drillcore.png) |
| RD-997 9-elem SHAP & partial dependence | [`figures/12_rd997_shap_beeswarm_9elem.png`](figures/12_rd997_shap_beeswarm_9elem.png) · [`figures/13_rd997_shap_partial_dependence_9elem.png`](figures/13_rd997_shap_partial_dependence_9elem.png) |
| 1D ICE & 2D joint PDP (No Cu & As) | [`figures/16_rd997_2d_pdp_ice_7elem_no_Cu_As.png`](figures/16_rd997_2d_pdp_ice_7elem_no_Cu_As.png) |

---

## License

Released under the [MIT License](LICENSE).
