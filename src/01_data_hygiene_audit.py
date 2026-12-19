"""
Stage 01 — Raw Data Hygiene Audit & QA/QC Diagnostic Figure.

Usage:
  Standalone (uses bundled clean + rejected tables):
    python src/01_data_hygiene_audit.py

  From external raw Minalyzer XRF CSVs (rebuilds data/clean/* from scratch):
    python src/01_data_hygiene_audit.py --raw-dir /path/to/raw_csvs
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
CLEAN_DIR = REPO_ROOT / "data" / "clean"
OUTPUT_DIR = REPO_ROOT / "data" / "outputs"
FIG_DIR = REPO_ROOT / "figures"

NA_VALS = ["NA", "ND", "BDL", "na", "nd", "bdl", "<BDL", "<ND", "N/A", "n/a"]
ELEM_PCT_SCALES = {
    "Na_pct": 1.0,
    "Si_pct": 1.0,
    "S_pct": 1.0,
    "Cl_pct": 1.0,
    "K_pct": 1.0,
    "Ca_pct": 1.0,
    "Mn_ppm": 1e-4,
    "Fe_pct": 1.0,
    "Cu_pct": 1.0,
    "As_ppm": 1e-4,
    "Zr_ppm": 1e-4,
    "Ba_ppm": 1e-4,
    "Pb_ppm": 1e-4,
}
SHARED_ELEMS = ["Na_pct", "S_pct", "K_pct", "Ca_pct", "Mn_ppm", "Fe_pct", "As_ppm", "Cu_pct"]
ELEM_MDL_PAIRS = [
    ("Na_pct", "Na_MDL_pct"),
    ("S_pct", "S_MDL_pct"),
    ("K_pct", "K_MDL_pct"),
    ("Ca_pct", "Ca_MDL_pct"),
    ("Mn_ppm", "Mn_MDL_ppm"),
    ("Fe_pct", "Fe_MDL_pct"),
    ("As_ppm", "As_MDL_ppm"),
    ("Mo_ppm", "Mo_MDL_ppm"),
]


def plot_diagnostics(df_clean_raw: pd.DataFrame, df_rejected: pd.DataFrame, out_png: Path) -> None:
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]

    fig, axes = plt.subplots(2, 2, figsize=(16.5, 11.5))

    # Panel A: Scan Recovery vs As_ppm
    ax = axes[0, 0]
    rej_plot = df_rejected.dropna(subset=["As_ppm", "Scan_recovery_pct"])
    cln_plot = df_clean_raw.dropna(subset=["As_ppm", "Scan_recovery_pct"])
    ax.scatter(
        cln_plot["Scan_recovery_pct"], cln_plot["As_ppm"],
        c="#2980b9", s=45, alpha=0.75, edgecolor="black", linewidth=0.3,
        label=f"Retained Clean (n={len(cln_plot)})",
    )
    ax.scatter(
        rej_plot["Scan_recovery_pct"], rej_plot["As_ppm"],
        c="#e74c3c", marker="X", s=65, alpha=0.85, edgecolor="black", linewidth=0.35,
        label=f"Rejected QA/QC Fail (n={len(rej_plot)})",
    )
    ax.axvline(85.0, color="#c0392b", linestyle="--", linewidth=1.6, label="Min Scan Recovery = 85%")
    ax.axvline(110.0, color="#7f8c8d", linestyle=":", linewidth=1.4, label="Max Scan Recovery = 110%")
    for depth_lbl, dx, dy, ha in [(355.9, 32, 6, "left"), (356.0, 32, -32, "left")]:
        row_m = df_rejected[(df_rejected["DDH_name"] == "Mungana 845") & (df_rejected["From_m"] == depth_lbl)]
        if len(row_m) == 1:
            r = row_m.iloc[0]
            ax.annotate(
                f"M845 {r['From_m']:.1f} m\nAs={int(r['As_ppm']):,} ppm\nRec={r['Scan_recovery_pct']:.1f}%, LT={r['LT(secs)']:.2f}s",
                xy=(r["Scan_recovery_pct"], r["As_ppm"]), xytext=(dx, dy), textcoords="offset points",
                fontsize=7.8, ha=ha, va="center",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#fdebd0", edgecolor="#c0392b", lw=0.8),
                arrowprops=dict(arrowstyle="->", lw=0.9, color="#c0392b"),
            )
    ax.set_yscale("log")
    ax.set_xlabel("Scan Recovery (%)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("As (ppm, log scale)", fontsize=10.5, fontweight="bold")
    ax.set_title("A. Root Cause of As Outliers: Low Scan Recovery & Short LT", fontsize=11.5, fontweight="bold")
    ax.legend(loc="lower right", frameon=True, fontsize=8.5)
    ax.grid(True, linestyle=":", alpha=0.6)

    # Panel B: Mass Closure vs Scan Recovery
    ax = axes[0, 1]
    ax.scatter(
        df_clean_raw["Scan_recovery_pct"], df_clean_raw["elem_sum_wt"],
        c="#27ae60", s=45, alpha=0.75, edgecolor="black", linewidth=0.3,
        label=f"Retained Clean (n={len(df_clean_raw)})",
    )
    ax.scatter(
        df_rejected["Scan_recovery_pct"], df_rejected["elem_sum_wt"],
        c="#e74c3c", marker="X", s=60, alpha=0.85, edgecolor="black", linewidth=0.35,
        label=f"Rejected QA/QC Fail (n={len(df_rejected)})",
    )
    ax.axhline(100.0, color="#8e44ad", linestyle="--", linewidth=1.7, label="100 wt% Physical Closure Limit")
    ax.axvline(85.0, color="#c0392b", linestyle="--", linewidth=1.5, label="Scan Recovery = 85%")
    top_sum = df_rejected.sort_values("elem_sum_wt", ascending=False).iloc[0]
    ax.annotate(
        f"M845 {top_sum['From_m']:.1f} m: {top_sum['elem_sum_wt']:.1f} wt%\n(Pb=93%, As=31%, Cu=29%)",
        xy=(top_sum["Scan_recovery_pct"], top_sum["elem_sum_wt"]), xytext=(-18, -2), textcoords="offset points",
        fontsize=8, ha="right", va="center",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#f5eef8", edgecolor="#8e44ad", lw=0.8),
        arrowprops=dict(arrowstyle="->", lw=0.9, color="#8e44ad"),
    )
    ax.set_xlabel("Scan Recovery (%)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Sum of Measured Elements (wt%)", fontsize=10.5, fontweight="bold")
    ax.set_title("B. Mass Closure Audit (9 Raw Rows > 100 wt%, All Mungana 845)", fontsize=11.5, fontweight="bold")
    ax.legend(loc="upper right", frameon=True, fontsize=8.5)
    ax.grid(True, linestyle=":", alpha=0.6)

    # Panel C: Pb-As Spectral Interference Zone
    ax = axes[1, 0]
    both_cln = df_clean_raw.dropna(subset=["Pb_ppm", "As_ppm"])
    both_rej = df_rejected.dropna(subset=["Pb_ppm", "As_ppm"])
    ax.scatter(
        both_rej["Pb_ppm"], both_rej["As_ppm"],
        c="#bdc3c7", marker="X", s=45, alpha=0.65, edgecolor="#7f8c8d", linewidth=0.3,
        label=f"Rejected Rows w/ Pb & As (n={len(both_rej)})",
    )
    cln_no_ov = both_cln[~both_cln["Pb_As_Overlap_Flag"].astype(bool)]
    cln_ov = both_cln[both_cln["Pb_As_Overlap_Flag"].astype(bool)]
    ax.scatter(
        cln_no_ov["Pb_ppm"], cln_no_ov["As_ppm"],
        c="#2980b9", s=55, alpha=0.85, edgecolor="black", linewidth=0.35,
        label=f"Clean, Pb < 10,000 ppm (n={len(cln_no_ov)})",
    )
    ax.scatter(
        cln_ov["Pb_ppm"], cln_ov["As_ppm"],
        c="#f39c12", marker="D", s=75, alpha=0.95, edgecolor="black", linewidth=0.7,
        label=f"Clean, Pb-As Overlap Flagged (n={len(cln_ov)})",
    )
    ax.axvline(10000.0, color="#d35400", linestyle="--", linewidth=1.6, label="Pb = 10,000 ppm (1 wt%) Overlap Flag")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Pb (ppm, log scale)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("As (ppm, log scale)", fontsize=10.5, fontweight="bold")
    ax.set_title("C. ED-XRF Pb Lα (10.551 keV) ↔ As Kα (10.544 keV) Interference", fontsize=11.5, fontweight="bold")
    ax.legend(loc="lower right", frameon=True, fontsize=8.5)
    ax.grid(True, linestyle=":", alpha=0.6)

    # Panel D: Retention Breakdown
    ax = axes[1, 1]
    holes_order = ["MQ187", "Mungana 845", "Red Dome 997", "Mungana 883"]
    ret_counts = [int((df_clean_raw["DDH_name"] == h).sum()) for h in holes_order]
    rej_counts = [int((df_rejected["DDH_name"] == h).sum()) for h in holes_order]
    x = np.arange(len(holes_order))
    ax.bar(x, ret_counts, width=0.58, color="#2ecc71", edgecolor="black", label=f"Retained Clean (Total={sum(ret_counts)})")
    ax.bar(x, rej_counts, width=0.58, bottom=ret_counts, color="#e74c3c", edgecolor="black", label=f"Rejected QA/QC (Total={sum(rej_counts)})")
    for i, (rc, jc) in enumerate(zip(ret_counts, rej_counts)):
        tot = rc + jc
        ax.text(i, tot + 5, f"{rc}/{tot}\n({rc/tot*100:.0f}% kept)", ha="center", va="bottom", fontsize=9.2, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(holes_order, fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Number of Assays (Cu ≥ 1.0 wt%)", fontsize=10.5, fontweight="bold")
    ax.set_ylim(0, max(r + j for r, j in zip(ret_counts, rej_counts)) * 1.18)
    ax.set_title("D. QA/QC Retention Breakdown per Drillhole (Cu ≥ 1.0%)", fontsize=11.5, fontweight="bold")
    ax.legend(loc="upper right", frameon=True, fontsize=9)
    ax.grid(True, axis="y", linestyle=":", alpha=0.6)

    total_raw = len(df_clean_raw) + len(df_rejected)
    plt.suptitle(
        f"Raw Minalyzer XRF Data Hygiene Audit — Cu ≥ 1.0 wt% Assays (N = {total_raw} Raw → N = {len(df_clean_raw)} Clean, {len(df_rejected)} Rejected)",
        fontsize=14, fontweight="bold", y=1.01,
    )
    plt.tight_layout()
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close()


def rebuild_from_raw(raw_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw_merged = raw_dir / "merged_filtered_elements_Cu_pct.csv"
    raw_rd997 = raw_dir / "Red Dome 997_10cm_Intervals-Calibrated.csv"
    if not raw_merged.exists() or not raw_rd997.exists():
        raise FileNotFoundError(f"Expected raw files not found in: {raw_dir}")

    df_raw = pd.read_csv(raw_merged, low_memory=False)
    df_raw = df_raw.drop(columns=[c for c in df_raw.columns if c.startswith("Unnamed:")], errors="ignore")
    for c in [c for c in df_raw.columns if c not in ["Tray_name", "DDH_name"]]:
        df_raw[c] = pd.to_numeric(df_raw[c], errors="coerce")

    hole_limits = {
        ddh: {"From_m": float(g["From_m"].min()), "To_m": float(g["To_m"].max()), "raw_n": int(len(g))}
        for ddh, g in df_raw.groupby("DDH_name")
    }
    (CLEAN_DIR / "drillhole_depth_limits.json").write_text(json.dumps(hole_limits, indent=2), encoding="utf-8")

    df_mo = pd.read_csv(raw_rd997, header=8, low_memory=False, na_values=NA_VALS)
    df_mo = df_mo.replace(r"^\s*(NA|ND|BDL|na|nd|bdl|<BDL|<ND|N/A|n/a)\s*$", np.nan, regex=True)
    for c in ["From_m", "Mo_ppm", "Mo_2SE_ppm", "Mo_MDL_ppm"]:
        df_mo[c] = pd.to_numeric(df_mo[c], errors="coerce")
    df_mo["From_m_key"] = df_mo["From_m"].round(4)
    df_mo["DDH_name"] = "Red Dome 997"
    df_raw["From_m_key"] = df_raw["From_m"].round(4)
    df_raw = df_raw.merge(
        df_mo[["DDH_name", "Tray_name", "From_m_key", "Mo_ppm", "Mo_2SE_ppm", "Mo_MDL_ppm"]].drop_duplicates(
            subset=["DDH_name", "Tray_name", "From_m_key"]
        ),
        on=["DDH_name", "Tray_name", "From_m_key"],
        how="left",
    ).drop(columns=["From_m_key"])

    df_raw["elem_sum_wt"] = sum(df_raw[c].fillna(0.0) * s for c, s in ELEM_PCT_SCALES.items() if c in df_raw.columns)
    df_cu1 = df_raw[df_raw["Cu_pct"] >= 1.0].copy().reset_index(drop=True)

    pos_keys = set()
    cur_pos_file = CLEAN_DIR / "cluster1_sulphosalts_train_high_As_clean.csv"
    if cur_pos_file.exists():
        p = pd.read_csv(cur_pos_file)
        pos_keys = set(zip(p["Tray_name"], p["From_m"].round(4)))
    df_cu1["Is_Curated_Positive"] = [
        1 if (ddh == "Red Dome 997" and (t, round(f, 4)) in pos_keys) else 0
        for ddh, t, f in zip(df_cu1["DDH_name"], df_cu1["Tray_name"], df_cu1["From_m"])
    ]

    reject_mask = (
        df_cu1["Scan_recovery_pct"].isna()
        | (df_cu1["Scan_recovery_pct"] < 85.0)
        | (df_cu1["Scan_recovery_pct"] > 110.0)
        | df_cu1["LT(secs)"].isna()
        | (df_cu1["LT(secs)"] < 3.0)
        | (df_cu1["elem_sum_wt"] > 100.0)
    )
    df_rejected = df_cu1[reject_mask].copy()
    df_clean_raw = df_cu1[~reject_mask].copy().reset_index(drop=True)
    df_clean_raw["S_BDL_Flag"] = df_clean_raw["S_pct"].isna()
    df_clean_raw["As_BDL_Flag"] = df_clean_raw["As_ppm"].isna()
    df_clean_raw["Pb_As_Overlap_Flag"] = df_clean_raw["Pb_ppm"].fillna(0.0) >= 10000.0
    df_clean_raw["Low_Comp_Flag"] = df_clean_raw["Comp(c/s)"].fillna(0.0) < 100.0

    # Deterministic constant BDL imputation
    df_clean_imp = df_clean_raw.copy()
    for val_col, mdl_col in ELEM_MDL_PAIRS:
        med_mdl = float(df_clean_raw[mdl_col].median())
        min_obs = float(df_clean_raw[val_col].min())
        const_imp = round(min(0.65 * med_mdl, 0.5 * min_obs), 6)
        df_clean_imp.loc[df_clean_raw[val_col].isna(), val_col] = const_imp

    df_rejected.sort_values(["DDH_name", "From_m"]).to_csv(OUTPUT_DIR / "data_hygiene_rejected_rows.csv", index=False)
    df_clean_raw.sort_values(["DDH_name", "From_m"]).to_csv(CLEAN_DIR / "all_drillcores_Cu_1pct_clean_raw_bdl.csv", index=False)
    df_clean_imp.sort_values(["DDH_name", "From_m"]).to_csv(CLEAN_DIR / "all_drillcores_Cu_1pct_clean_imputed.csv", index=False)
    df_other = df_clean_imp[df_clean_imp["DDH_name"] != "Red Dome 997"].drop(
        columns=["Mo_ppm", "Mo_2SE_ppm", "Mo_MDL_ppm", "Is_Curated_Positive"], errors="ignore"
    )
    df_other.sort_values(["DDH_name", "From_m"]).to_csv(CLEAN_DIR / "Cu_pct_other_drillcores_clean.csv", index=False)
    df_rd = df_clean_imp[df_clean_imp["DDH_name"] == "Red Dome 997"].sort_values("From_m").reset_index(drop=True)
    df_rd.to_csv(CLEAN_DIR / "RD_997_Cu_1_pct_clean_imputed.csv", index=False)
    return df_clean_raw, df_rejected


def main() -> None:
    parser = argparse.ArgumentParser(description="QA/QC data hygiene audit and diagnostic plot.")
    parser.add_argument("--raw-dir", type=Path, default=None, help="Optional path to external raw Minalyzer XRF CSVs.")
    args = parser.parse_args()

    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("STAGE 01 — DATA HYGIENE AUDIT & DIAGNOSTIC SUMMARY")
    print("=" * 80)

    if args.raw_dir is not None:
        print(f"Rebuilding clean tables from raw directory: {args.raw_dir}")
        df_clean_raw, df_rejected = rebuild_from_raw(args.raw_dir)
    else:
        print("Running standalone from bundled clean and rejected QA/QC tables.")
        df_clean_raw = pd.read_csv(CLEAN_DIR / "all_drillcores_Cu_1pct_clean_raw_bdl.csv")
        df_rejected = pd.read_csv(OUTPUT_DIR / "data_hygiene_rejected_rows.csv")

    out_png = FIG_DIR / "01_data_hygiene_diagnostics.png"
    plot_diagnostics(df_clean_raw, df_rejected, out_png)
    print(f"Clean assays: {len(df_clean_raw)} | Rejected: {len(df_rejected)}")
    print(f"Breakdown (clean): {df_clean_raw['DDH_name'].value_counts().to_dict()}")
    print(f"Saved diagnostic figure: {out_png.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
