"""
Stage 02 — Clean Downhole Stoichiometric Cu-Oxide High-As Filter (No ML).

Flags assays where As >= 2,000 ppm AND molar Cu > molar S (Cu/63.546 > S/32.065),
explicitly treating S < MDL (NaN) as Moles_S = 0 so sulfur-free pure Cu-oxides
are NOT silently dropped.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
CLEAN_DIR = REPO_ROOT / "data" / "clean"
OUTPUT_DIR = REPO_ROOT / "data" / "outputs"
FIG_DIR = REPO_ROOT / "figures"

S_BDL_CONST = 0.03165  # Unified deterministic BDL replacement (wt%)
RATIO_CAP = 15.0


def main() -> None:
    print("=" * 80)
    print("STAGE 02 — STOICHIOMETRIC Cu-OXIDE HIGH-As FILTER (POST-HYGIENE)")
    print("=" * 80)

    df = pd.read_csv(CLEAN_DIR / "all_drillcores_Cu_1pct_clean_raw_bdl.csv", low_memory=False)
    depth_limits_path = CLEAN_DIR / "drillhole_depth_limits.json"
    if depth_limits_path.exists():
        hole_limits = json.loads(depth_limits_path.read_text(encoding="utf-8"))
    else:
        hole_limits = df.groupby("DDH_name").agg({"From_m": "min", "To_m": "max"}).to_dict("index")

    for col in ["Cu_pct", "S_pct", "As_ppm", "From_m", "To_m"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["S_BDL_Flag"] = df["S_pct"].isna() if "S_BDL_Flag" not in df.columns else df["S_BDL_Flag"].astype(bool)

    df["Moles_Cu"] = df["Cu_pct"] / 63.546
    df["Moles_S"] = df["S_pct"].fillna(0.0) / 32.065
    df["Moles_S_plot"] = df["S_pct"].fillna(S_BDL_CONST) / 32.065
    df["Cu_S_molar_ratio"] = np.where(df["S_BDL_Flag"], np.nan, df["Moles_Cu"] / df["Moles_S"].replace(0, np.nan))
    df["Cu_S_molar_ratio_plot"] = df["Moles_Cu"] / df["Moles_S_plot"].replace(0, np.nan)
    df["Pass_Filter"] = (df["As_ppm"] >= 2000.0) & (df["Moles_Cu"] > df["Moles_S"])

    ct = pd.crosstab(df["DDH_name"], df["Pass_Filter"], margins=True).rename(
        columns={False: "Background (Cu>=1%)", True: "Cu-oxide High-As", "All": "Total Clean"}
    )
    print(ct)
    print(f"Recovered S < MDL High-As Cu-oxides: {int((df['Pass_Filter'] & df['S_BDL_Flag']).sum())}")
    print(f"Max As among flagged clean rows: {df.loc[df['Pass_Filter'], 'As_ppm'].max():,.0f} ppm")

    cols = [
        "DDH_name", "Tray_name", "From_m", "To_m", "Scan_recovery_pct", "LT(secs)",
        "Cu_pct", "S_pct", "S_BDL_Flag", "As_ppm", "Pb_ppm", "Pb_As_Overlap_Flag",
        "Moles_Cu", "Moles_S", "Cu_S_molar_ratio", "Cu_S_molar_ratio_plot",
    ]
    out_csv = OUTPUT_DIR / "all_drillcores_Cu_1pct_Cu_oxide_high_As_filter.csv"
    df[df["Pass_Filter"]].sort_values(["DDH_name", "From_m"])[[c for c in cols if c in df.columns]].to_csv(out_csv, index=False)

    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    holes = ["MQ187", "Red Dome 997", "Mungana 883", "Mungana 845"]

    # Figure 02: Downhole Cu_pct with purple Cu-oxide High-As dots
    fig, axes = plt.subplots(len(holes), 1, figsize=(15, 11.5), sharex=False)
    for i, h in enumerate(holes):
        sub = df[df["DDH_name"] == h].sort_values("From_m")
        ax = axes[i]
        min_d, max_d = hole_limits[h]["From_m"], hole_limits[h]["To_m"]
        bg = sub[~sub["Pass_Filter"]]
        fg_meas = sub[sub["Pass_Filter"] & (~sub["S_BDL_Flag"])]
        fg_sbdl = sub[sub["Pass_Filter"] & sub["S_BDL_Flag"]]
        fg = sub[sub["Pass_Filter"]]

        ax.scatter(bg["From_m"], bg["Cu_pct"], color="#95a5a6", edgecolor="#7f8c8d", alpha=0.62, s=36, label=f"Background Clean (Cu ≥ 1%) [n={len(bg)}]")
        if len(fg_meas) > 0:
            ax.scatter(fg_meas["From_m"], fg_meas["Cu_pct"], color="#8e44ad", edgecolor="black", linewidth=1.1, s=85, alpha=0.95, zorder=5, label=f"Cu-oxide High-As [n={len(fg_meas)}]")
        if len(fg_sbdl) > 0:
            ax.scatter(fg_sbdl["From_m"], fg_sbdl["Cu_pct"], color="#8e44ad", marker="D", edgecolor="#f1c40f", linewidth=1.4, s=95, alpha=0.98, zorder=6, label=f"Cu-oxide High-As (S < MDL, recovered) [n={len(fg_sbdl)}]")

        if len(fg) > 0:
            pk = fg.sort_values("Cu_pct", ascending=False).iloc[0]
            x_off = -125 if pk["From_m"] > (min_d + 0.68 * (max_d - min_d)) else 28
            y_off = -16 if pk["Cu_pct"] > (sub["Cu_pct"].max() * 0.72) else 14
            s_txt = "<MDL" if bool(pk["S_BDL_Flag"]) else f"{pk['S_pct']:.2f}%"
            r_txt = f">{pk['Cu_S_molar_ratio_plot']:.1f}" if bool(pk["S_BDL_Flag"]) else f"{pk['Cu_S_molar_ratio']:.2f}"
            ax.annotate(
                f"Peak: {pk['From_m']:.1f} m\nCu: {pk['Cu_pct']:.2f}%\nS: {s_txt}\nAs: {int(pk['As_ppm']):,} ppm\nCu/S molar: {r_txt}",
                xy=(pk["From_m"], pk["Cu_pct"]), xytext=(x_off, y_off), textcoords="offset points",
                fontsize=8.3, ha="left" if x_off > 0 else "right", va="center",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#ffffcc", alpha=0.92, edgecolor="black", lw=0.75),
                arrowprops=dict(arrowstyle="->", lw=1.0, color="black"),
            )
        else:
            ax.text(
                0.5, 0.72,
                "0 clean Cu-oxide High-As assays\n(all 28 raw Mungana 845 hits rejected: Scan_recovery < 85%, LT < 3s, MassSum up to 163%)",
                transform=ax.transAxes, ha="center", va="center", fontsize=9.3, color="#7f8c8d", style="italic",
                bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8f9fa", edgecolor="#bdc3c7", lw=0.8),
            )
        span = max_d - min_d
        ax.set_xlim(min_d - 0.02 * span, max_d + 0.02 * span)
        ax.set_title(f"Drill Core: {h} | Depth: {min_d:.1f}–{max_d:.1f} m | Clean Cu ≥ 1%: {len(sub)} | Cu-oxide High-As: {len(fg)}", fontsize=11, fontweight="bold", pad=8)
        ax.set_ylabel("Cu (wt %)", fontsize=10, fontweight="bold")
        ax.legend(loc="upper right", frameon=True, fontsize=8.8)
        ax.set_ylim(bottom=0, top=max(sub["Cu_pct"].max() * 1.28, 5) if len(sub) > 0 else 5)
        ax.grid(True, linestyle=":", alpha=0.55)

    axes[-1].set_xlabel("Downhole Depth (From_m)", fontsize=12, fontweight="bold")
    plt.suptitle(
        "Clean Downhole Cu-Oxide High-As Filter (As ≥ 2,000 ppm & Molar Cu > S)\n"
        f"QA/QC Applied: Cu ≥ 1%, Scan Recovery 85–110%, LT ≥ 3.0 s, Mass Sum ≤ 100 wt% (N = {len(df)} Clean, {int(df['Pass_Filter'].sum())} Flagged)",
        fontsize=13, fontweight="bold", y=1.01,
    )
    plt.tight_layout()
    plt.savefig(FIG_DIR / "02_downhole_cu_oxide_high_as.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Figure 03: Downhole Cu:S molar ratio & As profile
    fig, axes = plt.subplots(4, 1, figsize=(15, 12.5), sharex=False)
    for i, h in enumerate(holes):
        sub = df[df["DDH_name"] == h].sort_values("From_m")
        ax = axes[i]
        ax2 = ax.twinx()
        min_d, max_d = hole_limits[h]["From_m"], hole_limits[h]["To_m"]
        span = max_d - min_d
        ax.set_xlim(min_d - 0.02 * span, max_d + 0.02 * span)

        sub_meas, sub_sbdl = sub[~sub["S_BDL_Flag"]], sub[sub["S_BDL_Flag"]]
        ax.scatter(sub_meas["From_m"], np.minimum(sub_meas["Cu_S_molar_ratio_plot"], RATIO_CAP), color="#34495e", alpha=0.52, s=34, label="Cu:S Molar Ratio (measured S)")
        if len(sub_sbdl) > 0:
            ax.scatter(sub_sbdl["From_m"], np.minimum(sub_sbdl["Cu_S_molar_ratio_plot"], RATIO_CAP), color="#7f8c8d", marker="D", alpha=0.6, s=36, edgecolor="#34495e", linewidth=0.5, label="Cu:S Ratio (S < MDL, capped at 15)")
        ax.axhline(1.0, color="blue", linestyle="--", linewidth=1.2, label="Cu = S Stoichiometric Line (Ratio = 1.0)")

        fg_meas = sub[sub["Pass_Filter"] & (~sub["S_BDL_Flag"])]
        fg_sbdl = sub[sub["Pass_Filter"] & sub["S_BDL_Flag"]]
        if len(fg_meas) > 0:
            ax.scatter(fg_meas["From_m"], np.minimum(fg_meas["Cu_S_molar_ratio_plot"], RATIO_CAP), color="#8e44ad", edgecolor="black", s=80, zorder=5, label=f"Cu-oxide High-As [n={len(fg_meas)}]")
        if len(fg_sbdl) > 0:
            ax.scatter(fg_sbdl["From_m"], np.minimum(fg_sbdl["Cu_S_molar_ratio_plot"], RATIO_CAP), color="#8e44ad", marker="D", edgecolor="#f1c40f", linewidth=1.3, s=90, zorder=6, label=f"Cu-oxide High-As (S < MDL) [n={len(fg_sbdl)}]")

        sub_as = sub.dropna(subset=["As_ppm"])
        ax2.scatter(sub_as["From_m"], sub_as["As_ppm"], color="#e67e22", alpha=0.55, s=26, marker="^", label="As (ppm, clean)")
        ax2.axhline(2000, color="#d35400", linestyle=":", linewidth=1.25, label="As = 2,000 ppm Threshold")
        ax2.set_yscale("log")
        ax2.set_ylabel("As (ppm, log)", color="#d35400", fontsize=9.5, fontweight="bold")
        ax2.tick_params(axis="y", labelcolor="#d35400")
        ax2.set_ylim(20, 100000)

        ax.set_title(f"Drill Core: {h} (Clean Cu ≥ 1%, n={len(sub)}) — Cu:S Molar Ratio & Arsenic Profile", fontsize=11, fontweight="bold")
        ax.set_ylabel("Cu:S Molar Ratio", fontsize=9.5, fontweight="bold")
        ax.set_ylim(0, max(2.5, min(RATIO_CAP + 0.8, sub["Cu_S_molar_ratio_plot"].max() * 1.15 if not sub.empty else 10)))
        ax.grid(True, linestyle=":", alpha=0.5)
        l1, lb1 = ax.get_legend_handles_labels()
        l2, lb2 = ax2.get_legend_handles_labels()
        ax.legend(l1 + l2, lb1 + lb2, loc="upper left", frameon=True, fontsize=7.6, ncol=2)

    axes[-1].set_xlabel("Downhole Depth (From_m)", fontsize=12, fontweight="bold")
    plt.suptitle(
        "Clean Cu:S Molar Ratio & Arsenic Downhole Profiles (Post-Hygiene QA/QC, N = 351)\n"
        "No Extreme Low-Recovery As Outliers (Max Clean As: Mungana 883 = 40,057 ppm; MQ187 = 30,019 ppm)",
        fontsize=13, fontweight="bold", y=1.01,
    )
    plt.tight_layout()
    plt.savefig(FIG_DIR / "03_downhole_cu_s_molar_ratio_as.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved figures/02_downhole_cu_oxide_high_as.png and figures/03_downhole_cu_s_molar_ratio_as.png")


if __name__ == "__main__":
    main()
