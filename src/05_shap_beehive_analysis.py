"""
Stage 05 — SHAP Beehive Interpretability on Clean RD-997 (N=74) and Regional Cores (N=277).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from xgboost import XGBClassifier

REPO_ROOT = Path(__file__).resolve().parent.parent
CLEAN_DIR = REPO_ROOT / "data" / "clean"
OUTPUT_DIR = REPO_ROOT / "data" / "outputs"
MODEL_DIR = REPO_ROOT / "models"
FIG_DIR = REPO_ROOT / "figures"

FEATURES = ["Na_pct", "S_pct", "K_pct", "Ca_pct", "Mn_ppm", "Fe_pct", "As_ppm", "Cu_pct"]


def main() -> None:
    print("=" * 80)
    print("STAGE 05 — SHAP BEEHIVE ANALYSIS (RD-997 & REGIONAL DRILLCORES)")
    print("=" * 80)

    df_rd = pd.read_csv(CLEAN_DIR / "RD_997_Cu_1_pct_clean_hierarchical_clusters.csv")
    df_ot = pd.read_csv(CLEAN_DIR / "Cu_pct_other_drillcores_clean.csv")
    df_ot["Pb_As_Overlap_Flag"] = (
        df_ot["Pb_As_Overlap_Flag"].astype(bool)
        if "Pb_As_Overlap_Flag" in df_ot.columns
        else df_ot["Pb_ppm"].fillna(0.0) >= 10000.0
    )

    model = XGBClassifier()
    model.load_model(MODEL_DIR / "xgboost_8elem_cross_deposit.json")

    X_rd, X_ot = df_rd[FEATURES], df_ot[FEATURES]
    df_rd["XGB_Pred_Prob"] = np.round(model.predict_proba(X_rd)[:, 1], 4)
    df_rd["XGB_Pred_Class"] = (df_rd["XGB_Pred_Prob"] >= 0.5).astype(int)
    df_ot["XGB_Pred_Prob"] = np.round(model.predict_proba(X_ot)[:, 1], 4)
    df_ot["XGB_Pred_Class"] = (df_ot["XGB_Pred_Prob"] >= 0.5).astype(int)

    explainer = shap.TreeExplainer(model)
    sv_rd = explainer(X_rd).values
    sv_ot = explainer(X_ot).values

    ma_rd = pd.Series(np.abs(sv_rd).mean(axis=0), index=FEATURES).sort_values(ascending=False)
    ma_ot = pd.Series(np.abs(sv_ot).mean(axis=0), index=FEATURES).sort_values(ascending=False)
    print("RD-997 Mean |SHAP|:", ma_rd.round(4).to_dict())
    print("Other  Mean |SHAP|:", ma_ot.round(4).to_dict())

    # Export CSVs
    rd_cols = [c for c in ["Tray_name", "From_m", "To_m", "Cu_pct", "S_pct", "As_ppm", "Fe_pct", "HC_Cluster_k4", "HC_Cluster_Name", "Is_Curated_Positive", "XGB_Pred_Prob", "XGB_Pred_Class"] if c in df_rd.columns]
    pd.concat([df_rd[rd_cols], pd.DataFrame(np.round(sv_rd, 6), columns=[f"SHAP_{c}" for c in FEATURES])], axis=1).to_csv(OUTPUT_DIR / "RD_997_SHAP_values_analysis.csv", index=False)

    ot_cols = [c for c in ["DDH_name", "Tray_name", "From_m", "To_m", "Scan_recovery_pct", "LT(secs)", "Cu_pct", "S_pct", "As_ppm", "Fe_pct", "Pb_ppm", "S_BDL_Flag", "As_BDL_Flag", "Pb_As_Overlap_Flag", "Low_Comp_Flag", "XGB_Pred_Prob", "XGB_Pred_Class"] if c in df_ot.columns]
    pd.concat([df_ot[ot_cols], pd.DataFrame(np.round(sv_ot, 6), columns=[f"SHAP_{c}" for c in FEATURES])], axis=1).to_csv(OUTPUT_DIR / "other_drillcores_SHAP_predictions_analysis.csv", index=False)

    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

    # Figure 08: RD-997 8-elem Beehive
    plt.figure(figsize=(10.5, 6.5))
    shap.summary_plot(sv_rd, X_rd, feature_names=FEATURES, plot_type="dot", show=False, color_bar=True)
    plt.title("SHAP Beehive (Beeswarm) Diagram — Clean RD-997 Assays (N=74, Cu ≥ 1%)\nQA/QC Applied (Rec 85–110%, LT ≥ 3s, Unified Constant BDL, Weighted N=72 Train)", fontsize=12, fontweight="bold", pad=14)
    plt.xlabel("SHAP Value (Impact on Model Log-Odds Output)", fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "08_rd997_shap_beehive_8elem.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Figure 09: Regional Global Beehive
    plt.figure(figsize=(10.5, 6.5))
    shap.summary_plot(sv_ot, X_ot, feature_names=FEATURES, plot_type="dot", show=False, color_bar=True)
    plt.title("SHAP Beehive (Beeswarm) Diagram — Clean Regional Drillcores (MQ187, M883, M845)\nUnified Clean XGBoost Model (N=277 Assays, Rec 85–110%, LT ≥ 3s, Unified Constant BDL)", fontsize=12, fontweight="bold", pad=14)
    plt.xlabel("SHAP Value (Impact on Model Log-Odds Output)", fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "09_regional_shap_beehive.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Figure 10: By-Drillcore Beehives
    fig, axes = plt.subplots(1, 3, figsize=(22, 6.6))
    for i, h in enumerate(["MQ187", "Mungana 883", "Mungana 845"]):
        plt.sca(axes[i])
        mask = df_ot["DDH_name"] == h
        n_pos = int((df_ot.loc[mask, "XGB_Pred_Class"] == 1).sum())
        n_pb = int(((df_ot.loc[mask, "XGB_Pred_Class"] == 1) & df_ot.loc[mask, "Pb_As_Overlap_Flag"]).sum())
        shap.summary_plot(sv_ot[mask.values], df_ot.loc[mask, FEATURES], feature_names=FEATURES, plot_type="dot", show=False, color_bar=(i == 2))
        pb_note = f" ({n_pb} Pb-flagged)" if n_pb > 0 else ""
        axes[i].set_title(f"Drill Core: {h}\n(Clean Cu ≥ 1%: {int(mask.sum())} | Hits: {n_pos}{pb_note})", fontsize=12, fontweight="bold", pad=12)
        axes[i].set_xlabel("SHAP Value (Log-Odds Impact)", fontsize=10, fontweight="bold")
    plt.suptitle("Clean SHAP Beehive Diagrams per Regional Exploration Drillcore (N=277)", fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94], w_pad=3.2)
    plt.savefig(FIG_DIR / "10_regional_shap_by_drillcore.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Figure 11: 4-Panel Validation & Downhole Architecture
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 11.2))
    comp_df = pd.DataFrame({"Other Drillcores (N=277)": ma_ot, "RD-997 Reference (N=74)": ma_rd}).sort_values("Other Drillcores (N=277)", ascending=True)
    comp_df.plot(kind="barh", ax=axes[0, 0], color=["#2980b9", "#8e44ad"], edgecolor="black", alpha=0.9)
    axes[0, 0].set_title("A. Mean |SHAP| Feature Importance Comparison", fontsize=11.5, fontweight="bold")
    axes[0, 0].set_xlabel("Mean |SHAP Value| (Log-Odds Impact)", fontsize=10, fontweight="bold")
    axes[0, 0].legend(loc="lower right", frameon=True)
    axes[0, 0].grid(True, linestyle=":", alpha=0.55)

    as_i, s_i = FEATURES.index("As_ppm"), FEATURES.index("S_pct")
    no_ov, ov = ~df_ot["Pb_As_Overlap_Flag"], df_ot["Pb_As_Overlap_Flag"]
    sc = axes[0, 1].scatter(sv_ot[no_ov.values, as_i], sv_ot[no_ov.values, s_i], c=df_ot.loc[no_ov, "XGB_Pred_Prob"], cmap="coolwarm", vmin=0, vmax=1, s=56, edgecolor="black", linewidth=0.4, alpha=0.88, label="Clean Assays (Pb < 10,000 ppm)")
    if ov.sum() > 0:
        axes[0, 1].scatter(sv_ot[ov.values, as_i], sv_ot[ov.values, s_i], c=df_ot.loc[ov, "XGB_Pred_Prob"], cmap="coolwarm", vmin=0, vmax=1, marker="D", s=82, edgecolor="#f39c12", linewidth=1.6, zorder=6, label="Pb-As Overlap Flagged (Pb ≥ 10,000 ppm)")
    cbar = plt.colorbar(sc, ax=axes[0, 1])
    cbar.set_label("Model Probability P(Sulphosalt)", fontsize=10, fontweight="bold")
    axes[0, 1].axvline(0, color="gray", linestyle="--", lw=1); axes[0, 1].axhline(0, color="gray", linestyle="--", lw=1)
    axes[0, 1].set_title("B. SHAP As Impact vs SHAP S Impact", fontsize=11.5, fontweight="bold")
    axes[0, 1].set_xlabel("SHAP Value for As_ppm", fontsize=10, fontweight="bold")
    axes[0, 1].set_ylabel("SHAP Value for S_pct", fontsize=10, fontweight="bold")
    axes[0, 1].legend(loc="lower right", frameon=True, fontsize=8.3)
    axes[0, 1].grid(True, linestyle=":", alpha=0.55)

    sub_mq = df_ot[df_ot["DDH_name"] == "MQ187"].sort_values("From_m")
    bg_mq = sub_mq[sub_mq["XGB_Pred_Class"] == 0]
    fg_mq_pb = sub_mq[(sub_mq["XGB_Pred_Class"] == 1) & sub_mq["Pb_As_Overlap_Flag"]]
    axes[1, 0].scatter(bg_mq["From_m"], bg_mq["Cu_pct"], color="#95a5a6", alpha=0.55, s=34, label=f"Background [n={len(bg_mq)}]")
    if len(fg_mq_pb) > 0:
        axes[1, 0].scatter(fg_mq_pb["From_m"], fg_mq_pb["Cu_pct"], color="#e74c3c", marker="D", edgecolor="#f39c12", linewidth=1.8, s=105, zorder=6, label=f"Pb-As Overlap Hit [n={len(fg_mq_pb)}]")
        for idx_r, (_, r) in enumerate(fg_mq_pb.iterrows()):
            axes[1, 0].annotate(
                f"{r['From_m']:.1f} m (P={r['XGB_Pred_Prob']:.2f})\nPb={int(r['Pb_ppm']):,} ppm (overlap)",
                xy=(r["From_m"], r["Cu_pct"]), xytext=(-40, 22 if idx_r % 2 == 0 else 78), textcoords="offset points",
                fontsize=8.0, ha="right", bbox=dict(boxstyle="round,pad=0.25", facecolor="#fef5e7", edgecolor="#d35400", lw=0.9),
                arrowprops=dict(arrowstyle="->", lw=0.95, color="#d35400"),
            )
    axes[1, 0].set_title("C. MQ187 Downhole Identified Intercepts (Clean N=208)", fontsize=11.5, fontweight="bold")
    axes[1, 0].set_xlabel("Depth From (m)", fontsize=10, fontweight="bold")
    axes[1, 0].set_ylabel("Cu (wt %)", fontsize=10, fontweight="bold")
    axes[1, 0].legend(loc="upper left", frameon=True, fontsize=8.8)
    axes[1, 0].grid(True, linestyle=":", alpha=0.55)

    sub_883 = df_ot[df_ot["DDH_name"] == "Mungana 883"].sort_values("From_m")
    bg_883 = sub_883[sub_883["XGB_Pred_Class"] == 0]
    fg_883 = sub_883[sub_883["XGB_Pred_Class"] == 1]
    axes[1, 1].scatter(bg_883["From_m"], bg_883["Cu_pct"], color="#95a5a6", alpha=0.55, s=34, label=f"Background [n={len(bg_883)}]")
    axes[1, 1].scatter(fg_883["From_m"], fg_883["Cu_pct"], color="#8e44ad", edgecolor="black", s=92, zorder=5, label=f"Clean High-As Sulphosalt [n={len(fg_883)}]")
    if len(fg_883) > 0:
        pk = fg_883.sort_values("Cu_pct", ascending=False).iloc[0]
        axes[1, 1].annotate(
            f"{fg_883['From_m'].min():.1f}–{fg_883['From_m'].max():.1f} m (n={len(fg_883)})\nPeak Cu={pk['Cu_pct']:.2f}%\nMax As={int(fg_883['As_ppm'].max()):,} ppm",
            xy=(pk["From_m"], pk["Cu_pct"]), xytext=(34, -8), textcoords="offset points",
            fontsize=8.2, ha="left", va="center",
            bbox=dict(boxstyle="round,pad=0.28", facecolor="#f5eef8", edgecolor="#8e44ad", lw=0.9),
            arrowprops=dict(arrowstyle="->", lw=0.95, color="#8e44ad"),
        )
    axes[1, 1].set_title("D. Mungana 883 Downhole Identified Intercepts (Clean N=51)", fontsize=11.5, fontweight="bold")
    axes[1, 1].set_xlabel("Depth From (m)", fontsize=10, fontweight="bold")
    axes[1, 1].set_ylabel("Cu (wt %)", fontsize=10, fontweight="bold")
    axes[1, 1].legend(loc="upper left", frameon=True, fontsize=8.8)
    axes[1, 1].grid(True, linestyle=":", alpha=0.55)

    plt.suptitle("Clean Regional SHAP Validation & Downhole Ore Intercept Architecture (N=277)", fontsize=14, fontweight="bold", y=0.995)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "11_regional_shap_validation_downhole.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved figures/08..11*.png and SHAP CSV exports.")


if __name__ == "__main__":
    main()
