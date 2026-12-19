"""
Stage 04 — Unified Weighted 8-Element XGBoost Training & Regional Inference.

Trains on ALL 9 clean curated High-As Cu-S-As positives plus ALL 63 clean non-ore
cluster rows in RD-997 (N=72, scale_pos_weight=7.0) and predicts across N=277 clean
assays from MQ187, Mungana 883, and Mungana 845, flagging Pb-As spectral overlap.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from xgboost import XGBClassifier

REPO_ROOT = Path(__file__).resolve().parent.parent
CLEAN_DIR = REPO_ROOT / "data" / "clean"
OUTPUT_DIR = REPO_ROOT / "data" / "outputs"
MODEL_DIR = REPO_ROOT / "models"
FIG_DIR = REPO_ROOT / "figures"

FEATURES = ["Na_pct", "S_pct", "K_pct", "Ca_pct", "Mn_ppm", "Fe_pct", "As_ppm", "Cu_pct"]


def main() -> None:
    print("=" * 80)
    print("STAGE 04 — WEIGHTED 8-ELEMENT XGBOOST TRAINING & REGIONAL INFERENCE")
    print("=" * 80)

    df_pos = pd.read_csv(CLEAN_DIR / "cluster1_sulphosalts_train_high_As_clean.csv")
    df_clusters = pd.read_csv(CLEAN_DIR / "RD_997_Cu_1_pct_clean_hierarchical_clusters.csv")
    df_target = pd.read_csv(CLEAN_DIR / "Cu_pct_other_drillcores_clean.csv")

    pos_keys = set(zip(df_pos["Tray_name"], df_pos["From_m"].round(4)))
    df_clusters["Is_Curated_Positive"] = [1 if (t, round(f, 4)) in pos_keys else 0 for t, f in zip(df_clusters["Tray_name"], df_clusters["From_m"])]

    df_pos_tr = df_clusters[df_clusters["Is_Curated_Positive"] == 1].copy()
    df_neg_tr = df_clusters[(df_clusters["HC_Cluster_k4"] != 0) & (df_clusters["Is_Curated_Positive"] == 0)].copy()
    df_pos_tr["Is_High_As_Sulphosalt"] = 1
    df_neg_tr["Is_High_As_Sulphosalt"] = 0

    df_train = pd.concat([df_pos_tr, df_neg_tr], ignore_index=True).sort_values("From_m").reset_index(drop=True)
    df_train.to_csv(CLEAN_DIR / "high_as_sulphosalts_train_weighted_clean.csv", index=False)

    n_pos, n_neg = int((df_train["Is_High_As_Sulphosalt"] == 1).sum()), int((df_train["Is_High_As_Sulphosalt"] == 0).sum())
    spw = n_neg / n_pos
    X_train, y_train = df_train[FEATURES], df_train["Is_High_As_Sulphosalt"]

    model = XGBClassifier(
        n_estimators=100, max_depth=3, learning_rate=0.05,
        colsample_bytree=0.7, subsample=0.8, scale_pos_weight=spw,
        random_state=42, eval_metric="logloss",
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_proba = cross_val_predict(model, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    cv_pred = (cv_proba >= 0.5).astype(int)
    cv_roc = roc_auc_score(y_train, cv_proba)
    cv_pr = average_precision_score(y_train, cv_proba)
    cv_acc = accuracy_score(y_train, cv_pred)
    cv_cm = confusion_matrix(y_train, cv_pred)

    print(f"Train N={len(df_train)} ({n_pos} pos vs {n_neg} neg, spw={spw:.2f})")
    print(f"5-Fold CV ROC AUC={cv_roc:.4f} | PR AUC={cv_pr:.4f} | Accuracy={cv_acc:.4f}")
    print(classification_report(y_train, cv_pred, digits=4))

    model.fit(X_train, y_train)
    model_path = MODEL_DIR / "xgboost_8elem_cross_deposit.json"
    model.save_model(model_path)

    target_prob = model.predict_proba(df_target[FEATURES])[:, 1]
    target_pred = (target_prob >= 0.5).astype(int)
    df_target["Pred_Is_High_As_Sulphosalt"] = target_pred
    df_target["Pred_Prob_High_As_Sulphosalt"] = np.round(target_prob, 4)
    df_target["Pb_As_Overlap_Flag"] = (
        df_target["Pb_As_Overlap_Flag"].astype(bool)
        if "Pb_As_Overlap_Flag" in df_target.columns
        else df_target["Pb_ppm"].fillna(0.0) >= 10000.0
    )

    out_preds = OUTPUT_DIR / "Cu_pct_other_drillcores_with_High_As_Sulphosalt_predictions.csv"
    df_target.to_csv(out_preds, index=False)

    hits = df_target[df_target["Pred_Is_High_As_Sulphosalt"] == 1].sort_values(["DDH_name", "From_m"])
    print(f"Regional predictions (N={len(df_target)}): {len(hits)} hits ({int((~hits['Pb_As_Overlap_Flag']).sum())} clean + {int(hits['Pb_As_Overlap_Flag'].sum())} Pb-As overlap flagged)")
    print(hits[["DDH_name", "Tray_name", "From_m", "Cu_pct", "S_pct", "As_ppm", "Pb_ppm", "Pb_As_Overlap_Flag", "Pred_Prob_High_As_Sulphosalt"]].to_string())

    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

    # Figure 06: CV Evaluation
    importances = pd.DataFrame({"Feature": FEATURES, "Importance_Gain": model.feature_importances_}).sort_values("Importance_Gain", ascending=False)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    fpr, tpr, _ = roc_curve(y_train, cv_proba)
    axes[0].plot(fpr, tpr, color="#1f77b4", lw=2.5, label=f"5-Fold CV (ROC AUC = {cv_roc:.4f})")
    axes[0].plot([0, 1], [0, 1], color="grey", lw=1.5, linestyle="--")
    axes[0].set_xlim([-0.02, 1.02]); axes[0].set_ylim([-0.02, 1.05])
    axes[0].set_xlabel("False Positive Rate", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("True Positive Rate", fontsize=11, fontweight="bold")
    axes[0].set_title(f"Clean 5-Fold CV ROC Curve (N={len(df_train)}, spw={spw:.1f})", fontsize=12, fontweight="bold")
    axes[0].legend(loc="lower right", frameon=True)
    sns.heatmap(cv_cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=axes[1], xticklabels=["Pred Other (0)", "Pred High-As (1)"], yticklabels=["Actual Other (0)", "Actual High-As (1)"], annot_kws={"size": 14, "weight": "bold"})
    axes[1].set_title(f"5-Fold CV Confusion Matrix (Acc = {cv_acc*100:.1f}%)", fontsize=12, fontweight="bold")
    sns.barplot(data=importances, x="Importance_Gain", y="Feature", hue="Feature", palette="mako", legend=False, ax=axes[2], edgecolor="black")
    axes[2].set_title("XGBoost Feature Importance (Gain)", fontsize=12, fontweight="bold")
    axes[2].set_xlabel("Relative Gain Importance", fontsize=11, fontweight="bold")
    for i, v in enumerate(importances["Importance_Gain"]):
        axes[2].text(v + 0.01, i, f"{v*100:.1f}%", va="center", fontweight="bold", fontsize=10)
    axes[2].set_xlim(0, max(importances["Importance_Gain"]) * 1.25)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "06_xgboost_cv_evaluation.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Figure 07: Downhole Regional Predictions
    holes = ["MQ187", "Mungana 883", "Mungana 845"]
    fig, axes = plt.subplots(len(holes), 1, figsize=(14.5, 8.8), sharex=False)
    for i, h in enumerate(holes):
        sub = df_target[df_target["DDH_name"] == h].sort_values("From_m")
        ax = axes[i]
        bg = sub[sub["Pred_Is_High_As_Sulphosalt"] == 0]
        oc = sub[(sub["Pred_Is_High_As_Sulphosalt"] == 1) & (~sub["Pb_As_Overlap_Flag"])]
        op = sub[(sub["Pred_Is_High_As_Sulphosalt"] == 1) & sub["Pb_As_Overlap_Flag"]]
        ax.scatter(bg["From_m"], bg["Cu_pct"], color="#95a5a6", alpha=0.62, s=40, label=f"Background (n={len(bg)})")
        if len(oc) > 0:
            ax.scatter(oc["From_m"], oc["Cu_pct"], color="#e74c3c", s=90, edgecolor="black", linewidth=1.0, zorder=5, label=f"Clean High-As Sulphosalt (n={len(oc)})")
        if len(op) > 0:
            ax.scatter(op["From_m"], op["Cu_pct"], color="#e74c3c", marker="D", s=105, edgecolor="#f39c12", linewidth=1.8, zorder=6, label=f"Pb-As Overlap Flagged Hit (n={len(op)})")
        ax.set_title(f"Drill Hole {h} (Clean Cu ≥ 1%: {len(sub)} | Span: {sub['From_m'].min():.1f}–{sub['From_m'].max():.1f} m | Hits: {len(oc)+len(op)})", fontsize=11, fontweight="bold")
        ax.set_ylabel("Cu (wt %)", fontsize=10, fontweight="bold")
        ax.legend(loc="upper left", frameon=True, fontsize=8.8)
        ax.grid(True, linestyle=":", alpha=0.55)
    axes[-1].set_xlabel("Downhole Depth (From_m)", fontsize=11, fontweight="bold")
    plt.suptitle("Clean Downhole XGBoost High-As Sulphosalt Predictions (N = 277 Other Drillcore Assays)", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "07_xgboost_regional_downhole_predictions.png", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved {model_path.relative_to(REPO_ROOT)}, figures/06_xgboost_cv_evaluation.png, figures/07_xgboost_regional_downhole_predictions.png")


if __name__ == "__main__":
    main()
