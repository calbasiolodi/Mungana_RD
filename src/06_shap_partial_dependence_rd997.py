"""
Stage 06 — RD-997 SHAP Beeswarm & Partial Dependence (9-Element Full & 7-Element No-Cu/As Proxy).
"""

from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
import xgboost as xgb
from matplotlib.cm import ScalarMappable
from sklearn.inspection import PartialDependenceDisplay
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from xgboost import XGBClassifier

REPO_ROOT = Path(__file__).resolve().parent.parent
CLEAN_DIR = REPO_ROOT / "data" / "clean"
OUTPUT_DIR = REPO_ROOT / "data" / "outputs"
MODEL_DIR = REPO_ROOT / "models"
FIG_DIR = REPO_ROOT / "figures"

plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]


def get_primary_splits(model: XGBClassifier, features: list[str]) -> dict:
    trees = model.get_booster().trees_to_dataframe()
    splits = trees[trees["Feature"] != "Leaf"]
    out = {}
    for f in features:
        s = splits[splits["Feature"] == f]
        out[f] = float(s["Split"].value_counts().index[0]) if len(s) > 0 else None
    return out


def plot_beeswarm_bar(sv, X_df, features, mean_abs, title, sub_a, sub_b, out_png: Path) -> None:
    fig = plt.figure(figsize=(16.5, 7.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1.0], wspace=0.28)
    ax_bee, ax_bar = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])

    ordered = mean_abs.index.tolist()[::-1]
    cmap = plt.get_cmap("coolwarm")
    rng = np.random.default_rng(42)

    for y_idx, feat in enumerate(ordered):
        fi = features.index(feat)
        s_vals, x_vals = sv[:, fi], X_df[feat].values
        vmin, vmax = np.percentile(x_vals, 5), np.percentile(x_vals, 95)
        if vmax <= vmin:
            vmin, vmax = x_vals.min(), x_vals.max()
        norm_vals = np.clip((x_vals - vmin) / (vmax - vmin + 1e-12), 0, 1)
        bins = np.linspace(s_vals.min() - 1e-6, s_vals.max() + 1e-6, 25)
        bin_ids = np.digitize(s_vals, bins)
        y_off = np.zeros_like(s_vals, dtype=float)
        for b in np.unique(bin_ids):
            m = bin_ids == b
            cnt = m.sum()
            if cnt > 1:
                spread = min(0.36, 0.048 * cnt)
                y_off[m] = np.linspace(-spread, spread, cnt)[rng.permutation(cnt)]
        ax_bee.scatter(s_vals, np.full_like(s_vals, y_idx, dtype=float) + y_off, c=norm_vals, cmap=cmap, s=56, alpha=0.88, edgecolors="black", linewidths=0.35, zorder=3)

    ax_bee.axvline(0, color="#333333", linestyle="--", lw=1.2, zorder=2)
    ax_bee.set_yticks(range(len(ordered))); ax_bee.set_yticklabels(ordered, fontsize=11, fontweight="bold")
    ax_bee.set_xlabel("SHAP Value (Impact on Model Log-Odds Output)", fontsize=11, fontweight="bold")
    ax_bee.set_title(sub_a, fontsize=12, fontweight="bold", pad=12)
    ax_bee.grid(True, linestyle=":", alpha=0.6)

    sm = ScalarMappable(cmap=cmap, norm=mcolors.Normalize(vmin=0, vmax=1))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax_bee, pad=0.02, aspect=28)
    cbar.set_ticks([0, 0.5, 1]); cbar.set_ticklabels(["Low", "Medium", "High"], fontsize=9.5, fontweight="bold")
    cbar.set_label("Normalized Element Concentration", fontsize=10, fontweight="bold")

    vals = [mean_abs[f] for f in ordered]
    bars = ax_bar.barh(np.arange(len(ordered)), vals, color=sns.color_palette("mako", len(ordered)), edgecolor="black", height=0.62, alpha=0.9)
    ax_bar.set_yticks(np.arange(len(ordered))); ax_bar.set_yticklabels(ordered, fontsize=11, fontweight="bold")
    ax_bar.set_xlabel("Mean |SHAP Value| (Average Magnitude on Log-Odds)", fontsize=11, fontweight="bold")
    ax_bar.set_title(sub_b, fontsize=12, fontweight="bold", pad=12)
    xmax = max(vals) if max(vals) > 0 else 1.0
    for bar in bars:
        w = bar.get_width()
        ax_bar.text(w + xmax * 0.02, bar.get_y() + bar.get_height() / 2, f"{w:.4f}", va="center", ha="left", fontsize=9.5, fontweight="bold")
    ax_bar.set_xlim(0, xmax * 1.24); ax_bar.grid(True, linestyle=":", alpha=0.6)
    plt.suptitle(title, fontsize=13.5, fontweight="bold", y=1.01)
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close()


def plot_shap_pdp(model, sv, X_df, features, mean_abs, configs, summary_text, title, out_png: Path) -> None:
    expected = float(np.mean(model.get_booster().predict(xgb.DMatrix(X_df), output_margin=True)))
    n_panels = len(configs) + (1 if summary_text else 0)
    ncols = 4 if n_panels > 6 else 3
    nrows = int(np.ceil(n_panels / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.8 * ncols, 5.5 * nrows))
    flat = np.array(axes).flatten()

    for idx, (feat, inter, use_log, thresh, xl, cl) in enumerate(configs):
        ax = flat[idx]
        fi = features.index(feat)
        xd, sd, cd = X_df[feat].values, sv[:, fi], X_df[inter].values
        grid = np.logspace(np.log10(xd.min()), np.log10(xd.max()), 80) if (use_log and xd.min() > 0) else np.linspace(xd.min(), xd.max(), 80)
        pdp = []
        for val in grid:
            tmp = X_df.copy()
            tmp[feat] = val
            pdp.append(np.mean(model.get_booster().predict(xgb.DMatrix(tmp), output_margin=True)) - expected)
        norm_c = mcolors.LogNorm(vmin=max(cd.min(), 1e-2), vmax=cd.max()) if inter in ["As_ppm", "Mo_ppm"] else None
        sc = ax.scatter(xd, sd, c=cd, cmap="viridis", norm=norm_c, s=55, edgecolor="black", linewidth=0.45, alpha=0.9, zorder=4, label="Sample SHAP Value")
        plt.colorbar(sc, ax=ax, pad=0.02).set_label(cl, fontsize=9, fontweight="bold")
        ax.plot(grid, pdp, color="#d62728", lw=2.5, zorder=5, label="Partial Dependence $E[f(X)|X_j] - E[f(X)]$")
        ax.axhline(0, color="#444444", linestyle="--", lw=1.1, zorder=2, label="$E[f(X)]$ Baseline (0)")
        if thresh is not None:
            ax.axvline(thresh, color="#ff7f0e", linestyle=":", lw=1.7, zorder=3, label=f"Primary Split (~{thresh:.4g})")
        if use_log and xd.min() > 0:
            ax.set_xscale("log")
        if np.max(np.abs(sd)) < 1e-4 and np.max(np.abs(pdp)) < 1e-4:
            ax.set_ylim(-0.5, 0.5)
        ax.plot(xd, np.full_like(xd, 0.02, dtype=float), "|", color="black", alpha=0.5, markersize=7, transform=ax.get_xaxis_transform())
        ax.set_xlabel(xl, fontsize=10, fontweight="bold")
        ax.set_ylabel(f"SHAP / Partial Dependence ({feat})", fontsize=10, fontweight="bold")
        ax.set_title(f"#{idx+1}. {feat} (Mean |SHAP| = {mean_abs[feat]:.4f})\nColored by {inter}", fontsize=10.5, fontweight="bold")
        ax.legend(loc="best", frameon=True, fontsize=7.8); ax.grid(True, linestyle=":", alpha=0.6)

    if summary_text:
        ax_i = flat[len(configs)]; ax_i.axis("off")
        ax_i.text(0.03, 0.96, summary_text, transform=ax_i.transAxes, fontsize=9.2, va="top", fontfamily="monospace", bbox=dict(boxstyle="round,pad=0.55", facecolor="#f8f9fa", edgecolor="#333333", lw=1.2))
    for k in range(n_panels, len(flat)):
        flat[k].axis("off")
    plt.suptitle(title, fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close()


def run_variant(label, df_train, df_rd, features, spw, model_out, pred_out, bee_out, pdp_out, ice_out, pairs_map, log_feats):
    X_tr, y_tr, X_rd = df_train[features], df_train["Target_High_Cu_High_As"], df_rd[features]
    model = XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, colsample_bytree=0.7, subsample=0.8, scale_pos_weight=spw, random_state=42, eval_metric="logloss")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_p = cross_val_predict(model, X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
    cv_roc = roc_auc_score(y_tr, cv_p)
    cv_pr = average_precision_score(y_tr, cv_p)
    cv_acc = accuracy_score(y_tr, (cv_p >= 0.5).astype(int))
    model.fit(X_tr, y_tr)
    model.save_model(model_out)

    probs = model.predict_proba(X_rd)[:, 1]
    preds = (probs >= 0.5).astype(int)
    sv = shap.TreeExplainer(model)(X_rd).values
    ma = pd.Series(np.abs(sv).mean(axis=0), index=features).sort_values(ascending=False)
    splits = get_primary_splits(model, features)
    print(f"[{label}] CV ROC={cv_roc:.4f} | PR={cv_pr:.4f} | Acc={cv_acc:.4f} | Hits={int(preds.sum())}/{len(df_rd)} | Top={ma.head(4).round(4).to_dict()}")

    df_out = df_rd.copy()
    df_out["XGB_Pred_Prob"] = np.round(probs, 4)
    df_out["XGB_Pred_Class"] = preds
    pd.concat([df_out, pd.DataFrame(np.round(sv, 6), columns=[f"SHAP_{c}" for c in features])], axis=1).to_csv(pred_out, index=False)

    plot_beeswarm_bar(
        sv, X_rd, features, ma,
        f"Clean {label} — RD-997 (N=74, Rec 85–110%, LT ≥ 3s, Constant BDL)",
        f"A. SHAP Beeswarm Diagram\nCV ROC={cv_roc:.4f} | Acc={cv_acc*100:.1f}% | Hits={int(preds.sum())}/{len(df_rd)}",
        f"B. Global Feature Importance (Mean |SHAP|)\nWeighted Train: {int(y_tr.sum())} Pos vs {int((y_tr==0).sum())} Neg (spw={spw:.1f})",
        bee_out,
    )

    ordered = ma.index.tolist()
    pd_feats = ordered[:6] if len(features) == 9 else ordered
    summary = None
    if len(features) == 7:
        lines = [
            "Clean Proxy Signature (No Cu & As)",
            f"RD-997 N=74 | Train {int(y_tr.sum())}v{int((y_tr==0).sum())} (spw={spw:.1f})",
            f"CV ROC={cv_roc:.4f} | PR={cv_pr:.4f} | Acc={cv_acc*100:.1f}%",
            "-" * 38,
        ]
        for rank, f in enumerate(ordered, 1):
            fi = features.index(f)
            r = np.corrcoef(X_rd[f], sv[:, fi])[0, 1] if np.std(sv[:, fi]) > 1e-12 else 0.0
            th = f"{splits[f]:.4g}" if splits[f] is not None else "n/a"
            pm = df_train.loc[df_train["Target_High_Cu_High_As"] == 1, f].median()
            nm = df_train.loc[df_train["Target_High_Cu_High_As"] == 0, f].median()
            lines.append(f"{rank}. {f}: |SHAP|={ma[f]:.4f} ({'Positive' if r >= 0 else 'Inverse'}, r={r:+.2f})")
            lines.append(f"   Split~{th} | PosMed={pm:.3g} vs Neg={nm:.3g}")
        summary = "\n".join(lines)

    cfgs = [(f, pairs_map[f], f in log_feats, splits[f], f"{f} (log scale)" if f in log_feats else f, pairs_map[f]) for f in pd_feats]
    plot_shap_pdp(model, sv, X_rd, features, ma, cfgs, summary, f"SHAP Partial Dependence & Interactions — Clean {label} (N=74)", pdp_out)

    if ice_out is not None:
        top3 = ["S_pct", "Fe_pct", "Mo_ppm"]
        pairs = [("S_pct", "Mo_ppm"), ("S_pct", "Fe_pct"), ("S_pct", "Na_pct")]
        fig, axes = plt.subplots(2, 3, figsize=(18.5, 10.5))
        PartialDependenceDisplay.from_estimator(model, X_rd, features=top3, kind="both", grid_resolution=50, ax=axes[0, :], ice_lines_kw={"color": "#3498db", "alpha": 0.22, "linewidth": 0.8}, pd_line_kw={"color": "#e74c3c", "linewidth": 2.8, "label": "Average Partial Dependence"})
        for j, fn in enumerate(top3):
            axes[0, j].set_title(f"1D Partial Dependence & ICE: {fn}", fontsize=11, fontweight="bold")
            axes[0, j].set_ylabel("Predicted High-Cu High-As Prob.", fontsize=10, fontweight="bold")
            axes[0, j].grid(True, linestyle=":", alpha=0.6)
        PartialDependenceDisplay.from_estimator(model, X_rd, features=pairs, kind="average", grid_resolution=30, contour_kw={"cmap": "viridis", "alpha": 0.9}, ax=axes[1, :])
        for j, (f1, f2) in enumerate(pairs):
            axes[1, j].set_title(f"2D Joint Partial Dependence: {f1} vs {f2}", fontsize=11, fontweight="bold")
        plt.suptitle(f"1D ICE & 2D Joint Partial Dependence — Clean {label} (Probability Space)", fontsize=14, fontweight="bold", y=1.01)
        plt.tight_layout()
        plt.savefig(ice_out, dpi=300, bbox_inches="tight")
        plt.close()


def main() -> None:
    print("=" * 80)
    print("STAGE 06 — RD-997 SHAP & PARTIAL DEPENDENCE (9-ELEM & 7-ELEM NO-Cu/As)")
    print("=" * 80)

    df_rd = pd.read_csv(CLEAN_DIR / "RD_997_Cu_1_pct_clean_with_mdl.csv")
    df_pos = pd.read_csv(CLEAN_DIR / "cluster1_sulphosalts_train_high_As_clean.csv")
    df_hc = pd.read_csv(CLEAN_DIR / "RD_997_Cu_1_pct_clean_hierarchical_clusters.csv")

    pos_keys = set(zip(df_pos["Tray_name"], df_pos["From_m"].round(4)))
    for d in (df_rd, df_hc):
        d["Is_Curated_Positive"] = [1 if (t, round(f, 4)) in pos_keys else 0 for t, f in zip(d["Tray_name"], d["From_m"])]

    df_pos_tr = df_hc[df_hc["Is_Curated_Positive"] == 1].copy().assign(Target_High_Cu_High_As=1)
    df_neg_tr = df_hc[(df_hc["HC_Cluster_k4"] != 0) & (df_hc["Is_Curated_Positive"] == 0)].copy().assign(Target_High_Cu_High_As=0)
    df_train = pd.concat([df_pos_tr, df_neg_tr], ignore_index=True).sort_values("From_m").reset_index(drop=True)
    spw = len(df_neg_tr) / len(df_pos_tr)

    run_variant(
        "9-Element Model (Full Chemistry)", df_train, df_rd,
        ["Na_pct", "S_pct", "K_pct", "Ca_pct", "Mn_ppm", "Fe_pct", "As_ppm", "Mo_ppm", "Cu_pct"], spw,
        MODEL_DIR / "xgboost_9elem_rd997_with_mo.json",
        OUTPUT_DIR / "RD_997_9elem_SHAP_predictions.csv",
        FIG_DIR / "12_rd997_shap_beeswarm_9elem.png",
        FIG_DIR / "13_rd997_shap_partial_dependence_9elem.png",
        None,
        {"As_ppm": "Cu_pct", "S_pct": "Cu_pct", "Cu_pct": "S_pct", "Fe_pct": "S_pct", "Mn_ppm": "Fe_pct", "Ca_pct": "Fe_pct", "Mo_ppm": "As_ppm", "K_pct": "S_pct", "Na_pct": "Ca_pct"},
        {"As_ppm", "Mo_ppm", "K_pct"},
    )
    run_variant(
        "7-Element Proxy Model (Omitting Cu & As)", df_train, df_rd,
        ["Na_pct", "S_pct", "K_pct", "Ca_pct", "Mn_ppm", "Fe_pct", "Mo_ppm"], spw,
        MODEL_DIR / "xgboost_7elem_rd997_no_Cu_As.json",
        OUTPUT_DIR / "RD_997_7elem_no_Cu_As_SHAP_predictions.csv",
        FIG_DIR / "14_rd997_shap_beeswarm_7elem_no_Cu_As.png",
        FIG_DIR / "15_rd997_shap_partial_dependence_7elem_no_Cu_As.png",
        FIG_DIR / "16_rd997_2d_pdp_ice_7elem_no_Cu_As.png",
        {"S_pct": "Mo_ppm", "Fe_pct": "S_pct", "K_pct": "S_pct", "Mo_ppm": "S_pct", "Na_pct": "S_pct", "Ca_pct": "Fe_pct", "Mn_ppm": "Fe_pct"},
        {"Mo_ppm", "K_pct"},
    )
    print("Saved models and figures/12..16*.png.")


if __name__ == "__main__":
    main()
