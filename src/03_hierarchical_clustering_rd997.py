"""
Stage 03 — Ward Hierarchical Clustering on Clean Reference Drillhole RD-997 (N=74).

Uses dynamic centroid-based cluster naming so geological facies labels are invariant
to agglomerative integer label permutations.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.cluster.hierarchy import cophenet, dendrogram, linkage
from scipy.spatial.distance import pdist
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parent.parent
CLEAN_DIR = REPO_ROOT / "data" / "clean"
FIG_DIR = REPO_ROOT / "figures"

plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["font.size"] = 11


def assign_dynamic_cluster_names(df: pd.DataFrame, label_col: str = "HC_Cluster_k4"):
    means = df.groupby(label_col)[["Cu_pct", "As_ppm", "S_pct", "K_pct", "Fe_pct", "Ca_pct"]].mean()
    remaining = list(means.index)
    ore_score = (
        (means["Cu_pct"] - means["Cu_pct"].mean()) / (means["Cu_pct"].std() + 1e-12)
        + (means["As_ppm"] - means["As_ppm"].mean()) / (means["As_ppm"].std() + 1e-12)
    )
    ore_id = ore_score.idxmax()
    remaining.remove(ore_id)
    pot_id = means.loc[remaining, "K_pct"].idxmax()
    remaining.remove(pot_id)
    fe_id = means.loc[remaining, "Fe_pct"].idxmax()
    remaining.remove(fe_id)
    ca_id = remaining[0]
    remap = {ore_id: 0, pot_id: 1, fe_id: 2, ca_id: 3}
    names = {
        0: "Cluster 0: High-Grade Cu-S-As Sulfide Ore",
        1: "Cluster 1: Potassic Alteration / Hornfels",
        2: "Cluster 2: Fe-rich Magnetite / Sulfide Skarn",
        3: "Cluster 3: Calcite-rich Marble / Skarn",
    }
    return remap, names


def main() -> None:
    print("=" * 80)
    print("STAGE 03 — HIERARCHICAL CLUSTERING ON CLEAN RD-997 (N=74)")
    print("=" * 80)

    df = pd.read_csv(CLEAN_DIR / "RD_997_Cu_1_pct_clean_imputed.csv")
    elem_cols = ["Na_pct", "S_pct", "K_pct", "Ca_pct", "Mn_ppm", "Fe_pct", "As_ppm", "Mo_ppm", "Cu_pct"]
    X_scaled = StandardScaler().fit_transform(df[elem_cols].values)

    dist_matrix = pdist(X_scaled, metric="euclidean")
    Z = linkage(dist_matrix, method="ward")
    print(f"Cophenetic Correlation: {cophenet(Z, dist_matrix)[0]:.4f}")

    for k in range(2, 7):
        lbl = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X_scaled)
        print(f"  k={k}: Silhouette={silhouette_score(X_scaled, lbl):.4f} | CH={calinski_harabasz_score(X_scaled, lbl):6.2f} | DB={davies_bouldin_score(X_scaled, lbl):.4f}")

    optimal_k = 4
    for k in [2, 3, 4, 5]:
        df[f"HC_Cluster_k{k}"] = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X_scaled)

    remap, cluster_names = assign_dynamic_cluster_names(df, "HC_Cluster_k4")
    df["HC_Cluster_k4"] = df["HC_Cluster_k4"].map(remap)
    df["HC_Cluster_Name"] = df["HC_Cluster_k4"].map(cluster_names)
    df["Is_Ore_Cluster"] = (df["HC_Cluster_k4"] == 0).astype(int)

    pos_df = pd.read_csv(CLEAN_DIR / "cluster1_sulphosalts_train_high_As_clean.csv")
    pos_keys = set(zip(pos_df["Tray_name"], pos_df["From_m"].round(4)))
    df["Is_Curated_Positive"] = [1 if (t, round(f, 4)) in pos_keys else 0 for t, f in zip(df["Tray_name"], df["From_m"])]

    for cl, cnt in df["HC_Cluster_k4"].value_counts().sort_index().items():
        n_cur = int((df.loc[df["HC_Cluster_k4"] == cl, "Is_Curated_Positive"] == 1).sum())
        print(f"  {cluster_names[cl]}: n={cnt} (curated positives={n_cur})")

    # Figure 04: Dendrogram
    plt.figure(figsize=(17.5, 8.8))
    threshold = (Z[-optimal_k + 1, 2] + Z[-optimal_k, 2]) / 2.0
    sample_labels = [f"{r['Tray_name']} ({r['From_m']:.1f}m)" for _, r in df.iterrows()]
    dendrogram(Z, labels=sample_labels, color_threshold=threshold, leaf_rotation=90, leaf_font_size=8.8, above_threshold_color="#7f7f7f")
    plt.axhline(y=threshold, color="crimson", linestyle="--", lw=2, label=f"Cutoff for k={optimal_k} (dist={threshold:.2f})")
    plt.title("Hierarchical Clustering Dendrogram — Clean RD-997 (N=74, Deterministic BDL, Rec 85–110%, LT ≥ 3s)", fontsize=14, fontweight="bold", pad=15)
    plt.xlabel("Drillhole RD-997 Core Samples (Tray & Depth)", fontweight="bold")
    plt.ylabel("Ward Linkage Distance", fontweight="bold")
    plt.legend(loc="upper right", frameon=True)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "04_rd997_hierarchical_dendrogram.png", dpi=300)
    plt.close()

    # Figure 05: Cluster Geochemical Profiles
    raw_means = df.groupby("HC_Cluster_k4")[elem_cols].mean()
    raw_means.index = [cluster_names[i] for i in raw_means.index]
    z_means = pd.DataFrame(X_scaled, columns=elem_cols).groupby(df["HC_Cluster_k4"]).mean()
    z_means.index = [cluster_names[i] for i in z_means.index]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 9.8))
    sns.heatmap(z_means, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax1, cbar_kws={"label": "Mean Z-Score"})
    ax1.set_title("Clean RD-997 Cluster Profiles: Relative Enrichment / Depletion (Z-Scores, N=74)", fontweight="bold")
    ax1.set_xlabel("")
    ax1.set_ylabel("Hierarchical Clusters (k=4)", fontweight="bold")

    annot_raw = raw_means.copy()
    for col in annot_raw.columns:
        annot_raw[col] = annot_raw[col].apply(lambda v: f"{v:,.0f} ppm" if "ppm" in col else f"{v:.2f}%")
    sns.heatmap(z_means, annot=annot_raw.values, fmt="", cmap="YlGnBu", ax=ax2, cbar_kws={"label": "Z-Score Intensity"})
    ax2.set_title("Clean RD-997 Cluster Profiles: Mean Elemental Concentrations (% and ppm)", fontweight="bold")
    ax2.set_xlabel("Elements", fontweight="bold")
    ax2.set_ylabel("Hierarchical Clusters (k=4)", fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "05_rd997_cluster_profiles.png", dpi=300)
    plt.close()

    out_csv = CLEAN_DIR / "RD_997_Cu_1_pct_clean_hierarchical_clusters.csv"
    df.to_csv(out_csv, index=False)
    print(f"Saved {out_csv.relative_to(REPO_ROOT)}, figures/04_rd997_hierarchical_dendrogram.png, figures/05_rd997_cluster_profiles.png")


if __name__ == "__main__":
    main()
