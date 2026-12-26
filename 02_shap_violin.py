# -*- coding: utf-8 -*-
"""02_shap_violin.py

Figure 4C: SHAP half-violin / half-scatter plots for the 10 fusion-model features
(training and validation cohorts).  SHAP values are the linear contributions
    SHAP_ij = (x_ij - mean_train_j) * beta_j
using the fusion-model coefficients (data/Q3_model_coefficients_HR.csv) and the
raw feature values in data/Table2_dataset_minimal_R.xlsx (Selected_features sheet).
Output: outputs/figures/FigC5-1_Fig4C_SHAP_labeled.png
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

plt.rcParams.update({
    "font.size": 16, "axes.titlesize": 20, "axes.labelsize": 20,
    "xtick.labelsize": 16, "ytick.labelsize": 16, "legend.fontsize": 14,
    "font.weight": "bold", "axes.titleweight": "bold",
    "axes.labelweight": "bold", "axes.linewidth": 1.8,
})

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("SHAP_DATA", os.path.join(BASE, "data", "Table2_dataset_minimal_R.xlsx"))
COEF = os.environ.get("SHAP_COEF", os.path.join(BASE, "data", "Q3_model_coefficients_HR.csv"))
PREPROC = os.environ.get("SHAP_PREPROC", os.path.join(BASE, "data", "Q3_preprocessing_mean_SD.csv"))
OUT = os.environ.get("SHAP_OUT", os.path.join(BASE, "outputs"))
FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)

ds = pd.read_excel(DATA, sheet_name="Dataset")
sf = pd.read_excel(DATA, sheet_name="Selected_features")
coef = pd.read_csv(COEF)
coef_f = coef[coef["Model"] == "Fusion"].copy()
beta_map = dict(zip(coef_f["Feature"], coef_f["Beta_logHR"]))
pre = pd.read_csv(PREPROC)
pre_f = pre[pre["Model"] == "Fusion"].set_index("Feature")

features = [c for c in sf.columns if c not in ("PatientID", "group2", "PFSmonth", "Recurrence")]
assert len(features) == 10, f"Expected 10 selected features, got {len(features)}"
assert all(f in beta_map for f in features), "Missing fusion coefficients for some features"

# Preserve the original stratified 70/30 split order (random_state=360) so the
# SHAP scatter jitter reproduces the published Figure 4C exactly.
idx_tr, idx_te = train_test_split(np.arange(len(sf)), test_size=0.3,
                                  random_state=360,
                                  stratify=sf["Recurrence"].values)
tr = sf.iloc[idx_tr].copy()
te = sf.iloc[idx_te].copy()
# standardise raw features with the published whole-cohort mean/SD (as in the
# original fusion-model input f0...f9), then compute linear SHAP contributions
mean_raw = np.array([pre_f.loc[f, "Mean_raw"] for f in features], dtype=float)
sd_raw = np.array([pre_f.loc[f, "SD_raw"] for f in features], dtype=float)
Z_tr = (tr[features].to_numpy(float) - mean_raw) / sd_raw
Z_te = (te[features].to_numpy(float) - mean_raw) / sd_raw
mu = Z_tr.mean(axis=0)
beta = np.array([beta_map[f] for f in features], dtype=float)
sh_tr = (Z_tr - mu) * beta
sh_te = (Z_te - mu) * beta
order = np.argsort(-np.mean(np.abs(sh_tr), axis=0))

feat_display = {
    "Mean_TumorNuclei_AreaShape_Zernike_9_7": "Zernike 9-7 (nuclear shape)",
    "Mean_TumorNuclei_AreaShape_Zernike_7_3": "Zernike 7-3 (nuclear shape)",
    "Mean_TumorNuclei_AreaShape_Zernike_8_8": "Zernike 8-8 (nuclear shape)",
    "Mean_TumorNuclei_AreaShape_Zernike_6_0": "Zernike 6-0 (nuclear shape)",
    "Mean_TumorNuclei_AreaShape_Zernike_3_1": "Zernike 3-1 (nuclear shape)",
    "Mean_TumorNuclei_Texture_AngularSecondMoment_Hematoxyln_1_00_256":
        "ASM Hematoxylin 1-00-256 (chromatin texture)",
    "Mean_TumorNuclei_Texture_AngularSecondMoment_Hematoxyln_4_03_256":
        "ASM Hematoxylin 4-03-256 (chromatin texture)",
    "Mean_TumorNuclei_AreaShape_EulerNumber": "Euler number (nuclear topology)",
    "path_feature_132": "Path feature 132 (TME deep feature)",
    "path_feature_856": "Path feature 856 (TME deep feature)",
}
labels = [feat_display.get(features[i], features[i]) for i in order]

fig, axes = plt.subplots(2, 1, figsize=(18, 16))
shap_colors = ["#75A478", "#D75B5B", "#D6A232", "#858585", "#5B9BD5",
               "#ED7D31", "#A5A5A5", "#FFC000", "#4472C4", "#70AD47"]
rng = np.random.default_rng(42)
for ax, sh, title in [(axes[0], sh_tr, "Training set"),
                      (axes[1], sh_te, "Validation set")]:
    vals = sh[:, order]
    for i in range(len(order)):
        v = vals[:, i]
        col = shap_colors[i % len(shap_colors)]
        vp = ax.violinplot([v], positions=[i], widths=0.8, showextrema=False)
        for pc in vp["bodies"]:
            verts = pc.get_paths()[0].vertices
            verts[:, 0] = np.clip(verts[:, 0], i, np.inf)
            pc.set_facecolor(col)
            pc.set_edgecolor("black")
            pc.set_linewidth(1.2)
            pc.set_alpha(0.65)
        jit = rng.normal(loc=i - 0.18, scale=0.05, size=len(v))
        jit = np.clip(jit, i - 0.36, i - 0.06)
        ax.scatter(jit, v, color=col, alpha=0.75, s=14, edgecolors="none", zorder=3)
    bp = ax.boxplot([vals[:, i] for i in range(len(order))],
                    positions=np.arange(len(order)), widths=0.15,
                    patch_artist=True, showfliers=True,
                    boxprops=dict(facecolor="white", edgecolor="black", linewidth=1.4),
                    medianprops=dict(color="black", linewidth=1.6),
                    whiskerprops=dict(color="black", linewidth=1.4),
                    capprops=dict(color="black", linewidth=1.4),
                    flierprops=dict(marker="o", markerfacecolor="black",
                                    markeredgecolor="black", markersize=2.5, alpha=0.6))
    for k in ("boxes", "whiskers", "caps", "medians", "fliers"):
        for a in bp[k]:
            a.set_zorder(5)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(labels, rotation=32, ha="right", fontsize=13)
    ax.set_xlim(-0.5, len(order) - 0.4)
    ax.set_ylabel("SHAP value (contribution to log hazard)")
    ax.set_title(f"{title}: SHAP values of the 10 fusion-model features", pad=12)
    ax.axhline(0, color="grey", lw=1, ls=":")
    ax.grid(True, ls="--", alpha=0.4, axis="y")
plt.tight_layout()
out_png = os.path.join(FIG, "FigC5-1_Fig4C_SHAP_labeled.png")
plt.savefig(out_png, dpi=300, bbox_inches="tight")
plt.close(fig)
print("saved", out_png)
print("feature order:", [features[i] for i in order])
