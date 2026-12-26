# -*- coding: utf-8 -*-
"""calibration_curve_revision.py

Figure 5B calibration curves (1-, 3- and 5-year recurrence) for the fusion model,
computed from the de-identified patient-level workbook and the published baseline
survival table.  Method: predicted probabilities are divided into five quantile
bins; x = mean predicted probability in each bin; y = observed recurrence rate
(binary recurrence status at the time horizon) in each bin; error bars = 95%
bootstrap CI of the observed rate (1,000 resamples, bin boundaries fixed); the
legend reports the Brier score at each time horizon.  Colours follow the previous
Figure 5B: blue = 1 year, green = 3 years, red = 5 years.

Inputs (relative to this script):
  data/Table2_dataset_minimal_R.xlsx   (Dataset sheet)
  data/Q3_baseline_survival_S0.csv     (Fusion baseline survival S0 at 12/36/60 months)

Outputs:
  figures/FigC5-2_Fig5B_calibration_training.{png,pdf,svg}
  figures/FigC5-3_Fig5B_calibration_validation.{png,pdf,svg}
  tables/Q4_calibration_bins_values.csv
  tables/Q4_fig5B_calibration_values_cohort_level.csv
"""
import os
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import brier_score_loss

warnings.filterwarnings("ignore")

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("CAL_DATA", os.path.join(BASE, "data", "Table2_dataset_minimal_R.xlsx"))
S0_TABLE = os.environ.get("CAL_S0", os.path.join(BASE, "data", "Q3_baseline_survival_S0.csv"))
FIG_DIR = os.path.join(BASE, "outputs", "figures")
TABLE_DIR = os.path.join(BASE, "outputs")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(TABLE_DIR, exist_ok=True)

SEED = 42
TIMES = [12, 36, 60]
TIME_LABEL = {12: "1-year", 36: "3-year", 60: "5-year"}
# Colours identical to the previous Figure 5B (blue 1 year, green 3 years, red 5 years)
TIME_COLOR = {12: "#1f77b4", 36: "#2ca02c", 60: "#d62728"}
TIME_MARKER = {12: "o", 36: "s", 60: "^"}
OUT_YLABEL = "Observed recurrence probability"


def export_figure(fig, base, formats=("png", "pdf", "svg"), dpi=300):
    for ext in formats:
        fig.savefig(f"{base}.{ext}", dpi=dpi, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# B3 calibration calculation (provided code, kept unchanged)
# ---------------------------------------------------------------------------
def _calib_curve(y, s, n_bins=5):
    """Quantile-bin calibration: returns (mean_pred, observed_rate, n) arrays."""
    edges = np.unique(np.quantile(s, np.linspace(0, 1, n_bins + 1)))
    if len(edges) < 3:
        edges = np.array([s.min(), s.max()])
    ids = np.clip(np.digitize(s, edges[1:-1], right=True),
                  0, len(edges) - 2)
    xs, ys, ns = [], [], []
    for b in range(len(edges) - 1):
        m = ids == b
        if m.sum() == 0:
            continue
        xs.append(s[m].mean())
        ys.append(y[m].mean())
        ns.append(int(m.sum()))
    return np.array(xs), np.array(ys), np.array(ns)


def _calib_ci(y, s, n_bins=5, n_boot=1000, seed=SEED):
    """Quantile-bin point estimates and bootstrap 95% CI of observed rates.

    Bin edges are fixed at the original-data quantiles; each bootstrap resample
    is summarised within the same bins, and the 2.5th-97.5th percentiles give
    the 95% CI. Returns (xs, ys, lo, hi).
    """
    y = np.asarray(y)
    s = np.asarray(s, dtype=float)
    edges = np.unique(np.quantile(s, np.linspace(0, 1, n_bins + 1)))
    if len(edges) < 3:
        edges = np.array([s.min(), s.max()])
    ids = np.clip(np.digitize(s, edges[1:-1], right=True),
                  0, len(edges) - 2)
    xs, ys = [], []
    for b in range(len(edges) - 1):
        m = ids == b
        if m.sum():
            xs.append(s[m].mean())
            ys.append(y[m].mean())
    rng = np.random.RandomState(seed)
    boot = []
    for _ in range(n_boot):
        idx = rng.choice(len(y), len(y), replace=True)
        rates = []
        for b in range(len(edges) - 1):
            m = ids[idx] == b
            rates.append(y[idx][m].mean() if m.sum() else np.nan)
        boot.append(rates)
    boot = np.array(boot, dtype=float)
    lo = np.nanpercentile(boot, 2.5, axis=0)
    hi = np.nanpercentile(boot, 97.5, axis=0)
    return np.array(xs), np.array(ys), lo[:len(xs)], hi[:len(xs)]


def _calib_single(out, df, split):
    """Calibration curve for one cohort (1/3/5 years; five quantile bins)."""
    fig, ax = plt.subplots(figsize=(5.2, 4.8))
    seed_off = 0 if split == "train" else 1
    rows = []
    n = len(df)
    for i, tt in enumerate(TIMES):
        s = df[f"pred{tt}"].values
        y = df[f"y{tt}"].values
        xs, ys, ci_lo, ci_hi = _calib_ci(
            y, s, n_bins=5, n_boot=1000, seed=SEED + seed_off + i)
        _, _, ns = _calib_curve(y, s, n_bins=5)
        brier = brier_score_loss(y, s)
        col = TIME_COLOR[tt]
        err_lo = np.maximum(ys - ci_lo, 0)
        err_hi = np.maximum(ci_hi - ys, 0)
        ax.errorbar(xs, ys, yerr=[err_lo, err_hi], fmt="none",
                    ecolor=col, elinewidth=1.0, capsize=3,
                    alpha=0.85, zorder=3)
        ax.plot(xs, ys, marker=TIME_MARKER[tt], ms=4.5, lw=1.8,
                color=col, label=f"{TIME_LABEL[tt]}: Brier = {brier:.3f}",
                solid_capstyle="round", zorder=4)
        rows += [dict(Model="fusion",
                      Cohort=("training" if split == "train" else "validation"),
                      Time=TIME_LABEL[tt], Bin=b + 1,
                      Mean_predicted=round(float(xs[b]), 4),
                      Observed_rate=round(float(ys[b]), 4),
                      CI_lower=round(float(ci_lo[b]), 4),
                      CI_upper=round(float(ci_hi[b]), 4),
                      N=int(ns[b]),
                      Brier_at_t=round(float(brier), 4))
                 for b in range(len(xs))]
        # save cohort-level predicted/observed values (for Table R6)
        out.setdefault("cohort_rows", []).append(dict(
            Cohort=("Training" if split == "train" else "Validation"),
            Horizon_months=tt,
            Predicted_probability=round(float(s.mean()), 3),
            Observed_probability=round(float(y.mean()), 3)))

    # Legend entry explaining the error bars (same wording as the previous Figure 5B legend)
    ax.errorbar([np.nan], [np.nan], yerr=[0.1], fmt="none",
                ecolor="#555555", elinewidth=1.0, capsize=3,
                label="Error bars: bootstrap 95% CI (KM)")
    ax.plot([0, 1], [0, 1], color="#555555", lw=1.0, ls="--",
            alpha=0.8, label="Ideal calibration (dashed diagonal)", zorder=1)

    ax.set_xlabel("Predicted recurrence probability", fontsize=12)
    ax.set_ylabel(OUT_YLABEL, fontsize=12)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xticks(np.arange(0, 1.01, 0.2))
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.tick_params(labelsize=10)
    ax.grid(alpha=0.3, linestyle="-", linewidth=0.5)

    title_map = {
        "train": f"Calibration \u2014 Training cohort (n={n})",
        "test":  f"Calibration \u2014 Validation cohort (n={n})",
    }
    ax.set_title(title_map[split], fontsize=13, fontweight="bold", pad=10)

    ax.legend(loc="lower right", fontsize=6.2, frameon=True,
              framealpha=0.9, edgecolor="lightgray",
              handlelength=1.1, borderpad=0.35, labelspacing=0.30,
              handletextpad=0.4, title="Brier score (binary-at-t)",
              title_fontsize=6.2)
    fig.tight_layout()
    export_figure(fig, os.path.join(out["fig_dir"],
                                    f"FigC5-{'2' if split == 'train' else '3'}"
                                    f"_Fig5B_calibration_"
                                    f"{'training' if split == 'train' else 'validation'}"))
    return rows


def main():
    ds = pd.read_excel(DATA, sheet_name="Dataset")
    s0 = pd.read_csv(S0_TABLE)
    s0f = (s0[s0["Model"] == "Fusion"]
           .set_index("t_months")["S0_baseline_survival"].to_dict())
    all_rows = []
    out = {"fig_dir": FIG_DIR}
    for split, g2 in [("train", 1), ("test", 2)]:
        d = ds[ds["group2"] == g2].copy()
        for tt in TIMES:
            d[f"y{tt}"] = ((d["PFSmonth"].values <= tt) &
                           (d["Recurrence"].values == 1)).astype(int)
        # predicted recurrence probability: 1 - S0(t)^exp(LP), exp(LP) = Fusion_Risk_Score
        for tt in TIMES:
            d[f"pred{tt}"] = 1 - s0f[tt] ** d["Fusion_Risk_Score"].values
        all_rows += _calib_single(out, d, split)
    bins = pd.DataFrame(all_rows)
    bins = bins[["Model", "Cohort", "Time", "Bin", "Mean_predicted",
                 "Observed_rate", "CI_lower", "CI_upper", "N", "Brier_at_t"]]
    bins.to_csv(os.path.join(TABLE_DIR, "Q4_calibration_bins_values.csv"),
                index=False, encoding="utf-8-sig")
    cohort = pd.DataFrame(out["cohort_rows"])
    cohort.to_csv(os.path.join(TABLE_DIR,
                               "Q4_fig5B_calibration_values_cohort_level.csv"),
                  index=False, encoding="utf-8-sig")
    print(bins.to_string(index=False))
    print(cohort.to_string(index=False))


if __name__ == "__main__":
    main()
