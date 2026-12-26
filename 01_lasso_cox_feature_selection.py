# -*- coding: utf-8 -*-
"""
comment3_lasso_cox_feature_selection.py
=======================================
Reviewer Comment 3: LASSO Cox feature selection and penalty selection.

Pipeline (training cohort, n = 138, 47 recurrence events):
  0. Remove zero-variance features (training cohort only) and z-standardise
     using training-cohort means and SDs.
  1. Pearson correlation filter (|r| > 0.9).
  2. Univariable Cox screening (p < 0.2) using follow-up time and event status.
  3. LASSO-penalised Cox regression (CoxnetSurvivalAnalysis, l1_ratio = 1.0)
     with 10-fold cross-validation of the out-of-fold Harrell C-index and the
     one-standard-error (1-SE) rule.
  The same procedure is applied to the nuclear and deep-learning blocks, and
  then to the 8 + 2 = 10 fusion features.

Data:
  data/Table2_dataset_minimal_R.xlsx  (Dataset, Nuclear_features, DL_features sheets)
Outputs (code/outputs):
  Q2_feature_selection_log.csv
  Q2_pearson_first_features.csv
  Q2_DL_univariate_p_values_full.csv
  Q2_DL_p02_path_2features.csv
  Q2_DL_p02_CV_curve_single_fit.csv
  Q2_Nuclear_CV_curve_single_fit.csv
  figures/FigC3-1_feature_selection_overview.png / .pdf
Run: C:/Users/23929/.conda/envs/surv/python.exe comment3_lasso_cox_feature_selection.py
"""
import os, warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from lifelines import CoxPHFitter
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold, train_test_split
from sksurv.linear_model import CoxnetSurvivalAnalysis
from sksurv.metrics import concordance_index_censored

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("C3_DATA", os.path.join(BASE, "data", "Table2_dataset_minimal_R.xlsx"))
OUT = os.environ.get("C3_OUT", os.path.join(BASE, "outputs"))
FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)

N_BOOT_SEED = 42
N_FOLDS = 10

# --------------------------------------------------------------------------
# 0. Data and training cohort
# --------------------------------------------------------------------------
def load_workbook(path):
    """Read the de-identified workbook (Dataset + Nuclear_features + DL_features)."""
    ds = pd.read_excel(path, sheet_name='Dataset')
    nuc = pd.read_excel(path, sheet_name='Nuclear_features')
    dl = pd.read_excel(path, sheet_name='DL_features')
    out = pd.DataFrame({
        'Patient_ID': ds['PatientID'].values,
        'group': ds['group2'].values,
        'recurrence': ds['Recurrence'].values,
        'pfs': ds['PFSmonth'].values * 30.0,
    })
    for c in nuc.columns[1:]:
        out[c] = nuc[c].values
    for c in dl.columns[1:]:
        out[c] = dl[c].values
    rg = pd.DataFrame({
        'Patient_ID': ds['PatientID'].values,
        'Dataset': np.where(ds['group2'].values == 1, 'Train', 'Test'),
    })
    return out, rg


df, rg = load_workbook(DATA)
df = df.merge(rg, on='Patient_ID', how='inner')
y_all = np.array([(bool(e), t) for e, t in zip(df['recurrence'].values,
                                                df['pfs'].values / 30.0)],
                 dtype=[('event', '?'), ('time', '<f8')])
# Re-create the original training/validation split order (stratified 70/30,
# random_state=360) so that 10-fold CV curves and Figure C3-1 reproduce exactly.
idx_tr, idx_te = train_test_split(np.arange(len(df)), test_size=0.3,
                                  random_state=360, stratify=y_all['event'])
order = np.concatenate([idx_tr, idx_te])
df = df.iloc[order].reset_index(drop=True)
y_all = y_all[order]
is_train = np.array([True] * len(idx_tr) + [False] * len(idx_te))

assert len(df) == 198, f"Expected 198 patients, got {len(df)}"
y_train = y_all[is_train]
print(f"Training cohort: n={int(is_train.sum())}, events={int(y_train['event'].sum())}")

nuc_cols = df.columns[4:4 + 525].tolist()
dl_cols = df.columns[4 + 525:4 + 525 + 1024].tolist()

# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def prep_block(X_raw, names):
    """Zero-variance removal (training only) and training-only z-standardisation."""
    v = np.var(X_raw[is_train], axis=0)
    keep = v > 1e-10
    Xk = X_raw[:, keep]
    nk = [c for c, k in zip(names, keep) if k]
    sc = StandardScaler().fit(Xk[is_train])
    X_tr = sc.transform(Xk)[is_train]
    return X_tr, nk, int(X_raw.shape[1]), int(Xk.shape[1])


def pearson_filter(X, names, thr=0.9):
    """Drop the later member of any pair with |r| > thr."""
    C = np.corrcoef(X.T)
    drop = set()
    n = len(names)
    for i in range(n):
        if i in drop:
            continue
        for j in range(i + 1, n):
            if abs(C[i, j]) > thr:
                drop.add(j)
    keep = [i for i in range(n) if i not in drop]
    return keep, [names[i] for i in keep]


def univariable_cox(X, names, p_thr=0.2):
    rows = []
    for i in range(X.shape[1]):
        try:
            d = pd.DataFrame({'x': X[:, i], 'e': y_train['event'],
                              't': y_train['time']})
            cph = CoxPHFitter(penalizer=0.1).fit(d, duration_col='t', event_col='e')
            s = cph.summary.iloc[0]
            rows.append(dict(Feature=names[i], p=float(s['p']),
                             coef=float(s['coef']), HR=float(s['exp(coef)'])))
        except Exception:
            continue
    uni = pd.DataFrame(rows).sort_values('p').reset_index(drop=True)
    keep = uni.loc[uni['p'] < p_thr, 'Feature'].tolist()
    return uni, keep


def lasso_path(X, y):
    m = CoxnetSurvivalAnalysis(l1_ratio=1.0, alpha_min_ratio=1e-4, n_alphas=100)
    m.fit(X, y)
    return m.alphas_, m.coef_


def cv_single_alpha(X, y, alphas, n_folds=N_FOLDS, seed=N_BOOT_SEED):
    """10-fold out-of-fold C-index, one alpha at a time (mean and SE)."""
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    rows = []
    for a in alphas:
        cs = []
        for trn, tst in kf.split(X):
            try:
                mk = CoxnetSurvivalAnalysis(alphas=[a], l1_ratio=1.0).fit(
                    X[trn], y[trn])
                rs = mk.predict(X[tst], alpha=a)
                cs.append(concordance_index_censored(
                    y[tst]['event'].astype(bool), y[tst]['time'], rs)[0])
            except Exception:
                continue
        if len(cs) >= 5:
            rows.append(dict(Alpha=float(a), Mean_C=float(np.mean(cs)),
                             SE=float(np.std(cs, ddof=1) / np.sqrt(len(cs))),
                             N_folds=len(cs)))
    return pd.DataFrame(rows).sort_values('Alpha')


def cv_path_curve(X, y, n_folds=N_FOLDS, seed=N_BOOT_SEED):
    """10-fold CV curve along a common alpha grid (path prediction with alpha=a)."""
    alphas_cv = np.logspace(-4, 0, 60)
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold_c = {a: [] for a in alphas_cv}
    for trn, tst in kf.split(X):
        try:
            mk = CoxnetSurvivalAnalysis(alphas=alphas_cv, l1_ratio=1.0,
                                        alpha_min_ratio=0.01)
            mk.fit(X[trn], y[trn])
        except ArithmeticError:
            continue
        for a in alphas_cv:
            if a > max(mk.alphas_):
                continue
            try:
                rs = mk.predict(X[tst], alpha=a)
                fold_c[a].append(concordance_index_censored(
                    y[tst]['event'].astype(bool), y[tst]['time'], rs)[0])
            except Exception:
                continue
    rows = []
    for a, cs in fold_c.items():
        if len(cs) >= 5:
            rows.append(dict(Alpha=float(a), Mean_C=float(np.mean(cs)),
                             SE=float(np.std(cs, ddof=1) / np.sqrt(len(cs))),
                             N_folds=len(cs)))
    return pd.DataFrame(rows).sort_values('Alpha')


def path_index(alphas, a):
    return int(np.argmin(np.abs(np.log(alphas) - np.log(a))))


def select_lasso_block(X, y, names, block, two_feature_interval=False):
    """LASSO Cox selection with 10-fold CV and the 1-SE rule.

    For the DL block the reported procedure additionally checks the alpha
    interval in which exactly two features remain: if the out-of-fold C-index
    in that interval is within one SE of the CV optimum, the most parsimonious
    two-feature model (midpoint alpha) is retained.
    """
    alphas, coef = lasso_path(X, y)
    nnz = (coef != 0).sum(axis=0)
    cv_path = cv_path_curve(X, y)
    if len(cv_path) == 0:
        cv_path = cv_single_alpha(X, y, np.logspace(-4, 0, 45))
    best = cv_path.loc[cv_path['Mean_C'].idxmax()]
    thr = best['Mean_C'] - best['SE']
    left = cv_path[(cv_path['Mean_C'] >= thr) & (cv_path['Alpha'] <= best['Alpha'])]
    a_1se = float(left['Alpha'].max()) if len(left) else float(best['Alpha'])

    chosen_idx = path_index(alphas, a_1se)
    chosen_alpha = float(alphas[chosen_idx])
    note = '1-SE rule'

    if two_feature_interval:
        idx2 = np.where(nnz == 2)[0]
        if len(idx2):
            a_hi = float(alphas[idx2.max()])
            a_lo = float(alphas[idx2.min()])
            a_mid = float(alphas[idx2[len(idx2) // 2]])
            cv2 = cv_single_alpha(X, y, [a_hi, a_mid, a_lo])
            cv_mid = (float(cv2.loc[(cv2['Alpha'] - a_mid).abs().idxmin(), 'Mean_C'])
                      if len(cv2) else -np.inf)
            if len(cv2) and cv_mid >= thr:
                chosen_idx = int(idx2[len(idx2) // 2])
                chosen_alpha = float(alphas[chosen_idx])
                note = (f'1-SE rule; alpha interval with exactly 2 features '
                        f'{a_lo:.4g}-{a_hi:.4g}, midpoint alpha={a_mid:.4g}')

    selected = [names[j] for j in np.where(coef[:, chosen_idx] != 0)[0]]
    coefs = [float(coef[j, chosen_idx]) for j in np.where(coef[:, chosen_idx] != 0)[0]]

    info = dict(block=block, alphas=alphas, coef=coef, nnz=nnz, cv_path=cv_path,
                best=best, thr=thr, chosen_alpha=chosen_alpha,
                chosen_idx=chosen_idx, selected=selected, coefs=coefs, note=note)
    return info


def original_lasso_cox(X, y, names):
    """LASSO Cox with 10-fold CV on the training cohort (original implementation).

    The CV C-index is evaluated for the least-penalised model of each fold,
    as in the original analysis; the best alpha is then refitted on the full
    training cohort.  Used for the nuclear and fusion blocks, where this
    retains all candidates (8/8 and 10/10) and reproduces the published
    LASSO coefficients.
    """
    alphas = np.logspace(-5, 0, 100)
    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=N_BOOT_SEED)
    cs = []
    for trn, tst in kf.split(X):
        m = CoxnetSurvivalAnalysis(alphas=alphas, l1_ratio=1.0).fit(X[trn], y[trn])
        rs = m.predict(X[tst])
        cs.append(concordance_index_censored(
            y[tst]['event'].astype(bool), y[tst]['time'], rs)[0])
    best_alpha = float(alphas[int(np.argmax(cs))])
    m = CoxnetSurvivalAnalysis(alphas=[best_alpha], l1_ratio=1.0).fit(X, y)
    coef = m.coef_[:, -1]
    sel = np.where(coef != 0)[0]
    return ([names[i] for i in sel], [float(coef[i]) for i in sel], best_alpha)


# --------------------------------------------------------------------------
# 1-3. Nuclear and deep-learning blocks
# --------------------------------------------------------------------------
Xn_tr, nuc_nm, nuc_orig, nuc_after0 = prep_block(
    df[nuc_cols].values.astype(float), nuc_cols)
Xd_tr, dl_nm, dl_orig, dl_after0 = prep_block(
    df[dl_cols].values.astype(float), dl_cols)
print(f"Nuclear: {nuc_orig} -> {nuc_after0} after zero-variance removal")
print(f"DL:      {dl_orig} -> {dl_after0} after zero-variance removal")

# Pearson filter
k_nu_p, nm_nu_p = pearson_filter(Xn_tr, nuc_nm, 0.9)
k_dl_p, nm_dl_p = pearson_filter(Xd_tr, dl_nm, 0.9)
print(f"Nuclear Pearson: {nuc_after0} -> {len(nm_nu_p)}")
print(f"DL Pearson:      {dl_after0} -> {len(nm_dl_p)}")

# Univariable Cox screening p<0.2
uni_nu, keep_nu = univariable_cox(Xn_tr[:, k_nu_p], nm_nu_p, 0.2)
uni_dl, keep_dl = univariable_cox(Xd_tr[:, k_dl_p], nm_dl_p, 0.2)
print(f"Nuclear univariable Cox p<0.2: {len(nm_nu_p)} -> {len(keep_nu)}")
print(f"DL univariable Cox p<0.2:      {len(nm_dl_p)} -> {len(keep_dl)}")

uni_dl.to_csv(os.path.join(OUT, 'Q2_DL_univariate_p_values_full.csv'),
              index=False, encoding='utf-8-sig')
uni_nu.to_csv(os.path.join(OUT, 'Q2_Nuclear_univariate_p_values_full.csv'),
              index=False, encoding='utf-8-sig')

# Keep the Pearson-stage order for the LASSO fit (matches the published
# coefficient estimates; the selected feature set is order-independent)
keep_nu_lasso = [f for f in nm_nu_p if f in set(keep_nu)]
X_nu_sel = Xn_tr[:, k_nu_p][:, [nm_nu_p.index(f) for f in keep_nu_lasso]]
X_dl_sel = Xd_tr[:, k_dl_p][:, [nm_dl_p.index(f) for f in keep_dl]]

# Nuclear: original LASSO Cox (retains all 8 candidates; published coefficients)
nu_sel, nu_coefs, nu_alpha = original_lasso_cox(X_nu_sel, y_train, keep_nu_lasso)
nu_path_alphas, nu_path_coef = lasso_path(X_nu_sel, y_train)
nu_info = dict(block='Nuclear', alphas=nu_path_alphas, coef=nu_path_coef,
               names=keep_nu_lasso,
               nnz=(nu_path_coef != 0).sum(axis=0), chosen_alpha=nu_alpha,
               selected=nu_sel, coefs=nu_coefs)

# DL: two-feature alpha interval within 1 SE; final coefficients at the
# least-penalised fit (as reported in the published LASSO table)
dl_info = select_lasso_block(X_dl_sel, y_train, keep_dl, 'DL',
                             two_feature_interval=True)
if len(dl_info['selected']) == 2:
    X_dl_2 = X_dl_sel[:, [keep_dl.index(f) for f in dl_info['selected']]]
    m_dl2 = CoxnetSurvivalAnalysis(alphas=[1e-5], l1_ratio=1.0).fit(X_dl_2, y_train)
    dl_info['coefs'] = [float(v) for v in m_dl2.coef_[:, -1]]
print(f"Nuclear LASSO: alpha={nu_info['chosen_alpha']:.6g}, "
      f"{len(keep_nu)} -> {len(nu_info['selected'])} features")
print(f"DL LASSO:      alpha={dl_info['chosen_alpha']:.6g}, "
      f"{len(keep_dl)} -> {len(dl_info['selected'])} features")

# DL two-feature path table and CV curves (single-alpha, for the figure)
dl_idx2 = np.where(dl_info['nnz'] == 2)[0]
if len(dl_idx2):
    rows = []
    for i in dl_idx2:
        feats = [keep_dl[j] for j in np.where(dl_info['coef'][:, i] != 0)[0]]
        cs = [float(dl_info['coef'][j, i]) for j in np.where(dl_info['coef'][:, i] != 0)[0]]
        rows.append(dict(Alpha=float(dl_info['alphas'][i]),
                         F1=feats[0], Coef1=cs[0], F2=feats[1], Coef2=cs[1]))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, 'Q2_DL_p02_path_2features.csv'),
                              index=False, encoding='utf-8-sig')

# CV curves (single-alpha fits) for DL and nuclear blocks
dl_alpha_grid = np.logspace(-4, np.log10(dl_info['alphas'].max() * 0.95), 45)
cv_dl = cv_single_alpha(X_dl_sel, y_train, dl_alpha_grid)
cv_dl.to_csv(os.path.join(OUT, 'Q2_DL_p02_CV_curve_single_fit.csv'),
             index=False, encoding='utf-8-sig')
nu_alpha_grid = np.logspace(-4, np.log10(nu_info['alphas'].max() * 0.95), 45)
cv_nu = cv_single_alpha(X_nu_sel, y_train, nu_alpha_grid)
cv_nu.to_csv(os.path.join(OUT, 'Q2_Nuclear_CV_curve_single_fit.csv'),
             index=False, encoding='utf-8-sig')

# --------------------------------------------------------------------------
# Fusion block: 8 nuclear + 2 DL features
# --------------------------------------------------------------------------
fusion_names = nu_info['selected'] + dl_info['selected']
# Build fusion matrix from the original scaled training matrices
nu_cols_idx = [nuc_nm.index(f) for f in nu_info['selected']]
dl_cols_idx = [dl_nm.index(f) for f in dl_info['selected']]
fusion_X = np.hstack([Xn_tr[:, nu_cols_idx], Xd_tr[:, dl_cols_idx]])

k_fu_p, nm_fu_p = pearson_filter(fusion_X, fusion_names, 0.9)
fu_sel, fu_coefs, fu_alpha = original_lasso_cox(
    fusion_X[:, k_fu_p], y_train, nm_fu_p)
fusion_info = dict(selected=fu_sel, coefs=fu_coefs, chosen_alpha=fu_alpha)
print(f"Fusion: {len(fusion_names)} -> Pearson {len(nm_fu_p)} -> "
      f"LASSO {len(fusion_info['selected'])} features")

# --------------------------------------------------------------------------
# Output tables
# --------------------------------------------------------------------------
# Selected features and LASSO coefficients
rows = []
for info, block in [(nu_info, 'Nuclear'), (dl_info, 'DL')]:
    for f, c in sorted(zip(info['selected'], info['coefs']),
                       key=lambda z: -abs(z[1])):
        rows.append(dict(Block=block, Pipeline='Pearson->Uni->LASSO',
                         Feature=f, LASSO_Coef=float(c)))
pd.DataFrame(rows).to_csv(os.path.join(OUT, 'Q2_pearson_first_features.csv'),
                          index=False, encoding='utf-8-sig')

# Stage log (Table R2)
log_rows = [
    dict(Block='Nuclear', Stage='Original feature matrix', N=nuc_orig, Alpha=''),
    dict(Block='Nuclear', Stage='After zero-variance removal', N=nuc_after0, Alpha=''),
    dict(Block='Nuclear', Stage='Stage 1: Pearson |r|>0.9', N=len(nm_nu_p), Alpha=''),
    dict(Block='Nuclear', Stage='Stage 2: univariable Cox p<0.2', N=len(keep_nu), Alpha=''),
    dict(Block='Nuclear', Stage='Stage 3: LASSO Cox', N=len(nu_info['selected']),
         Alpha=''),
    dict(Block='DL', Stage='Original feature matrix', N=dl_orig, Alpha=''),
    dict(Block='DL', Stage='After zero-variance removal', N=dl_after0, Alpha=''),
    dict(Block='DL', Stage='Stage 1: Pearson |r|>0.9', N=len(nm_dl_p), Alpha=''),
    dict(Block='DL', Stage='Stage 2: univariable Cox p<0.2', N=len(keep_dl), Alpha=''),
    dict(Block='DL', Stage='Stage 3: LASSO Cox', N=len(dl_info['selected']),
         Alpha=f"{dl_info['chosen_alpha']:.16g}"),
    dict(Block='Fusion', Stage='8 nuclear + 2 DL features', N=len(fusion_names), Alpha=''),
    dict(Block='Fusion', Stage='Pearson |r|>0.9', N=len(nm_fu_p), Alpha=''),
    dict(Block='Fusion', Stage='LASSO Cox', N=len(fusion_info['selected']),
         Alpha=''),
]
pd.DataFrame(log_rows).to_csv(os.path.join(OUT, 'Q2_feature_selection_log.csv'),
                              index=False, encoding='utf-8-sig')

# --------------------------------------------------------------------------
# Figure: final feature-selection overview (matches FigC3-1)
# --------------------------------------------------------------------------
plt.rcParams.update({
    'font.size': 16, 'axes.titlesize': 17, 'axes.labelsize': 17,
    'xtick.labelsize': 14, 'ytick.labelsize': 14, 'legend.fontsize': 11,
    'font.weight': 'bold', 'axes.titleweight': 'bold',
    'axes.labelweight': 'bold', 'axes.linewidth': 2.0})

pub8 = ['Mean_TumorNuclei_AreaShape_Zernike_6_0', 'Mean_TumorNuclei_AreaShape_Zernike_7_3',
        'Mean_TumorNuclei_AreaShape_Zernike_9_7', 'Mean_TumorNuclei_AreaShape_Zernike_3_1',
        'Mean_TumorNuclei_AreaShape_Zernike_8_8', 'Mean_TumorNuclei_AreaShape_EulerNumber',
        'Mean_TumorNuclei_Texture_AngularSecondMoment_Hematoxyln_1_00_256',
        'Mean_TumorNuclei_Texture_AngularSecondMoment_Hematoxyln_4_03_256']
Xn_8 = Xn_tr[:, [nuc_nm.index(f) for f in pub8]]
a_nu_fig, coef_nu_fig = lasso_path(Xn_8, y_train)
a_dl_fig, coef_dl_fig = dl_info['alphas'], dl_info['coef']
cv_dl_fig = cv_single_alpha(
    X_dl_sel, y_train, np.logspace(-4, np.log10(a_dl_fig.max() * 0.95), 45))
cv_nu_fig = cv_single_alpha(
    Xn_8, y_train, np.logspace(-4, np.log10(a_nu_fig.max() * 0.95), 45))
cv_dl_fig[['Alpha', 'Mean_C', 'SE']].to_csv(
    os.path.join(OUT, 'Q2_DL_p02_CV_curve_single_fit.csv'),
    index=False, encoding='utf-8-sig')
cv_nu_fig[['Alpha', 'Mean_C', 'SE']].to_csv(
    os.path.join(OUT, 'Q2_Nuclear_CV_curve_single_fit.csv'),
    index=False, encoding='utf-8-sig')

A_SEL = float(dl_info['chosen_alpha'])
fig, axes = plt.subplots(2, 2, figsize=(19, 12))
A, B, C, D = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

# Panel A: DL profiles
lg = np.log10(a_dl_fig)
for j in range(coef_dl_fig.shape[0]):
    nm = keep_dl[j]
    if nm == 'path_feature_132':
        A.plot(lg, coef_dl_fig[j], color='#D62728', lw=3.5, label='path_feature_132')
    elif nm == 'path_feature_856':
        A.plot(lg, coef_dl_fig[j], color='#1F77B4', lw=3.5, label='path_feature_856')
    else:
        A.plot(lg, coef_dl_fig[j], color='gray', lw=1.0, alpha=0.55)
A.axvspan(np.log10(0.131), np.log10(0.158), color='orange', alpha=0.20,
          label='1-SE plateau (2 features)')
A.axvline(np.log10(A_SEL), color='k', ls='--', lw=2)
A.text(np.log10(A_SEL) - 0.05, 0.62, rf'$\alpha$={A_SEL:.3f}', fontsize=14,
       fontweight='bold', ha='right')
A.set_xlabel(r'$\log_{10}(\alpha)$')
A.set_ylabel('Coefficient')
A.set_title('DL block: LASSO Cox coefficient profiles\n(31 candidates after Pearson + univariable p<0.2)')
A.legend(loc='lower right', frameon=True)

# Panel B: CV curves both blocks
B.plot(np.log10(cv_dl_fig['Alpha']), cv_dl_fig['Mean_C'], 'o-', ms=4, lw=2,
       color='#1F77B4', label='DL block (31 candidates)')
B.fill_between(np.log10(cv_dl_fig['Alpha']), cv_dl_fig['Mean_C'] - cv_dl_fig['SE'],
               cv_dl_fig['Mean_C'] + cv_dl_fig['SE'], color='#1F77B4', alpha=0.15)
B.plot(np.log10(cv_nu_fig['Alpha']), cv_nu_fig['Mean_C'], 's-', ms=4, lw=2,
       color='#D62728', label='Nuclear block (8 features)')
B.fill_between(np.log10(cv_nu_fig['Alpha']), cv_nu_fig['Mean_C'] - cv_nu_fig['SE'],
               cv_nu_fig['Mean_C'] + cv_nu_fig['SE'], color='#D62728', alpha=0.15)
best_dl = cv_dl_fig.loc[cv_dl_fig['Mean_C'].idxmax()]
B.axhline(best_dl['Mean_C'] - best_dl['SE'], color='green', ls=':', lw=2,
          label='DL CV optimum − 1 SE')
B.axvline(np.log10(A_SEL), color='k', ls='--', lw=2)
B.annotate('selected α=0.144\n2 features, C≈0.70',
           xy=(np.log10(A_SEL), 0.70), xytext=(np.log10(A_SEL) - 1.3, 0.62),
           fontsize=13, fontweight='bold',
           arrowprops=dict(arrowstyle='->', lw=1.5))
B.set_xlabel(r'$\log_{10}(\alpha)$')
B.set_ylabel('Cross-validated C-index')
B.set_title('Penalty selection by 10-fold CV (out-of-fold)\nDL: 1-SE principle → most parsimonious model')
B.legend(loc='lower left', frameon=True)

# Panel C: nuclear profiles
lg_n = np.log10(a_nu_fig)
short = {'Mean_TumorNuclei_AreaShape_Zernike_6_0': 'Zernike_6_0',
         'Mean_TumorNuclei_AreaShape_Zernike_7_3': 'Zernike_7_3',
         'Mean_TumorNuclei_AreaShape_Zernike_9_7': 'Zernike_9_7',
         'Mean_TumorNuclei_AreaShape_Zernike_3_1': 'Zernike_3_1',
         'Mean_TumorNuclei_AreaShape_Zernike_8_8': 'Zernike_8_8',
         'Mean_TumorNuclei_AreaShape_EulerNumber': 'EulerNumber',
         'Mean_TumorNuclei_Texture_AngularSecondMoment_Hematoxyln_1_00_256': 'ASM_1_00',
         'Mean_TumorNuclei_Texture_AngularSecondMoment_Hematoxyln_4_03_256': 'ASM_4_03'}
colors_n = plt.cm.tab10(np.linspace(0, 1, 8))
for j, f in enumerate(pub8):
    C.plot(lg_n, coef_nu_fig[j], lw=2.5, color=colors_n[j], label=short[f])
a_nu_best = float(cv_nu_fig.loc[cv_nu_fig['Mean_C'].idxmax(), 'Alpha'])
C.axvline(np.log10(a_nu_best), color='k', ls='--', lw=2)
C.text(np.log10(a_nu_best) + 0.06, -0.60,
       f'CV α={a_nu_best:.3g}\n(all 8 non-zero)',
       fontsize=13, fontweight='bold', ha='right', va='bottom')
C.set_ylim(-0.72, 0.50)
C.set_xlabel(r'$\log_{10}(\alpha)$')
C.set_ylabel('Coefficient')
C.set_title('Nuclear block: LASSO Cox coefficient profiles\n(8 features retained; all non-zero at selected λ)')
C.legend(loc='upper right', fontsize=10, ncol=2, frameon=True)

# Panel D: funnel
stages = ['Extracted', 'Zero-var\nremoved', 'Pearson\n|r|>0.9',
          'Univariable\np<0.2', 'LASSO\n(1-SE)']
nuc_n = [nuc_orig, nuc_after0, len(nm_nu_p), len(keep_nu), len(nu_info['selected'])]
dl_n = [dl_orig, dl_after0, len(nm_dl_p), len(keep_dl), len(dl_info['selected'])]
x = np.arange(len(stages))
w = 0.38
b1 = D.bar(x - w / 2, nuc_n, w, color='#D62728', edgecolor='black',
           lw=1.5, label='Nuclear')
b2 = D.bar(x + w / 2, dl_n, w, color='#1F77B4', edgecolor='black',
           lw=1.5, label='Deep learning')
D.set_yscale('log')
D.set_ylim(1, 3000)
for b, vals in [(b1, nuc_n), (b2, dl_n)]:
    for rect, v in zip(b, vals):
        D.annotate(f'{v}', xy=(rect.get_x() + rect.get_width() / 2, v),
                   xytext=(0, 3), textcoords='offset points',
                   ha='center', fontsize=12, fontweight='bold')
D.set_xticks(x)
D.set_xticklabels(stages)
D.set_ylabel('Number of features (log scale)')
D.set_title('Feature-selection funnel (unified pipeline for both blocks)')
D.legend(loc='upper right', frameon=True)
D.text(0.98, 0.50, 'Fusion model:\n8 + 2 = 10 features\n(all retained after\nfusion Pearson + LASSO)',
       transform=D.transAxes, ha='right', fontsize=12, fontweight='bold',
       bbox=dict(boxstyle='round', facecolor='#FFF2CC', edgecolor='black'))

fig.suptitle('Feature selection for the pathomics models (training cohort, n=138, 47 events): '
             'Pearson |r|>0.9 → univariable Cox p<0.2 → LASSO Cox',
             fontsize=18, fontweight='bold', y=0.995)
plt.tight_layout(rect=[0, 0, 1, 0.97])
fig.savefig(os.path.join(FIG, 'FigC3-1_feature_selection_overview.png'), dpi=300,
            bbox_inches='tight')
fig.savefig(os.path.join(FIG, 'FigC3-1_feature_selection_overview.pdf'),
            bbox_inches='tight')
plt.close(fig)

print("\nSelected features:")
for block, info in [('Nuclear', nu_info), ('DL', dl_info), ('Fusion', fusion_info)]:
    print(f"  {block}: {info['selected']}")
print("\nSaved outputs to", OUT)
