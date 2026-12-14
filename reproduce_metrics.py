"""
Reproduce the model benchmark of the paper (Table 1: AUC / ECE / Brier, with 95%
bootstrap intervals) from de-identified per-shot predictions only.

    python reproduce_metrics.py

This reads ONLY data/test_predictions.csv, which holds, for each of the 5,109
held-out test shots, the shot outcome `goal` (0/1) and one predicted-probability
column per model:

    p_logit  p_rf  p_xgb  p_svm  p_nn  p_ebm_noint  p_eps

No shot features, player, team, or match identifiers are included, so nothing
proprietary is redistributed; AUC, ECE, Brier and the calibration check depend only
on (probability, outcome) pairs and are therefore fully reproducible from this file.
The paired EPS-vs-rival comparison uses shared bootstrap indices, exactly as in the
paper, so the gaps are compared on the same resampled shots.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, brier_score_loss

B = 3000                      # bootstrap resamples (paper uses 3,000)
rng = np.random.default_rng(42)

MODELS = {
    "p_logit": "Logistic Reg.", "p_rf": "Random Forest", "p_xgb": "XGBoost",
    "p_svm": "SVM (RBF)", "p_nn": "Neural Net", "p_ebm_noint": "EBM (no inter.)",
    "p_eps": "EBM (EPS)",
}


def ece(y, p, K=20):
    """Expected Calibration Error with K equal-width bins (paper: K=20)."""
    edges = np.linspace(0, 1, K + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, K - 1)
    e = 0.0
    for k in range(K):
        m = idx == k
        if m.any():
            e += abs(y[m].mean() - p[m].mean()) * m.sum() / len(p)
    return e


df = pd.read_csv("data/test_predictions.csv")
y = df["goal"].to_numpy(int)
n = len(y)
print(f"test shots = {n}   goal rate = {y.mean():.4f}\n")

# ---- point estimates ---------------------------------------------------------
point = {c: dict(AUC=roc_auc_score(y, df[c]), ECE=ece(y, df[c].to_numpy()),
                 Brier=brier_score_loss(y, df[c])) for c in MODELS}

# ---- paired bootstrap (shared indices across models) -------------------------
boot = {c: {k: [] for k in ("AUC", "ECE", "Brier")} for c in MODELS}
delta = {c: {k: [] for k in ("AUC", "ECE", "Brier")} for c in MODELS if c != "p_eps"}
P = {c: df[c].to_numpy() for c in MODELS}
for _ in range(B):
    idx = rng.integers(0, n, n)
    yb = y[idx]
    if yb.sum() == 0 or yb.sum() == n:
        continue
    cache = {}
    for c in MODELS:
        pb = P[c][idx]
        a, e, br = roc_auc_score(yb, pb), ece(yb, pb), brier_score_loss(yb, pb)
        boot[c]["AUC"].append(a); boot[c]["ECE"].append(e); boot[c]["Brier"].append(br)
        cache[c] = (a, e, br)
    ea, ee, eb = cache["p_eps"]
    for c in delta:
        a, e, br = cache[c]
        delta[c]["AUC"].append(ea - a); delta[c]["ECE"].append(ee - e); delta[c]["Brier"].append(eb - br)

ci = lambda v: (np.percentile(v, 2.5), np.percentile(v, 97.5))

print(f"{'Model':16s} {'AUC [95% CI]':24s} {'ECE [95% CI]':24s} {'Brier [95% CI]'}")
for c, name in MODELS.items():
    a, e, b = point[c]["AUC"], point[c]["ECE"], point[c]["Brier"]
    al, ah = ci(boot[c]["AUC"]); el, eh = ci(boot[c]["ECE"]); bl, bh = ci(boot[c]["Brier"])
    print(f"{name:16s} {a:.3f} [{al:.3f}, {ah:.3f}]   {e:.3f} [{el:.3f}, {eh:.3f}]   {b:.3f} [{bl:.3f}, {bh:.3f}]")

print("\nEPS advantage (EPS - rival), paired; P = share of resamples EPS is better:")
for c in delta:
    da = np.array(delta[c]["AUC"]); de = np.array(delta[c]["ECE"])
    print(f"  vs {MODELS[c]:16s} AUC {np.median(da):+.4f} {tuple(round(x,4) for x in ci(da))} "
          f"P={np.mean(da>0):.2f} | ECE better in {np.mean(de<0):.2f}")

# ---- calibration conservation (EPS) -----------------------------------------
pe = df["p_eps"].to_numpy()
print(f"\nCalibration check (EPS): sum predicted = {pe.sum():.0f} vs {y.sum()} goals; "
      f"mean pred = {pe.mean():.3f} vs goal rate {y.mean():.3f}")

# ---- bin-wise reliability table (EPS, K=20) ---------------------------------
# This is the table referenced in the paper's calibration appendix: for each of the
# 20 equal-width probability bins, the shot count, mean predicted EPS, and observed
# goal rate. Saved to data/calibration_table.csv.
K = 20
edges = np.linspace(0, 1, K + 1)
idx = np.clip(np.digitize(pe, edges) - 1, 0, K - 1)
rows = []
for k in range(K):
    m = idx == k
    rows.append(dict(bin=k + 1, lo=round(edges[k], 2), hi=round(edges[k + 1], 2),
                     n=int(m.sum()),
                     mean_pred=round(pe[m].mean(), 4) if m.any() else float("nan"),
                     obs_rate=round(y[m].mean(), 4) if m.any() else float("nan")))
cal = pd.DataFrame(rows)
cal.to_csv("data/calibration_table.csv", index=False)
print(f"\nWrote data/calibration_table.csv (EPS reliability, {K} bins). ECE = "
      f"{sum(abs(r['mean_pred']-r['obs_rate'])*r['n'] for r in rows if r['n']) / len(y):.4f}")
print("\nThese reproduce Table 1, the calibration figure, and the calibration appendix from released data only.")
