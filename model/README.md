# The EPS model (glass-box) — inspect it and run it

The EPS model is an **Explainable Boosting Machine** (GA²M): an additive
glass-box model where
`logit(EPS) = intercept + Σ_terms shape_term(features)`.
Everything it does is contained in its shape functions — there are no hidden
weights. Those shape functions are exported here, so you can inspect the model
and recompute EPS **without the `interpret` library, without the pickled model,
and without any tracking data**.

## Files you can run

| File | What it does |
|------|--------------|
| `ebm_model.json` | the full model: intercept + per-term cut points and scores |
| `predict_eps.py` | self-contained predictor (numpy only); `python predict_eps.py` runs a demo |
| `shapes/*.csv` | the 8 main-effect shape functions, one CSV per feature (plottable) |
| `export_model.py` | author-side script that produced the above from the fitted model |

```python
from model.predict_eps import predict_eps
predict_eps({"startX":100,"startY":34,"speedKmh":95,"endZ":0.5,
             "endY":37,"gkX":104,"gkY":34,"header":0})
```

The predictor reproduces `interpret`'s `predict_proba` to machine precision
(max abs diff ≈ 2e-16 on the study's shots). The `shapes/*.csv` files are the
same curves shown as figures in the paper.

## Model specification (paper, Section 2)

- `ExplainableBoostingClassifier`, `random_state=42`, `max_rounds=1000`,
  `max_bins=500`; 8 main effects + 8 pairwise interactions.
- Target `goal` (0/1) on on-target shots.
- Features: `startX, startY, speedKmh, endZ, endY, gkX, gkY, header`.
- Split `train_test_split(test_size=0.2, random_state=42, stratify=strata)`,
  `strata = goal × gameType × team × season`.
- Reported: AUC 0.915, Brier 0.103, ECE (K=20) 0.017.

## What is *not* here, and why

Reproducing the dataset-level metrics (AUC, Brier, ECE, reliability diagram)
additionally requires the per-shot **input features**, derived from proprietary
Footovision tracking data, which are not redistributed (see `../DATA.md`).

If needed for peer review, a licence-compatible feature-level sample can be
arranged: the held-out test shots only, with coordinates **rounded** (to 0.1 m)
and fully de-identified (no names, no match ids). Rounding leaves the binned EBM
predictions unchanged to ~1e-3, so AUC/Brier/ECE reproduce within tolerance
while the raw feed cannot be reconstructed. This is a data-licence decision for
the authors; it is intentionally not included by default.
