"""
Author-side script: export the trained EBM into a plain, framework-free form.

It reads the fitted model (../../model010925.pkl) and writes:

  model/ebm_model.json       intercept + the shape-function tables for every term
  model/shapes/<feature>.csv one plottable table per single-feature shape function

These are the model's learned shape functions -- the same objects shown as
figures in the paper. No raw or positional data is exported. The companion
file predict_eps.py uses ebm_model.json to recompute EPS without this script,
without the pickle, and without the `interpret` library.

Run from this folder:  python export_model.py
"""

import json
import os
import pickle

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))

# Load the fitted Explainable Boosting Machine.
model_path = os.path.join(HERE, "..", "..", "model010925.pkl")
ebm = pickle.load(open(model_path, "rb"))
feature_names = list(ebm.feature_names_in_)

os.makedirs(os.path.join(HERE, "shapes"), exist_ok=True)


# --- 1. Export every term (main effects and feature pairs) to JSON -----------

terms = []
for term_number, feature_indices in enumerate(ebm.term_features_):
    # For each feature in this term, collect the bin boundaries ("cuts").
    # A feature can be binned at two resolutions: a fine one for single-feature
    # terms and a coarser one for pairs. We pick the resolution that matches how
    # many features this term uses.
    cuts_for_each_feature = []
    for feature_index in feature_indices:
        available_resolutions = ebm.bins_[feature_index]
        wanted = len(feature_indices) - 1                     # 0 for singles, 1 for pairs
        resolution = min(wanted, len(available_resolutions) - 1)
        cuts = np.asarray(available_resolutions[resolution], dtype=float)
        cuts_for_each_feature.append(cuts.tolist())

    terms.append({
        "features": [feature_names[i] for i in feature_indices],
        "feature_idx": list(feature_indices),
        "cuts": cuts_for_each_feature,
        "scores": np.asarray(ebm.term_scores_[term_number], dtype=float).tolist(),
    })

model = {
    "intercept": float(np.ravel(ebm.intercept_)[0]),
    "feature_names": feature_names,
    "link": "logit",
    "terms": terms,
}
with open(os.path.join(HERE, "ebm_model.json"), "w") as f:
    json.dump(model, f)
print(f"wrote ebm_model.json ({len(terms)} terms, {len(feature_names)} features)")


# --- 2. Export each single-feature shape function as a readable CSV -----------

for term_number, feature_indices in enumerate(ebm.term_features_):
    if len(feature_indices) != 1:
        continue                                   # skip the feature-pair terms

    feature_index = feature_indices[0]
    name = feature_names[feature_index]

    cuts = np.asarray(ebm.bins_[feature_index][0], dtype=float)
    # term_scores_ has one extra bin at each end (missing / unseen values);
    # we drop those and keep the scores for the real value bins.
    scores = np.asarray(ebm.term_scores_[term_number], dtype=float)[1:-1]

    left_edges = np.concatenate([[-np.inf], cuts])
    right_edges = np.concatenate([cuts, [np.inf]])

    shape = pd.DataFrame({"x_left": left_edges, "x_right": right_edges, "score": scores})
    shape.to_csv(os.path.join(HERE, "shapes", f"{name}.csv"), index=False)
    print(f"  wrote shapes/{name}.csv ({len(scores)} bins)")

print("done.")
