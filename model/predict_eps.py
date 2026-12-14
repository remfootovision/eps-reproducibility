"""
Compute the EPS post-shot scoring probability for any shot.

The EPS model is an Explainable Boosting Machine: an *additive* glass-box model.
Its prediction is simply a sum of contributions, one per term:

    logit(EPS) = intercept
               + contribution of startX
               + contribution of startY
               + ... (one per feature)
               + contribution of each feature pair

Each contribution is read from a small lookup table (a "shape function") stored
in ebm_model.json. This file rebuilds the prediction from those tables using
plain Python, so you do NOT need the `interpret` library, the trained model
file, or any tracking data. The result matches `interpret` to machine precision.

Usage:
    from model.predict_eps import predict_eps
    predict_eps({"startX": 100, "startY": 34, "speedKmh": 95, "endZ": 0.5,
                 "endY": 37, "gkX": 104, "gkY": 34, "header": 0})
"""

import json
import math
import os

import numpy as np
import pandas as pd

# Load the exported model (intercept + the shape-function tables).
_HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(_HERE, "ebm_model.json")) as _f:
    MODEL = json.load(_f)

FEATURES = MODEL["feature_names"]


def bin_index(value, cut_points):
    """
    Find which bin a feature value falls into.

    `cut_points` are the sorted boundaries the model learned for this feature.
    We count how many boundaries the value is at or above; that count is the
    bin. We add 1 because the model keeps bin number 0 for missing values.
    """
    count = 0
    for cut in cut_points:
        if value >= cut:
            count += 1
        else:
            break          # cut_points are sorted, so we can stop here
    return count + 1


def eps_for_one_shot(shot):
    """
    EPS probability for a single shot given as a dict {feature_name: value}.
    """
    # Start from the baseline (intercept) and add every term's contribution.
    logit = MODEL["intercept"]

    for term in MODEL["terms"]:
        features = term["features"]
        scores = term["scores"]

        if len(features) == 1:
            # Single-feature term: `scores` is a 1-D table indexed by one bin.
            feature = features[0]
            b = bin_index(shot[feature], term["cuts"][0])
            logit += scores[b]
        else:
            # Feature-pair term: `scores` is a 2-D table indexed by two bins.
            feature_1, feature_2 = features
            b1 = bin_index(shot[feature_1], term["cuts"][0])
            b2 = bin_index(shot[feature_2], term["cuts"][1])
            logit += scores[b1][b2]

    # The logistic function turns the additive score into a probability.
    return 1.0 / (1.0 + math.exp(-logit))


def predict_eps(data):
    """
    EPS for one shot or many.

    `data` may be a dict (one shot), a pandas DataFrame, or a list of dicts.
    Returns a single float for one shot, or a numpy array for several.
    """
    if isinstance(data, dict):
        return eps_for_one_shot(data)

    if isinstance(data, pd.DataFrame):
        shots = data.to_dict("records")
    else:
        shots = list(data)

    return np.array([eps_for_one_shot(shot) for shot in shots])


if __name__ == "__main__":
    # Illustrative inputs only (NOT real match data), to show how to call it.
    examples = pd.DataFrame([
        {"startX": 100, "startY": 34, "speedKmh": 95, "endZ": 0.5,
         "endY": 37, "gkX": 104, "gkY": 34, "header": 0},
        {"startX": 92, "startY": 20, "speedKmh": 70, "endZ": 2.3,
         "endY": 30, "gkX": 103, "gkY": 33, "header": 1},
    ])
    examples["eps"] = predict_eps(examples).round(4)
    print(examples.to_string(index=False))
