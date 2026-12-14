# EPS — Explainable Post-Shot Expected Goals

Reproducibility package for the paper **"Glass-Box Finishing: A Calibrated,
Explainable Post-Shot xG Model for Rating Strikers and Goalkeepers"**
(*Football Studies*).

Everything here can be run by anyone, with a standard Python install, to:

1. reproduce the player-rating tables of the paper, and
2. inspect and run the model itself,

**without any access to the proprietary match-tracking data** the study is built
on. Only de-identified model outputs are included (see [DATA.md](DATA.md)).


## Quick start

```bash
pip install -r requirements.txt

python reproduce_tables.py      # rebuild the player tables (Tables 3-6)
python reproduce_metrics.py     # rebuild the model benchmark (Table 1: AUC/ECE/Brier + CIs)
python model/predict_eps.py     # run the model on a couple of example shots
```

Or open the notebook [`reproduce.ipynb`](reproduce.ipynb), which does both and
also plots the model's shape functions.


## What is in this repository

```
reproduce_tables.py     rebuilds the player tables from data/ (nothing else needed)
reproduce_metrics.py    rebuilds the model benchmark (Table 1) from data/test_predictions.csv
reproduce.ipynb         notebook: tables + shape functions + a prediction
requirements.txt        the handful of Python packages needed

data/                   de-identified per-shot outputs + the per-player tables
model/                  the model as plain files, and a predictor you can run
build_release.py        how data/ was produced from the private study outputs

README.md               this file
DATA.md                 what is and is not shared, and why
LICENSE                 MIT licence (covers the code)
```


## The four player indices

`reproduce_tables.py` prints, for each index, the best and worst players with a
bootstrap 95% confidence interval. For a given player we average, over that
player's shots, one simple quantity:

| Index | Averaged quantity        | Reads as                                   |
|-------|--------------------------|--------------------------------------------|
| STR1  | `eps - xG`               | finishing vs. the pre-shot chance          |
| STR2  | `max(eps, goal) - xG`    | same, but a scored goal counts as at least 1 |
| GKR   | `eps - goal`             | goalkeeper: danger faced minus goals conceded |
| TRAM  | `eps - eps_knn`          | transfer metric, adjusted across leagues (k=5) |

Here `eps` is the EPS probability, `xG` (`advancedXg`) is the pre-shot
expected-goals value, `goal` is the 0/1 outcome, and `eps_knn` is the average
EPS of the five most similar Premier League shots.

The script is seeded like the paper, so the numbers match it (for example
Haaland STR1 = +0.039, Verbruggen GKR = +0.050, Pavlidis TRAM = -0.196).


## The model

The EPS model is a glass-box **Explainable Boosting Machine** (an additive model:
`logit(EPS) = intercept + a contribution per feature`). Its shape functions are
exported in [`model/`](model/), and [`model/predict_eps.py`](model/predict_eps.py)
recomputes EPS from them in plain Python — no `interpret` library, no model file,
no tracking data. See [`model/README.md`](model/README.md) for details and for
how the dataset-level metrics (AUC, Brier, ECE) can be reproduced under the data
licence.


## Data and citation

Underlying match-tracking data are proprietary to **Footovision** and are not
redistributed. Player names are public and are kept so results can be checked;
provider identifiers are removed. Full statement in [DATA.md](DATA.md). If you
use this material, please cite the paper.
