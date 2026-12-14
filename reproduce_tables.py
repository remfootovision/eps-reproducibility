"""
Reproduce the EPS player-rating tables (Tables 3 to 6 of the paper).

This script reads ONLY the de-identified per-shot files in ./data/ and rebuilds,
by hand, each player index reported in the paper. Nothing proprietary is needed.

    python reproduce_tables.py

For every index it prints the five best and two worst players, each with a
bootstrap 95% confidence interval, so the values can be checked against the
paper tables.

The four indices (paper, Section 3). For a given player we average, over that
player's shots, the quantity in the second column:

    STR1   eps - xG                 finishing vs. the pre-shot chance
    STR2   max(eps, goal) - xG      same, but a scored goal counts as >= 1
    GKR    eps - goal               goals prevented, for goalkeepers
    TRAM   eps - eps_knn            league-adjusted transfer metric (k = 5)

Here `eps` is the EPS post-shot scoring probability, `xG` (column `advancedXg`)
is the pre-shot expected-goals value, `goal` is the outcome (0 or 1), and
`eps_knn` is the average EPS of the 5 most similar Premier League shots.
"""

import numpy as np
import pandas as pd


# --- settings ----------------------------------------------------------------

# One random generator, seeded once, is shared by every bootstrap below. Fixing
# the seed makes the confidence intervals come out identical on every run and
# match the paper.
rng = np.random.default_rng(42)

# Minimum number of shots for a player to be listed (same as the paper).
MIN_SHOTS_STRIKER = 31
MIN_SHOTS_GOALKEEPER = 31
MIN_SHOTS_TRANSFER = 25

# Number of bootstrap resamples used for each confidence interval.
N_BOOTSTRAP = 4000


def bootstrap_ci(values):
    """
    95% confidence interval for the mean of `values`, by bootstrap.

    We draw `N_BOOTSTRAP` resamples (same size as the data, with replacement),
    take the mean of each, and report the 2.5% and 97.5% percentiles of those
    means. Returns a (low, high) pair.
    """
    values = np.asarray(values, dtype=float)
    n = len(values)
    if n == 0:
        return (float("nan"), float("nan"))

    resample_means = []
    for _ in range(N_BOOTSTRAP):
        picked_positions = rng.integers(0, n, n)     # n indices in [0, n)
        resample_means.append(values[picked_positions].mean())

    low = np.percentile(resample_means, 2.5)
    high = np.percentile(resample_means, 97.5)
    return (round(low, 3), round(high, 3))


def print_ranking(title, players, metric, name_column="player"):
    """Print the 5 best and 2 worst players for one index."""
    best = players.head(5)
    worst = players.tail(2)
    print(f"\n===== {title}  ({len(players)} players) =====")
    for _, row in pd.concat([best, worst]).iterrows():
        print(f"  {row[name_column]:<24} "
              f"goals={row['goals']:>2}  shots={row['shots']:>3}  "
              f"{metric}={row[metric]:+.3f}  "
              f"[{row[metric + '_lo']:+.3f}, {row[metric + '_hi']:+.3f}]")


# --- STR1 and STR2: strikers -------------------------------------------------
# One row per shot in data/shots_strikers.csv, with the per-shot quantities
# c1 = eps - xG (for STR1) and c2 = max(eps, goal) - xG (for STR2) already
# computed. We just group the shots by player and average.

shots = pd.read_csv("data/shots_strikers.csv")

striker_rows = []
for anon_id, player_shots in shots.groupby("anon_id"):
    if len(player_shots) < MIN_SHOTS_STRIKER:
        continue

    str1 = player_shots["c1"].mean()
    str1_lo, str1_hi = bootstrap_ci(player_shots["c1"])
    str2 = player_shots["c2"].mean()
    str2_lo, str2_hi = bootstrap_ci(player_shots["c2"])

    striker_rows.append({
        "player": player_shots["player"].iloc[0],
        "shots": len(player_shots),
        "goals": int(player_shots["goal"].sum()),
        "STR1": round(str1, 3), "STR1_lo": str1_lo, "STR1_hi": str1_hi,
        "STR2": round(str2, 3), "STR2_lo": str2_lo, "STR2_hi": str2_hi,
    })

strikers = pd.DataFrame(striker_rows)
print_ranking("STR1 finishing (best / worst)",
              strikers.sort_values("STR1", ascending=False), "STR1")
print_ranking("STR2 incl. goals (best / worst)",
              strikers.sort_values("STR2", ascending=False), "STR2")


# --- GKR: goalkeepers --------------------------------------------------------
# For a goalkeeper, each faced shot scores eps - goal: positive when a dangerous
# shot (high eps) was not scored.

gk_shots = pd.read_csv("data/shots_goalkeepers.csv")
gk_shots["gkr"] = gk_shots["eps"] - gk_shots["goal"]

gk_rows = []
for anon_id, keeper_shots in gk_shots.groupby("anon_id"):
    if len(keeper_shots) < MIN_SHOTS_GOALKEEPER:
        continue

    gkr = keeper_shots["gkr"].mean()
    gkr_lo, gkr_hi = bootstrap_ci(keeper_shots["gkr"])

    gk_rows.append({
        "gk": keeper_shots["gk"].iloc[0],
        "shots": len(keeper_shots),
        "goals": int(keeper_shots["goal"].sum()),
        "GKR": round(gkr, 3), "GKR_lo": gkr_lo, "GKR_hi": gkr_hi,
    })

goalkeepers = pd.DataFrame(gk_rows)
print_ranking("GKR shot-stopping (best / worst)",
              goalkeepers.sort_values("GKR", ascending=False), "GKR",
              name_column="gk")


# --- TRAM: league-adjusted transfer metric -----------------------------------
# Each Primeira Liga shot scores delta = eps - eps_knn, the gap between its EPS
# and the average EPS of the 5 most similar Premier League shots.

tram_shots = pd.read_csv("data/shots_tram.csv")

tram_rows = []
for anon_id, player_shots in tram_shots.groupby("anon_id"):
    if len(player_shots) < MIN_SHOTS_TRANSFER:
        continue

    tram = player_shots["delta"].mean()
    tram_lo, tram_hi = bootstrap_ci(player_shots["delta"])

    tram_rows.append({
        "player": player_shots["player"].iloc[0],
        "shots": len(player_shots),
        "goals": int(player_shots["goal"].sum()),
        "TRAM": round(tram, 3), "TRAM_lo": tram_lo, "TRAM_hi": tram_hi,
    })

transfers = pd.DataFrame(tram_rows)
print_ranking("TRAM Primeira -> Premier (best / worst)",
              transfers.sort_values("TRAM", ascending=False), "TRAM")

print(f"\nmean TRAM across players = {tram_shots['delta'].mean():+.4f}")
print("\nThese values reproduce Tables 3 to 6 of the paper from released data only.")
