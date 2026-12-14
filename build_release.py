"""
Author-side script: build the public, de-identified data/ folder.

It reads the PRIVATE per-shot outputs produced by the study
(../revision/repro/out/*.csv) and writes public-safe copies into ./data/ :

  * The data provider's internal numeric player ids are removed and replaced by
    simple release-local ids (P0001, P0002, ... for outfield players, G0001, ...
    for goalkeepers). The mapping is not published.
  * Player NAMES are kept, because who took a shot and who scored is public
    record. The proprietary asset is the tracking data, which is not in these
    files at all (only model outputs such as eps, xG and the shot outcome).

Set KEEP_NAMES = False below to also hide the names (weaker verification).

Run from this folder:  python build_release.py
"""

import os
import pandas as pd

PRIVATE_FOLDER = "../revision/repro/out"
PUBLIC_FOLDER = "data"
KEEP_NAMES = True

os.makedirs(PUBLIC_FOLDER, exist_ok=True)


def make_anonymous_ids(id_series, prefix):
    """
    Map each distinct provider id to a release-local id like 'P0001'.
    Returns a dict {provider_id: anonymous_id}.
    """
    distinct_ids = pd.unique(id_series)
    mapping = {}
    for number, provider_id in enumerate(distinct_ids, start=1):
        mapping[provider_id] = f"{prefix}{number:04d}"
    return mapping


def de_identify(file_name, id_column, name_column, prefix, output_name):
    """
    Read one private CSV, replace the provider id with an anonymous id,
    optionally hide the name, and write the public copy to data/.
    """
    table = pd.read_csv(f"{PRIVATE_FOLDER}/{file_name}")

    anonymous_ids = make_anonymous_ids(table[id_column], prefix)
    table.insert(0, "anon_id", table[id_column].map(anonymous_ids))
    table = table.drop(columns=[id_column])

    if not KEEP_NAMES and name_column in table.columns:
        table[name_column] = table["anon_id"]

    table.to_csv(f"{PUBLIC_FOLDER}/{output_name}", index=False)
    print(f"  wrote {output_name:<24} ({len(table)} rows)")


# Per-player rating tables.
de_identify("striker_ratings.csv", "striker_id", "player",     "P", "striker_ratings.csv")
de_identify("gk_ratings.csv",      "gk_id",      "goalkeeper", "G", "gk_ratings.csv")
de_identify("tram.csv",            "striker_id", "player",     "P", "tram.csv")

# Per-shot files.
de_identify("shots_england_strikers.csv", "striker",          "player", "P", "shots_strikers.csv")
de_identify("shots_england_gk.csv",       "involvedPlayerId", "gk",     "G", "shots_goalkeepers.csv")
de_identify("shots_portugal_tram.csv",    "striker",          "player", "P", "shots_tram.csv")

print("Done. data/ contains no raw tracking data and no provider ids.")
