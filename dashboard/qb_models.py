"""
Data loading and the two team models, reproduced from the notebooks:

  models/clustering.ipynb      -> K-means (k = 4) QB archetypes
  models/logistic_model.ipynb  -> logistic regression HOF model

Everything here runs once at app start-up; the dashboard only reads the results.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, silhouette_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "post" / "qb_careers.csv"


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df["rush_yds_per_start"] = df["reg_rush_yds"] / df["reg_starts"]  # mobility (clustering notebook)
    df["po_games"] = df["po_wins"] + df["po_losses"]                    # (logistic notebook)
    df["status"] = np.select(
        [df["hof"] == 1, df["hof_eligible"] == 1],
        ["Hall of Fame", "Eligible, not inducted"],
        default="Not yet eligible",
    )
    return df


# --------------------------------------------------------------------------
# Clustering (models/clustering.ipynb)
# --------------------------------------------------------------------------
CLUSTER_FEATURES = ["reg_starts", "reg_win_pct", "reg_pass_rtg", "reg_yds_per_g",
                    "rush_yds_per_start", "pro_bowl", "po_wins", "sb_appearances"]
CLUSTER_K = 4
# cluster number (renumbered by average starts, ascending) -> archetype name from the notebook
ARCHETYPE_NAMES = {1: "Short-term starter", 2: "Dual threat", 3: "Starter", 4: "Elite"}
ARCHETYPE_ORDER = ["Elite", "Starter", "Dual threat", "Short-term starter"]


def run_clustering(df: pd.DataFrame):
    Xs = StandardScaler().fit_transform(df[CLUSTER_FEATURES])

    km = KMeans(n_clusters=CLUSTER_K, n_init=20, random_state=0).fit(Xs)
    # renumber clusters by average regular-season starts, as the notebook does
    order = (pd.Series(df["reg_starts"].to_numpy()).groupby(km.labels_).mean()
             .sort_values().index.to_numpy())
    new_number = {old: i + 1 for i, old in enumerate(order)}
    cluster = np.array([new_number[k] for k in km.labels_])
    archetype = pd.Series(cluster, index=df.index).map(ARCHETYPE_NAMES)

    # K selection table (WCSS + silhouette for K = 1..10)
    rows = []
    for k in range(1, 11):
        m = KMeans(n_clusters=k, n_init=20, random_state=0).fit(Xs)
        rows.append({"K": k, "WCSS": m.inertia_,
                     "silhouette": silhouette_score(Xs, m.labels_) if k > 1 else np.nan})
    choose_k = pd.DataFrame(rows)

    z = pd.DataFrame(Xs, columns=CLUSTER_FEATURES, index=df.index)
    return cluster, archetype, choose_k, z


def ward_check(z: pd.DataFrame, archetype: pd.Series) -> dict:
    """The notebook's robustness check: Ward hierarchical clustering (4 clusters) on the same
    standardized features. Agreement = QBs that land with the K-means cluster most of their
    Ward cluster shares."""
    ward = AgglomerativeClustering(n_clusters=CLUSTER_K, linkage="ward").fit_predict(z.to_numpy())
    agree = pd.crosstab(ward, archetype.to_numpy()).max(axis=1).sum()
    return {"agree": int(agree), "n": len(z), "silhouette": silhouette_score(z.to_numpy(), ward)}


# --------------------------------------------------------------------------
# Logistic regression (models/logistic_model.ipynb)
# --------------------------------------------------------------------------
LOGIT_FEATURES = [
    "reg_wins", "reg_losses", "reg_ties", "reg_win_pct", "po_wins", "po_losses", "po_win_pct",
    "sb_wins", "sb_appearances", "reg_pass_rtg", "reg_cmp", "reg_att", "reg_cmp_pct", "reg_td",
    "reg_int", "reg_td_int_ratio", "reg_yds", "reg_td_per_g", "reg_int_per_g", "reg_yds_per_g",
    "reg_yds_per_att", "reg_rush_yds", "reg_rush_td", "po_pass_rtg", "po_cmp", "po_att",
    "po_cmp_pct", "po_td", "po_int", "po_td_int_ratio", "po_yds", "po_td_per_g", "po_int_per_g",
    "po_yds_per_g", "po_yds_per_att", "po_rush_yds", "po_rush_td", "games_played", "reg_starts",
    "seasons_played", "sacks", "fumbles", "ap_mvp_1st", "ap_mvp_2nd", "ap_mvp_3rd", "all_pro_1st",
    "all_pro_2nd", "ap_opoy", "pro_bowl",
]
# Team's estimate of which not-yet-eligible QBs will make it (debatable: Hurts, Goff, Flacco)
EST_HOF = ["Josh Allen", "Tom Brady", "Joe Burrow", "Lamar Jackson", "Patrick Mahomes",
           "Brock Purdy", "Philip Rivers", "Aaron Rodgers", "Ben Roethlisberger",
           "Matt Ryan", "Matthew Stafford", "Russell Wilson"]


def run_logistic(df: pd.DataFrame) -> dict:
    qbs = df.fillna(0)
    train = qbs[qbs["hof_eligible"] == 1].copy()
    test = qbs[qbs["hof_eligible"] == 0].copy()
    y_train = train["hof"]
    y_test = test["name"].isin(EST_HOF).astype(int)

    model = Pipeline([
        ("preprocess", ColumnTransformer([("numeric", StandardScaler(), LOGIT_FEATURES)])),
        ("model", LogisticRegression()),
    ])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    p_cv = cross_val_predict(model, train, y_train, cv=cv, method="predict_proba")[:, 1]

    model.fit(train, y_train)
    p_test = model.predict_proba(test)[:, 1]

    base_rate = y_train.mean()
    coefs = pd.Series(model.named_steps["model"].coef_[0], index=LOGIT_FEATURES)

    proba = pd.Series(np.nan, index=df.index)
    proba[train.index] = p_cv
    proba[test.index] = p_test

    return {
        "y_train": y_train, "p_cv": p_cv,
        "y_test": y_test, "p_test": p_test,
        "train_idx": train.index, "test_idx": test.index,
        "proba": proba,  # out-of-fold P(HOF) for eligible QBs, model P(HOF) for the rest
        "coefs": coefs,
        "model": model,  # fit on all eligible QBs; scores typed-in stat lines on the lookup tab
        "base_rate": base_rate,
        "base_accuracy": 1 - base_rate,
        "base_log_loss": log_loss(y_train, np.full(len(y_train), base_rate)),
        "cv_log_loss": log_loss(y_train, p_cv),
    }
