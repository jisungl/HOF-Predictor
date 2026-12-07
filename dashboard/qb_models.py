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
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# qb_careers.csv plus per-season award rates (same 206 rows); the final logistic model reads this file
DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "post" / "qb_careers_rates.csv"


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
# Final model of models/logistic_model.ipynb (model2): ridge logistic regression (sklearn default C = 1) on
# every numeric feature below, standardized, trained on an 80% stratified split of the eligible QBs.
LOGIT_FEATURES = [
    "reg_wins", "reg_losses", "reg_ties", "reg_win_pct", "po_wins", "po_losses", "po_win_pct", "sb_wins",
    "sb_wins_per_season", "sb_appearances", "sb_appearances_per_season", "reg_pass_rtg", "reg_cmp", "reg_att",
    "reg_cmp_pct", "reg_td", "reg_int", "reg_td_int_ratio", "reg_yds", "reg_td_per_g", "reg_int_per_g",
    "reg_yds_per_g", "reg_yds_per_att", "reg_rush_yds", "reg_rush_yds_per_g", "reg_rush_td", "reg_rush_td_per_g",
    "po_pass_rtg", "po_cmp", "po_att", "po_cmp_pct", "po_td", "po_int", "po_td_int_ratio", "po_yds",
    "po_td_per_g", "po_int_per_g", "po_yds_per_g", "po_yds_per_att", "po_rush_yds", "po_rush_yds_per_g",
    "po_rush_td", "po_rush_td_per_g", "sacks", "fumbles", "ap_mvp_1st", "ap_mvp_1st_per_season", "ap_mvp_2nd",
    "ap_mvp_2nd_per_season", "ap_mvp_3rd", "ap_mvp_3rd_per_season", "all_pro_1st", "all_pro_1st_per_season",
    "all_pro_2nd", "all_pro_2nd_per_season", "ap_opoy", "ap_opoy_per_season", "pro_bowl", "pro_bowl_per_season",
    "sb_mvp", "sb_mvp_per_season",
]
THRESHOLD = 0.3   # the notebook's classification threshold for the final model
# Team's estimate of which not-yet-eligible QBs will make it (Brock Purdy removed, as in the notebook)
EST_HOF = ["Josh Allen", "Tom Brady", "Joe Burrow", "Lamar Jackson", "Patrick Mahomes",
           "Philip Rivers", "Aaron Rodgers", "Ben Roethlisberger",
           "Matt Ryan", "Matthew Stafford", "Russell Wilson"]


def run_logistic(df: pd.DataFrame) -> dict:
    qbs = df.fillna(0)
    eligible = qbs[qbs["hof_eligible"] == 1].copy()
    future = qbs[qbs["hof_eligible"] == 0].copy()
    X_train, X_held, y_train, y_held = train_test_split(
        eligible.drop(columns=["hof"]), eligible["hof"], test_size=0.2, stratify=eligible["hof"], random_state=113)
    y_future = future["name"].isin(EST_HOF).astype(int)

    model = Pipeline([
        ("preprocess", ColumnTransformer([("numeric", StandardScaler(), LOGIT_FEATURES)])),
        ("model", LogisticRegression()),
    ])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    p_cv = cross_val_predict(model, X_train, y_train, cv=cv, method="predict_proba")[:, 1]

    model.fit(X_train, y_train)
    p_held = model.predict_proba(X_held)[:, 1]
    p_future = model.predict_proba(future)[:, 1]

    base_rate = y_train.mean()
    coefs = pd.Series(model.named_steps["model"].coef_[0], index=LOGIT_FEATURES)

    proba = pd.Series(np.nan, index=df.index)
    proba[X_train.index] = p_cv
    proba[X_held.index] = p_held
    proba[future.index] = p_future
    source = pd.Series("future", index=df.index)
    source[X_train.index] = "cv"
    source[X_held.index] = "held"

    return {
        "y_train": y_train, "p_cv": p_cv, "train_idx": X_train.index,          # 5-fold CV on the training QBs
        "y_held": y_held, "p_held": p_held, "held_idx": X_held.index,          # held-out eligible QBs
        "y_test": y_future, "p_test": p_future, "test_idx": future.index,      # not yet eligible
        "proba": proba,    # out-of-sample P(HOF) for every eligible QB, model P(HOF) for the rest
        "source": source,  # which of the three a QB's probability comes from
        "coefs": coefs,
        "model": model,    # fit on the training QBs; scores typed-in stat lines on the lookup tab
        "base_rate": base_rate,
        "base_accuracy": 1 - base_rate,
        "base_log_loss": log_loss(y_train, np.full(len(y_train), base_rate)),
        "cv_log_loss": log_loss(y_train, p_cv),
    }
