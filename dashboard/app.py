"""
NFL QB Hall of Fame dashboard.

Tabs:
  1. Explore Data        - filter careers, compare stats, correlations, raw table
  2. Logistic Regression - pick features, cross-validated HOF model, predictions
  3. Clustering          - K-Means on chosen stats, PCA view, cluster profiles

Run locally:  python dashboard/app.py   ->  http://127.0.0.1:8050
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import Dash, Input, Output, dash_table, dcc, html
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score,
    recall_score, roc_auc_score, roc_curve, silhouette_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "post" / "qb_careers.csv"
df = pd.read_csv(DATA_PATH)
df["hof_label"] = np.where(df["hof"] == 1, "Hall of Fame", "Not HOF")
df["status"] = np.select(
    [df["hof"] == 1, df["hof_eligible"] == 1],
    ["Hall of Fame", "Eligible, not inducted"],
    default="Not yet eligible",
)

ID_COLS = ["name", "player_id"]
NON_FEATURES = ID_COLS + ["hof", "hof_eligible", "active", "hof_label", "status"]
NUMERIC_COLS = [c for c in df.select_dtypes("number").columns if c not in NON_FEATURES]

ERAS = sorted(df["debut_era"].unique())
TIERS = ["Won Super Bowl", "Won playoff game", "Made playoffs", "No playoffs"]

DEFAULT_LR_FEATURES = ["pro_bowl", "all_pro_1st", "ap_mvp_1st", "sb_wins", "reg_yds", "reg_pass_rtg"]
DEFAULT_CLUSTER_FEATURES = ["reg_yds_per_att", "reg_pass_rtg", "reg_td_int_ratio",
                            "reg_win_pct", "reg_rush_yds", "pro_bowl"]


def pretty(col: str) -> str:
    """reg_pass_rtg -> Reg Pass Rtg"""
    return col.replace("_", " ").title().replace("Po ", "Playoff ").replace("Reg ", "Reg. ")


FEATURE_OPTIONS = [{"label": pretty(c), "value": c} for c in NUMERIC_COLS]

# --------------------------------------------------------------------------
# Styling
# --------------------------------------------------------------------------
TEXT, TEXT_2, GRID, SURFACE = "#191919", "#666666", "#e8e8e8", "#ffffff"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
HOF_COLORS = {"Hall of Fame": SERIES[0], "Not HOF": "#b4b4b4"}
STATUS_COLORS = {"Hall of Fame": SERIES[0], "Eligible, not inducted": "#b4b4b4",
                 "Not yet eligible": SERIES[1]}
DIVERGING = [[0, "#257de0"], [0.5, "#f2f2f2"], [1, "#ec4647"]]
SEQUENTIAL = [[0, "#eef5fd"], [1, "#1a5aa3"]]


def style(fig: go.Figure, title: str = "", height: int = 420) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, x=0, xanchor="left", font=dict(size=15, color=TEXT)),
        template="simple_white",
        paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
        font=dict(family="Inter, Segoe UI, sans-serif", color=TEXT_2, size=12),
        height=height, margin=dict(l=60, r=20, t=50, b=50),
        legend=dict(title_text="", orientation="h", y=1.02, yanchor="bottom", x=1, xanchor="right"),
        hoverlabel=dict(bgcolor="white", font_color=TEXT, bordercolor=GRID),
    )
    fig.update_xaxes(showgrid=False, linecolor="#cccccc", ticks="")
    fig.update_yaxes(gridcolor=GRID, linecolor="rgba(0,0,0,0)", ticks="")
    return fig


def card(children, **kw):
    return html.Div(children, className="card", **kw)


def control(label, component):
    return html.Div([html.Label(label, className="control-label"), component], className="control")


def stat_tile(label, value):
    return html.Div([html.Div(value, className="tile-value"), html.Div(label, className="tile-label")],
                    className="tile")


# --------------------------------------------------------------------------
# Layout
# --------------------------------------------------------------------------
explore_tab = html.Div([
    html.Div([
        control("Debut era", dcc.Dropdown(ERAS, ERAS, multi=True, id="ex-era")),
        control("Playoff tier", dcc.Dropdown(TIERS, TIERS, multi=True, id="ex-tier")),
        control("Status", dcc.Dropdown(list(STATUS_COLORS), list(STATUS_COLORS), multi=True, id="ex-status")),
    ], className="filter-row"),
    html.Div(id="ex-tiles", className="tile-row"),
    html.Div([
        card([
            html.Div([
                control("X axis", dcc.Dropdown(FEATURE_OPTIONS, "reg_yds", clearable=False, id="ex-x")),
                control("Y axis", dcc.Dropdown(FEATURE_OPTIONS, "reg_pass_rtg", clearable=False, id="ex-y")),
            ], className="filter-row"),
            dcc.Graph(id="ex-scatter"),
        ]),
        card([
            control("Stat", dcc.Dropdown(FEATURE_OPTIONS, "pro_bowl", clearable=False, id="ex-stat")),
            dcc.Graph(id="ex-box"),
        ]),
    ], className="grid-2"),
    html.Div([
        card([
            control("Top 10 by", dcc.Dropdown(FEATURE_OPTIONS, "pro_bowl", clearable=False, id="ex-top")),
            dcc.Graph(id="ex-topbar"),
        ]),
        card([
            control("Correlation features", dcc.Dropdown(
                FEATURE_OPTIONS,
                ["pro_bowl", "all_pro_1st", "ap_mvp_1st", "sb_wins", "reg_yds", "reg_td",
                 "reg_pass_rtg", "reg_win_pct", "po_wins", "seasons_played"],
                multi=True, id="ex-corr-cols")),
            dcc.Graph(id="ex-corr"),
        ]),
    ], className="grid-2"),
    card([
        html.H3("Career data"),
        dash_table.DataTable(
            id="ex-table", page_size=15, sort_action="native", filter_action="native",
            style_table={"overflowX": "auto"},
            style_cell={"fontFamily": "Inter, Segoe UI, sans-serif", "fontSize": 12, "padding": "6px",
                        "color": TEXT, "border": f"1px solid {GRID}"},
            style_header={"fontWeight": 600, "backgroundColor": "#f7f7f7"},
        ),
    ]),
])

lr_tab = html.Div([
    html.P("Trained on HOF-eligible QBs only (retired 5+ seasons). Metrics are 5-fold stratified "
           "cross-validated, so each player is scored by a model that never saw them. The trained "
           "model then scores QBs who are not yet eligible.", className="note"),
    html.Div([
        control("Features", dcc.Dropdown(FEATURE_OPTIONS, DEFAULT_LR_FEATURES, multi=True, id="lr-features")),
    ], className="filter-row"),
    html.Div([
        control("Regularization strength C (log10)", dcc.Slider(
            -2, 2, 0.5, value=0, id="lr-c",
            marks={i: f"{10 ** i:g}" for i in range(-2, 3)})),
        control("Decision threshold", dcc.Slider(
            0.05, 0.95, 0.05, value=0.5, id="lr-threshold",
            marks={v: f"{v:.1f}" for v in [0.1, 0.3, 0.5, 0.7, 0.9]})),
        control("Class weight", dcc.RadioItems(
            [{"label": " Balanced", "value": "balanced"}, {"label": " None", "value": "none"}],
            "balanced", id="lr-weight", inline=True)),
    ], className="filter-row"),
    html.Div(id="lr-tiles", className="tile-row"),
    html.Div([card(dcc.Graph(id="lr-roc")), card(dcc.Graph(id="lr-cm"))], className="grid-2"),
    html.Div([card(dcc.Graph(id="lr-coef")), card(dcc.Graph(id="lr-probs"))], className="grid-2"),
    card(dcc.Graph(id="lr-future")),
])

cl_tab = html.Div([
    html.P("K-Means on standardized career stats. Missing playoff stats are filled with the median. "
           "The scatter projects the chosen features onto their first two principal components.",
           className="note"),
    html.Div([
        control("Features", dcc.Dropdown(FEATURE_OPTIONS, DEFAULT_CLUSTER_FEATURES, multi=True, id="cl-features")),
    ], className="filter-row"),
    html.Div([
        control("Number of clusters (k)", dcc.Slider(2, 8, 1, value=4, id="cl-k")),
        control("Players", dcc.RadioItems(
            [{"label": " All QBs", "value": "all"}, {"label": " HOF-eligible only", "value": "eligible"}],
            "all", id="cl-pop", inline=True)),
    ], className="filter-row"),
    html.Div(id="cl-tiles", className="tile-row"),
    html.Div([card(dcc.Graph(id="cl-scatter")), card(dcc.Graph(id="cl-elbow"))], className="grid-2"),
    html.Div([card(dcc.Graph(id="cl-profile")), card(dcc.Graph(id="cl-hof"))], className="grid-2"),
    card([html.H3("Cluster members"), html.Div(id="cl-members")]),
])

app = Dash(__name__, title="QB Hall of Fame Dashboard")
server = app.server  # for gunicorn / Render / Heroku

app.layout = html.Div([
    html.Header([
        html.H1("NFL Quarterback Hall of Fame Predictor"),
        html.P(f"{len(df)} QB careers · {int(df['hof'].sum())} Hall of Famers · "
               f"{int(df['hof_eligible'].sum())} HOF-eligible"),
    ]),
    dcc.Tabs([
        dcc.Tab(explore_tab, label="1 · Explore Data", className="tab", selected_className="tab--selected"),
        dcc.Tab(lr_tab, label="2 · Logistic Regression", className="tab", selected_className="tab--selected"),
        dcc.Tab(cl_tab, label="3 · Clustering", className="tab", selected_className="tab--selected"),
    ]),
], className="page")


# --------------------------------------------------------------------------
# Tab 1 - Explore
# --------------------------------------------------------------------------
def filtered(eras, tiers, statuses):
    return df[df["debut_era"].isin(eras or []) & df["playoff_tier"].isin(tiers or [])
              & df["status"].isin(statuses or [])]


@app.callback(
    Output("ex-tiles", "children"), Output("ex-scatter", "figure"), Output("ex-box", "figure"),
    Output("ex-topbar", "figure"), Output("ex-corr", "figure"),
    Output("ex-table", "data"), Output("ex-table", "columns"),
    Input("ex-era", "value"), Input("ex-tier", "value"), Input("ex-status", "value"),
    Input("ex-x", "value"), Input("ex-y", "value"), Input("ex-stat", "value"),
    Input("ex-top", "value"), Input("ex-corr-cols", "value"),
)
def update_explore(eras, tiers, statuses, x, y, stat, top, corr_cols):
    d = filtered(eras, tiers, statuses)

    tiles = [
        stat_tile("QBs shown", f"{len(d)}"),
        stat_tile("Hall of Famers", f"{int(d['hof'].sum())}"),
        stat_tile("Median pass rating", f"{d['reg_pass_rtg'].median():.1f}" if len(d) else "–"),
        stat_tile("Median career yards", f"{d['reg_yds'].median():,.0f}" if len(d) else "–"),
    ]

    scatter = px.scatter(
        d, x=x, y=y, color="status", color_discrete_map=STATUS_COLORS,
        hover_name="name", hover_data={"first_season": True, "last_season": True, "status": False},
        labels={x: pretty(x), y: pretty(y)},
        category_orders={"status": list(STATUS_COLORS)},
    )
    scatter.update_traces(marker=dict(size=9, line=dict(width=1.5, color="white"), opacity=0.9))
    style(scatter, f"{pretty(y)} vs {pretty(x)}")

    box = px.box(
        d, x="hof_label", y=stat, color="hof_label", color_discrete_map=HOF_COLORS, points="all",
        hover_name="name", labels={stat: pretty(stat), "hof_label": ""},
        category_orders={"hof_label": ["Hall of Fame", "Not HOF"]},
    )
    box.update_traces(marker=dict(size=6, opacity=0.6), jitter=0.4)
    style(box, f"{pretty(stat)}: Hall of Famers vs everyone else").update_layout(showlegend=False)

    t = d.nlargest(10, top).sort_values(top)
    bar = go.Figure(go.Bar(
        x=t[top], y=t["name"], orientation="h", marker_color=[HOF_COLORS[h] for h in t["hof_label"]],
        text=t[top].round(2), textposition="outside", textfont_color=TEXT_2,
        customdata=t["hof_label"], hovertemplate="<b>%{y}</b><br>%{x}<br>%{customdata}<extra></extra>",
    ))
    style(bar, f"Top 10 by {pretty(top)} (blue = Hall of Fame)")
    bar.update_xaxes(showgrid=True, gridcolor=GRID)
    bar.update_yaxes(showgrid=False)

    cols = corr_cols or []
    if len(cols) >= 2 and len(d) > 2:
        corr = d[cols + ["hof"]].corr()
        labels = [pretty(c) for c in corr.columns]
        heat = go.Figure(go.Heatmap(
            z=corr.values, x=labels, y=labels, zmin=-1, zmax=1, colorscale=DIVERGING,
            text=corr.round(2).values, texttemplate="%{text}", textfont_size=10,
            hovertemplate="%{y} × %{x}<br>r = %{z:.2f}<extra></extra>", xgap=2, ygap=2,
        ))
        style(heat, "Correlation matrix (includes HOF)", height=480)
        heat.update_yaxes(autorange="reversed", showgrid=False)
    else:
        heat = style(go.Figure(), "Pick at least two features", height=480)

    table_cols = ["name", "status", "debut_era", "first_season", "last_season", "playoff_tier",
                  "reg_wins", "reg_losses", "reg_yds", "reg_td", "reg_int", "reg_pass_rtg",
                  "po_wins", "sb_wins", "pro_bowl", "all_pro_1st", "ap_mvp_1st"]
    data = d[table_cols].round(2).to_dict("records")
    columns = [{"name": pretty(c), "id": c} for c in table_cols]
    return tiles, scatter, box, bar, heat, data, columns


# --------------------------------------------------------------------------
# Tab 2 - Logistic Regression
# --------------------------------------------------------------------------
def make_model(log_c, weight):
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("logreg", LogisticRegression(C=10 ** log_c, max_iter=5000,
                                      class_weight=None if weight == "none" else "balanced")),
    ])


@app.callback(
    Output("lr-tiles", "children"), Output("lr-roc", "figure"), Output("lr-cm", "figure"),
    Output("lr-coef", "figure"), Output("lr-probs", "figure"), Output("lr-future", "figure"),
    Input("lr-features", "value"), Input("lr-c", "value"),
    Input("lr-threshold", "value"), Input("lr-weight", "value"),
)
def update_lr(features, log_c, threshold, weight):
    if not features:
        empty = style(go.Figure(), "Pick at least one feature")
        return [], empty, empty, empty, empty, empty

    train = df[df["hof_eligible"] == 1].reset_index(drop=True)
    X, y = train[features], train["hof"]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    proba = cross_val_predict(make_model(log_c, weight), X, y, cv=cv, method="predict_proba")[:, 1]
    pred = (proba >= threshold).astype(int)

    tiles = [
        stat_tile("ROC AUC", f"{roc_auc_score(y, proba):.3f}"),
        stat_tile("Accuracy", f"{accuracy_score(y, pred):.3f}"),
        stat_tile("Precision", f"{precision_score(y, pred, zero_division=0):.3f}"),
        stat_tile("Recall", f"{recall_score(y, pred, zero_division=0):.3f}"),
        stat_tile("F1", f"{f1_score(y, pred, zero_division=0):.3f}"),
    ]

    fpr, tpr, _ = roc_curve(y, proba)
    roc = go.Figure([
        go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color="#b4b4b4", dash="dash", width=1.5),
                   name="Chance", hoverinfo="skip"),
        go.Scatter(x=fpr, y=tpr, mode="lines", line=dict(color=SERIES[0], width=2.5, shape="hv"),
                   name=f"Model (AUC {roc_auc_score(y, proba):.3f})",
                   hovertemplate="FPR %{x:.2f}<br>TPR %{y:.2f}<extra></extra>"),
    ])
    style(roc, "ROC curve (cross-validated)")
    roc.update_xaxes(title="False positive rate", range=[0, 1])
    roc.update_yaxes(title="True positive rate", range=[0, 1.02])

    cm = confusion_matrix(y, pred, labels=[0, 1])
    cm_fig = go.Figure(go.Heatmap(
        z=cm, x=["Predicted: Not HOF", "Predicted: HOF"], y=["Actual: Not HOF", "Actual: HOF"],
        colorscale=SEQUENTIAL, showscale=False, text=cm, texttemplate="%{text}",
        textfont=dict(size=22), xgap=2, ygap=2,
        hovertemplate="%{y}<br>%{x}<br>%{z} players<extra></extra>",
    ))
    style(cm_fig, f"Confusion matrix at threshold {threshold:.2f}")
    cm_fig.update_yaxes(autorange="reversed", showgrid=False)

    full = make_model(log_c, weight).fit(X, y)
    coefs = pd.Series(full.named_steps["logreg"].coef_[0], index=features).sort_values()
    coef_fig = go.Figure(go.Bar(
        x=coefs.values, y=[pretty(c) for c in coefs.index], orientation="h",
        marker_color=[SERIES[0] if v >= 0 else SERIES[7] for v in coefs.values],
        hovertemplate="%{y}<br>coef %{x:.3f}<extra></extra>",
    ))
    style(coef_fig, "Standardized coefficients (blue raises HOF odds, red lowers them)")
    coef_fig.update_xaxes(showgrid=True, gridcolor=GRID, zeroline=True, zerolinecolor="#999")
    coef_fig.update_yaxes(showgrid=False)

    train = train.assign(proba=proba)
    misses = train[(train["hof"] == 1) | (train["proba"] >= threshold)].sort_values("proba")
    probs_fig = go.Figure(go.Bar(
        x=misses["proba"], y=misses["name"], orientation="h",
        marker_color=[HOF_COLORS[h] for h in misses["hof_label"]],
        customdata=misses["hof_label"],
        hovertemplate="<b>%{y}</b><br>P(HOF) %{x:.2f}<br>%{customdata}<extra></extra>",
    ))
    probs_fig.add_vline(x=threshold, line=dict(color=TEXT_2, dash="dot", width=1.5))
    style(probs_fig, "Actual Hall of Famers + predicted HOF (blue = inducted)",
          height=max(420, 22 * len(misses) + 100))
    probs_fig.update_xaxes(range=[0, 1.02], title="Cross-validated P(HOF)", showgrid=True, gridcolor=GRID)
    probs_fig.update_yaxes(showgrid=False)

    future = df[df["hof_eligible"] == 0].copy()
    future["proba"] = full.predict_proba(future[features])[:, 1]
    future = future.nlargest(15, "proba").sort_values("proba")
    future_fig = go.Figure(go.Bar(
        x=future["proba"], y=future["name"], orientation="h", marker_color=SERIES[1],
        text=future["proba"].map("{:.0%}".format), textposition="outside", textfont_color=TEXT_2,
        customdata=np.where(future["active"] == 1, "Active", "Retired < 5 yrs"),
        hovertemplate="<b>%{y}</b><br>P(HOF) %{x:.2f}<br>%{customdata}<extra></extra>",
    ))
    future_fig.add_vline(x=threshold, line=dict(color=TEXT_2, dash="dot", width=1.5))
    style(future_fig, "Not yet eligible: top 15 projected Hall of Fame probabilities (career to date)", height=520)
    future_fig.update_xaxes(range=[0, 1.1], showgrid=True, gridcolor=GRID, title="P(HOF)")
    future_fig.update_yaxes(showgrid=False)

    return tiles, roc, cm_fig, coef_fig, probs_fig, future_fig


# --------------------------------------------------------------------------
# Tab 3 - Clustering
# --------------------------------------------------------------------------
@app.callback(
    Output("cl-tiles", "children"), Output("cl-scatter", "figure"), Output("cl-elbow", "figure"),
    Output("cl-profile", "figure"), Output("cl-hof", "figure"), Output("cl-members", "children"),
    Input("cl-features", "value"), Input("cl-k", "value"), Input("cl-pop", "value"),
)
def update_clusters(features, k, pop):
    if not features or len(features) < 2:
        empty = style(go.Figure(), "Pick at least two features")
        return [], empty, empty, empty, empty, None

    d = (df[df["hof_eligible"] == 1] if pop == "eligible" else df).reset_index(drop=True)
    Xs = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(d[features]))

    km = KMeans(n_clusters=k, n_init=20, random_state=42).fit(Xs)
    # order clusters by mean pro bowls so labels are stable and meaningful
    raw = pd.Series(km.labels_)
    order = d.groupby(raw)["pro_bowl"].mean().sort_values(ascending=False).index
    remap = {old: new for new, old in enumerate(order)}
    d = d.assign(cluster=[f"Cluster {remap[c] + 1}" for c in km.labels_])
    names = [f"Cluster {i + 1}" for i in range(k)]
    colors = dict(zip(names, SERIES))

    pca = PCA(n_components=2).fit(Xs)
    pcs = pca.transform(Xs)
    d["PC1"], d["PC2"] = pcs[:, 0], pcs[:, 1]
    ev = pca.explained_variance_ratio_

    tiles = [
        stat_tile("Players clustered", f"{len(d)}"),
        stat_tile("Silhouette score", f"{silhouette_score(Xs, km.labels_):.3f}"),
        stat_tile("Variance shown in 2D", f"{ev.sum():.0%}"),
    ]

    scatter = px.scatter(
        d, x="PC1", y="PC2", color="cluster", symbol="hof_label",
        symbol_map={"Hall of Fame": "star", "Not HOF": "circle"},
        color_discrete_map=colors, category_orders={"cluster": names},
        hover_name="name", hover_data={f: ":.2f" for f in features} | {"PC1": False, "PC2": False},
        labels={"PC1": f"PC1 ({ev[0]:.0%} of variance)", "PC2": f"PC2 ({ev[1]:.0%} of variance)"},
    )
    scatter.update_traces(marker=dict(size=10, line=dict(width=1.5, color="white")))
    style(scatter, "Clusters in PCA space (stars = Hall of Fame)", height=480)

    ks = list(range(2, 9))
    inertia, sil = [], []
    for kk in ks:
        m = KMeans(n_clusters=kk, n_init=10, random_state=42).fit(Xs)
        inertia.append(m.inertia_)
        sil.append(silhouette_score(Xs, m.labels_))
    elbow = go.Figure(go.Scatter(
        x=ks, y=inertia, mode="lines+markers", line=dict(color=SERIES[0], width=2),
        marker=dict(size=9, color=[SERIES[1] if kk == k else SERIES[0] for kk in ks],
                    line=dict(width=2, color="white")),
        customdata=sil, hovertemplate="k = %{x}<br>Inertia %{y:.0f}<br>Silhouette %{customdata:.3f}<extra></extra>",
    ))
    style(elbow, "Elbow plot: inertia by k (orange = selected k)", height=480)
    elbow.update_xaxes(title="k", dtick=1)
    elbow.update_yaxes(title="Within-cluster sum of squares")

    z = pd.DataFrame(Xs, columns=features).assign(cluster=d["cluster"]).groupby("cluster").mean().reindex(names)
    lim = max(1.0, float(np.abs(z.values).max()))
    profile = go.Figure(go.Heatmap(
        z=z.values, x=[pretty(f) for f in features], y=names, colorscale=DIVERGING, zmin=-lim, zmax=lim,
        text=z.round(2).values, texttemplate="%{text}", xgap=2, ygap=2,
        hovertemplate="%{y}<br>%{x}<br>%{z:.2f} SD from mean<extra></extra>",
        colorbar=dict(title="SD"),
    ))
    style(profile, "Cluster profiles (mean z-score per feature)")
    profile.update_yaxes(autorange="reversed", showgrid=False)

    summary = d.groupby("cluster").agg(n=("name", "size"), hof=("hof", "sum")).reindex(names)
    summary["rate"] = summary["hof"] / summary["n"]
    hof_fig = go.Figure(go.Bar(
        x=names, y=summary["rate"], marker_color=[colors[n] for n in names],
        text=[f"{h}/{n}" for h, n in zip(summary["hof"], summary["n"])], textposition="outside",
        textfont_color=TEXT_2, hovertemplate="%{x}<br>HOF rate %{y:.0%}<br>%{text} players<extra></extra>",
    ))
    style(hof_fig, "Hall of Fame rate by cluster")
    hof_fig.update_yaxes(tickformat=".0%", range=[0, max(0.1, summary["rate"].max() * 1.2)])

    members = html.Div([
        html.Div([
            html.Div([html.Span(className="swatch", style={"background": colors[n]}),
                      html.B(f"{n} ({int(summary.loc[n, 'n'])})")]),
            html.P(", ".join(
                f"{r.name}{' ★' if r.hof else ''}"
                for r in d[d["cluster"] == n].sort_values("pro_bowl", ascending=False).itertuples()
            ), className="members"),
        ]) for n in names
    ])
    return tiles, scatter, elbow, profile, hof_fig, members


if __name__ == "__main__":
    app.run(debug=True)
