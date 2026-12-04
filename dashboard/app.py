"""
NFL QB Hall of Fame dashboard (Plotly Dash).

Tab 1  Explore Data & Clustering - pick stats to compare, plus the team's K-means QB archetypes
Tab 2  Logistic Regression       - the team's HOF model: CV results, test results, coefficients, lookup

Run locally from the repo root:  python dashboard/app.py   ->  http://127.0.0.1:8050
"""
import os

# Avoid scikit-learn's KMeans memory-leak warning on Windows (must be set before numpy/sklearn load)
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Dash, Input, Output, dash_table, dcc, html
from plotly.subplots import make_subplots
from sklearn.metrics import (
    accuracy_score, confusion_matrix, precision_score, recall_score, roc_auc_score, roc_curve,
)

import qb_models as m

# --------------------------------------------------------------------------
# Data + models (computed once at start-up)
# --------------------------------------------------------------------------
df = m.load_data()
df["cluster"], df["archetype"], CHOOSE_K, CLUSTER_Z = m.run_clustering(df)
LOGIT = m.run_logistic(df)
df["p_hof"] = LOGIT["proba"]

ERAS = sorted(df["debut_era"].unique())
TIERS = ["Won Super Bowl", "Won playoff game", "Made playoffs", "No playoffs"]
STATUSES = ["Hall of Fame", "Eligible, not inducted", "Not yet eligible"]

LABELS = {
    "reg_wins": "Reg. wins", "reg_losses": "Reg. losses", "reg_ties": "Reg. ties",
    "reg_win_pct": "Reg. win %", "po_wins": "Playoff wins", "po_losses": "Playoff losses",
    "po_win_pct": "Playoff win %", "po_games": "Playoff games", "sb_wins": "Super Bowl wins",
    "sb_appearances": "Super Bowl appearances", "reg_pass_rtg": "Passer rating",
    "reg_cmp": "Completions", "reg_att": "Pass attempts", "reg_cmp_pct": "Completion %",
    "reg_td": "Passing TDs", "reg_int": "Interceptions", "reg_td_int_ratio": "TD/INT ratio",
    "reg_yds": "Passing yards", "reg_td_per_g": "TDs per game", "reg_int_per_g": "INTs per game",
    "reg_yds_per_g": "Yards per game", "reg_yds_per_att": "Yards per attempt",
    "reg_rush_yds": "Rushing yards", "reg_rush_td": "Rushing TDs",
    "rush_yds_per_start": "Rush yards per start",
    "po_pass_rtg": "Playoff passer rating", "po_cmp": "Playoff completions",
    "po_att": "Playoff attempts", "po_cmp_pct": "Playoff completion %", "po_td": "Playoff TDs",
    "po_int": "Playoff INTs", "po_td_int_ratio": "Playoff TD/INT ratio", "po_yds": "Playoff yards",
    "po_td_per_g": "Playoff TDs per game", "po_int_per_g": "Playoff INTs per game",
    "po_yds_per_g": "Playoff yards per game", "po_yds_per_att": "Playoff yards per attempt",
    "po_rush_yds": "Playoff rushing yards", "po_rush_td": "Playoff rushing TDs",
    "games_played": "Games played", "reg_starts": "Reg. starts", "seasons_played": "Seasons",
    "first_season": "First season", "last_season": "Last season", "sacks": "Sacks taken",
    "fumbles": "Fumbles", "ap_mvp_1st": "MVP awards", "ap_mvp_2nd": "MVP 2nd place",
    "ap_mvp_3rd": "MVP 3rd place", "all_pro_1st": "1st-team All-Pro", "all_pro_2nd": "2nd-team All-Pro",
    "ap_opoy": "Offensive POY", "pro_bowl": "Pro Bowls", "sb_mvp": "Super Bowl MVPs",
    "p_hof": "P(HOF) from model",
}
STAT_COLS = [c for c in LABELS if c in df.columns and c != "p_hof"]
STAT_OPTIONS = [{"label": LABELS[c], "value": c} for c in STAT_COLS]
label = lambda c: LABELS.get(c, c)


def num(v) -> str:
    """32942 -> '32,942', 85.7 -> '85.7', 0.7537 -> '0.754'"""
    if pd.isna(v):
        return "–"
    return f"{v:,.0f}" if float(v).is_integer() or abs(v) >= 1000 else f"{v:.3g}"

# --------------------------------------------------------------------------
# Styling
# --------------------------------------------------------------------------
TEXT, TEXT_2, GRID, SURFACE = "#191919", "#666666", "#e8e8e8", "#ffffff"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
NEUTRAL = "#b4b4b4"
COLOR_MAPS = {
    "archetype": dict(zip(m.ARCHETYPE_ORDER, SERIES)),
    "status": {"Hall of Fame": SERIES[0], "Eligible, not inducted": NEUTRAL, "Not yet eligible": SERIES[1]},
    "debut_era": dict(zip(ERAS, SERIES)),
    "playoff_tier": dict(zip(TIERS, SERIES)),
}
ORDERS = {"archetype": m.ARCHETYPE_ORDER, "status": STATUSES, "debut_era": ERAS, "playoff_tier": TIERS}
GROUP_LABELS = {"archetype": "Archetype (cluster)", "status": "HOF status",
                "debut_era": "Debut era", "playoff_tier": "Playoff tier"}
GROUP_OPTIONS = [{"label": v, "value": k} for k, v in GROUP_LABELS.items()]
DIVERGING = [[0, "#257de0"], [0.5, "#f2f2f2"], [1, "#ec4647"]]
SEQUENTIAL = [[0, "#eef5fd"], [1, "#1a5aa3"]]


def style(fig, title="", height=420):
    fig.update_layout(
        title=dict(text=title, x=0, xanchor="left", font=dict(size=15, color=TEXT)),
        template="simple_white", paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
        font=dict(family="Inter, Segoe UI, sans-serif", color=TEXT_2, size=12),
        height=height, margin=dict(l=60, r=20, t=60, b=50),
        legend=dict(title_text="", orientation="h", y=1.01, yanchor="bottom", x=1, xanchor="right"),
        hoverlabel=dict(bgcolor="white", font_color=TEXT, bordercolor=GRID),
    )
    fig.update_xaxes(showgrid=False, linecolor="#cccccc", ticks="")
    fig.update_yaxes(gridcolor=GRID, linecolor="rgba(0,0,0,0)", ticks="")
    return fig


def hbar_axes(fig):
    fig.update_xaxes(showgrid=True, gridcolor=GRID)
    fig.update_yaxes(showgrid=False)
    return fig


def card(children, **kw):
    return html.Div(children, className="card", **kw)


def control(text, component, grow=1):
    return html.Div([html.Label(text, className="control-label"), component],
                    className="control", style={"flexGrow": grow})


def tile(text, value, sub=None):
    return html.Div([html.Div(value, className="tile-value"), html.Div(text, className="tile-label")]
                    + ([html.Div(sub, className="tile-sub")] if sub else []), className="tile")


def dropdown(id, value, options=STAT_OPTIONS, **kw):
    return dcc.Dropdown(options, value, id=id, clearable=False, **kw)


def section(title, note=None):
    return html.Div([html.H2(title)] + ([html.P(note, className="note")] if note else []), className="section")


def cluster_static():
    """Figures for the fixed K-means model (they don't depend on any control)."""
    counts = df["archetype"].value_counts()
    sil = CHOOSE_K.loc[CHOOSE_K["K"] == m.CLUSTER_K, "silhouette"].iloc[0]
    tiles = [tile(a, f"{counts[a]}", "QBs") for a in m.ARCHETYPE_ORDER] + [tile("Silhouette (k = 4)", f"{sil:.3f}")]

    ck = make_subplots(rows=1, cols=2, subplot_titles=("Within-cluster sum of squares", "Average silhouette"),
                       horizontal_spacing=0.14)
    for col, (metric, ks) in enumerate([("WCSS", CHOOSE_K), ("silhouette", CHOOSE_K[CHOOSE_K["K"] > 1])], 1):
        ck.add_trace(go.Scatter(
            x=ks["K"], y=ks[metric], mode="lines+markers", line=dict(color=SERIES[0], width=2),
            marker=dict(size=9, color=[SERIES[1] if k == m.CLUSTER_K else SERIES[0] for k in ks["K"]],
                        line=dict(width=2, color="white")),
            hovertemplate="K = %{x}<br>" + metric + " %{y:.3f}<extra></extra>", showlegend=False,
        ), row=1, col=col)
    style(ck, "Choosing K (orange = chosen K = 4)")
    ck.update_xaxes(title="K", dtick=1)
    ck.update_annotations(font=dict(size=12, color=TEXT_2))

    z = CLUSTER_Z.assign(archetype=df["archetype"]).groupby("archetype").mean().reindex(m.ARCHETYPE_ORDER)
    raw = df.groupby("archetype")[m.CLUSTER_FEATURES].mean().reindex(m.ARCHETYPE_ORDER)
    fmt = lambda v, f: f"{v:.2f}" if f == "reg_win_pct" else f"{v:.1f}"
    text = [[fmt(raw.loc[a, f], f) for f in m.CLUSTER_FEATURES] for a in m.ARCHETYPE_ORDER]
    lim = float(np.abs(z.values).max())
    profile = go.Figure(go.Heatmap(
        z=z.values, x=[label(f) for f in m.CLUSTER_FEATURES], y=m.ARCHETYPE_ORDER,
        colorscale=DIVERGING, zmin=-lim, zmax=lim, text=text, texttemplate="%{text}", xgap=2, ygap=2,
        hovertemplate="%{y}<br>%{x}: %{text} (%{z:+.2f} SD)<extra></extra>",
        colorbar=dict(title="SD from<br>mean", thickness=12),
    ))
    style(profile, "Cluster profiles: average per archetype (color = SDs from the mean)")
    profile.update_yaxes(autorange="reversed", showgrid=False)
    profile.update_xaxes(tickangle=-30)

    elig = df[df["hof_eligible"] == 1]
    s = elig.groupby("archetype")["hof"].agg(["sum", "size"]).reindex(m.ARCHETYPE_ORDER)
    rate = s["sum"] / s["size"]
    hof = go.Figure(go.Bar(
        x=m.ARCHETYPE_ORDER, y=rate, marker_color=[COLOR_MAPS["archetype"][a] for a in m.ARCHETYPE_ORDER],
        text=[f"{int(h)} of {int(n)}" for h, n in zip(s["sum"], s["size"])], textposition="outside",
        textfont_color=TEXT_2, cliponaxis=False,
        hovertemplate="%{x}<br>%{y:.0%} in the HOF (%{text} eligible QBs)<extra></extra>",
    ))
    style(hof, "Hall of Fame rate by archetype (HOF-eligible QBs only)")
    hof.update_yaxes(tickformat=".0%", range=[0, 1.12])
    return tiles, ck, profile, hof


CL_TILES, CL_CHOOSE_K, CL_PROFILE, CL_HOF = cluster_static()


# --------------------------------------------------------------------------
# Tab 1 - Explore Data & Clustering
# --------------------------------------------------------------------------
explore_tab = html.Div([
    html.Div([
        control("Debut era", dcc.Dropdown(ERAS, ERAS, multi=True, id="f-era")),
        control("Playoff tier", dcc.Dropdown(TIERS, TIERS, multi=True, id="f-tier")),
        control("Archetype", dcc.Dropdown(m.ARCHETYPE_ORDER, m.ARCHETYPE_ORDER, multi=True, id="f-arch")),
        control("HOF status", dcc.Dropdown(STATUSES, STATUSES, multi=True, id="f-status")),
    ], className="filter-row sticky"),
    html.Div(id="ex-tiles", className="tile-row"),

    html.Div([
        card([
            html.Div([
                control("X axis", dropdown("ex-x", "reg_starts")),
                control("Y axis", dropdown("ex-y", "reg_pass_rtg")),
                control("Color by", dropdown("ex-color", "archetype", GROUP_OPTIONS)),
            ], className="filter-row"),
            dcc.Graph(id="ex-scatter"),
        ]),
        card([
            html.Div([
                control("Stat", dropdown("ex-dist", "pro_bowl")),
                control("Group by", dropdown("ex-group", "archetype", GROUP_OPTIONS)),
            ], className="filter-row"),
            dcc.Graph(id="ex-box"),
        ]),
    ], className="grid-2"),

    html.Div([
        card([
            control("Top 10 by", dropdown("ex-top", "pro_bowl")),
            dcc.Graph(id="ex-topbar"),
        ]),
        card([
            control("Correlation stats", dcc.Dropdown(
                STAT_OPTIONS, ["pro_bowl", "all_pro_1st", "ap_mvp_1st", "sb_wins", "po_wins",
                               "reg_yds", "reg_pass_rtg", "reg_win_pct", "reg_starts"],
                multi=True, id="ex-corr-cols")),
            dcc.Graph(id="ex-corr"),
        ]),
    ], className="grid-2"),

    section(
        "QB archetypes: K-means clustering",
        f"From models/clustering.ipynb. K-means (k = {m.CLUSTER_K}) on {len(m.CLUSTER_FEATURES)} standardized "
        "career stats: " + ", ".join(label(f) for f in m.CLUSTER_FEATURES) + ". The HOF label is not "
        "used to fit the model. Clusters are numbered by average starts and named from their profiles. "
        "This section always covers all 206 QBs; the filters above don't apply to it.",
    ),
    html.Div(CL_TILES, className="tile-row"),
    html.Div([
        card(dcc.Graph(figure=CL_CHOOSE_K)),
        card(dcc.Graph(figure=CL_PROFILE)),
    ], className="grid-2"),
    html.Div([
        card(dcc.Graph(figure=CL_HOF)),
        card([
            control("Compare archetypes by", dropdown(
                "cl-cross", "debut_era",
                [{"label": "Debut era", "value": "debut_era"}, {"label": "Playoff tier", "value": "playoff_tier"},
                 {"label": "HOF status", "value": "status"}])),
            dcc.Graph(id="cl-crosstab"),
        ]),
    ], className="grid-2"),
    card([
        control("Show members of", dropdown("cl-members-arch", "Elite",
                                            [{"label": a, "value": a} for a in m.ARCHETYPE_ORDER])),
        html.Div(id="cl-members"),
    ]),

    section("Career data", "Uses the filters at the top. Click a column header to sort, or type in the row under it to filter."),
    card(dash_table.DataTable(
        id="ex-table", page_size=15, sort_action="native", filter_action="native",
        style_table={"overflowX": "auto"},
        style_cell={"fontFamily": "Inter, Segoe UI, sans-serif", "fontSize": 12, "padding": "6px",
                    "color": TEXT, "border": f"1px solid {GRID}", "textAlign": "left"},
        style_header={"fontWeight": 600, "backgroundColor": "#f7f7f7"},
    )),
])


def filtered(eras, tiers, archs, statuses):
    return df[df["debut_era"].isin(eras or []) & df["playoff_tier"].isin(tiers or [])
              & df["archetype"].isin(archs or []) & df["status"].isin(statuses or [])]


def hof_ring(d, x, y):
    h = d[d["hof"] == 1]
    return go.Scatter(x=h[x], y=h[y], mode="markers", name="Hall of Fame (ring)", hoverinfo="skip",
                      marker=dict(symbol="circle-open", size=17, color=TEXT, line=dict(width=1.5)))


app = Dash(__name__, title="QB Hall of Fame Dashboard", suppress_callback_exceptions=True)
server = app.server  # for gunicorn / Render


@app.callback(
    Output("ex-tiles", "children"), Output("ex-scatter", "figure"), Output("ex-box", "figure"),
    Output("ex-topbar", "figure"), Output("ex-corr", "figure"),
    Output("ex-table", "data"), Output("ex-table", "columns"),
    Input("f-era", "value"), Input("f-tier", "value"), Input("f-arch", "value"), Input("f-status", "value"),
    Input("ex-x", "value"), Input("ex-y", "value"), Input("ex-color", "value"),
    Input("ex-dist", "value"), Input("ex-group", "value"),
    Input("ex-top", "value"), Input("ex-corr-cols", "value"),
)
def update_explore(eras, tiers, archs, statuses, x, y, color, dist, group, top, corr_cols):
    d = filtered(eras, tiers, archs, statuses)
    tiles = [
        tile("QBs shown", f"{len(d)}", f"of {len(df)}"),
        tile("Hall of Famers", f"{int(d['hof'].sum())}"),
        tile("Median passer rating", f"{d['reg_pass_rtg'].median():.1f}" if len(d) else "–"),
        tile("Median career yards", f"{d['reg_yds'].median():,.0f}" if len(d) else "–"),
        tile("Median starts", f"{d['reg_starts'].median():.0f}" if len(d) else "–"),
    ]

    # scatter
    scatter = go.Figure()
    for g in ORDERS[color]:
        s = d[d[color] == g]
        if s.empty:
            continue
        scatter.add_trace(go.Scatter(
            x=s[x], y=s[y], mode="markers", name=g,
            marker=dict(size=9, color=COLOR_MAPS[color][g], line=dict(width=1.5, color="white")),
            customdata=np.stack([s["name"], s["archetype"], s["status"], s["first_season"], s["last_season"]], axis=-1),
            hovertemplate="<b>%{customdata[0]}</b> (%{customdata[3]}–%{customdata[4]})<br>"
                          f"{label(x)}: %{{x:,.4~g}}<br>{label(y)}: %{{y:,.4~g}}<br>"
                          "%{customdata[1]} · %{customdata[2]}<extra></extra>",
        ))
    scatter.add_trace(hof_ring(d, x, y))
    style(scatter, f"{label(y)} vs {label(x)}", height=460)
    scatter.update_xaxes(title=label(x))
    scatter.update_yaxes(title=label(y))

    # distribution
    box = go.Figure()
    for g in ORDERS[group]:
        s = d[d[group] == g]
        if s.empty:
            continue
        box.add_trace(go.Box(
            y=s[dist], name=g, marker_color=COLOR_MAPS[group][g], boxpoints="all", jitter=0.45,
            pointpos=0, marker=dict(size=5, opacity=0.55), line=dict(width=1.5), fillcolor="rgba(0,0,0,0)",
            text=s["name"], hovertemplate="<b>%{text}</b><br>" + f"{label(dist)}: " + "%{y:,.4~g}<extra></extra>",
        ))
    style(box, f"{label(dist)} by {GROUP_LABELS[group].lower()}", height=460).update_layout(showlegend=False)
    box.update_yaxes(title=label(dist))

    # top 10
    t = d.dropna(subset=[top]).nlargest(10, top).sort_values(top)
    bar = go.Figure(go.Bar(
        x=t[top], y=t["name"], orientation="h",
        marker_color=[SERIES[0] if h else NEUTRAL for h in t["hof"]],
        text=t[top].map(num), textposition="outside", textfont_color=TEXT_2,
        customdata=t["status"], hovertemplate="<b>%{y}</b><br>%{x:,.4~g}<br>%{customdata}<extra></extra>",
        cliponaxis=False,
    ))
    hbar_axes(style(bar, f"Top 10 by {label(top)} (blue = Hall of Fame)", height=460))
    bar.update_layout(margin=dict(r=50))

    # correlation
    cols = corr_cols or []
    if len(cols) >= 2 and len(d) > 2:
        corr = d[cols + ["hof"]].corr()
        names = [label(c) for c in cols] + ["Hall of Fame"]
        heat = go.Figure(go.Heatmap(
            z=corr.values, x=names, y=names, zmin=-1, zmax=1, colorscale=DIVERGING,
            text=corr.round(2).values, texttemplate="%{text}", textfont_size=10, xgap=2, ygap=2,
            hovertemplate="%{y} × %{x}<br>r = %{z:.2f}<extra></extra>",
        ))
        style(heat, "Correlation matrix (last row = HOF)", height=460)
        heat.update_yaxes(autorange="reversed", showgrid=False)
    else:
        heat = style(go.Figure(), "Pick at least two stats", height=460)

    table_cols = ["name", "status", "archetype", "debut_era", "first_season", "last_season",
                  "playoff_tier", "reg_starts", "reg_win_pct", "reg_yds", "reg_td", "reg_int",
                  "reg_pass_rtg", "po_wins", "sb_wins", "pro_bowl", "all_pro_1st", "ap_mvp_1st", "p_hof"]
    data = d[table_cols].round(3).to_dict("records")
    columns = [{"name": "Name" if c == "name" else LABELS.get(c, GROUP_LABELS.get(c, c.replace("_", " ").title())),
                "id": c} for c in table_cols]
    return tiles, scatter, box, bar, heat, data, columns


@app.callback(Output("cl-crosstab", "figure"), Input("cl-cross", "value"))
def update_crosstab(by):
    ct = pd.crosstab(df["archetype"], df[by]).reindex(index=m.ARCHETYPE_ORDER, columns=ORDERS[by], fill_value=0)
    fig = go.Figure(go.Heatmap(
        z=ct.values, x=ct.columns, y=ct.index, colorscale=SEQUENTIAL, showscale=False,
        text=ct.values, texttemplate="%{text}", textfont=dict(size=13), xgap=2, ygap=2,
        hovertemplate="%{y}<br>%{x}: %{z} QBs<extra></extra>",
    ))
    style(fig, f"Archetype × {GROUP_LABELS[by].lower()} (count of QBs)", height=380)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return fig


@app.callback(Output("cl-members", "children"), Input("cl-members-arch", "value"))
def update_members(arch):
    d = df[df["archetype"] == arch].sort_values(["hof", "pro_bowl"], ascending=False)
    cols = ["name", "status", "first_season", "last_season"] + m.CLUSTER_FEATURES
    return dash_table.DataTable(
        data=d[cols].round(2).to_dict("records"),
        columns=[{"name": "Name" if c == "name" else LABELS.get(c, GROUP_LABELS.get(c, c)), "id": c} for c in cols],
        page_size=12, sort_action="native", style_table={"overflowX": "auto", "marginTop": "10px"},
        style_cell={"fontFamily": "Inter, Segoe UI, sans-serif", "fontSize": 12, "padding": "6px",
                    "color": TEXT, "border": f"1px solid {GRID}", "textAlign": "left"},
        style_header={"fontWeight": 600, "backgroundColor": "#f7f7f7"},
        style_data_conditional=[{"if": {"filter_query": '{status} = "Hall of Fame"'}, "fontWeight": 600}],
    )


# --------------------------------------------------------------------------
# Tab 2 - Logistic Regression
# --------------------------------------------------------------------------
L = LOGIT
logit_tab = html.Div([
    html.P([
        "From models/logistic_model.ipynb. A standardized logistic regression (scikit-learn defaults) on ",
        html.B(f"{len(m.LOGIT_FEATURES)} career stats"),
        " (missing values filled with 0). It is trained on the ",
        html.B(f"{len(L['y_train'])} HOF-eligible QBs"),
        f" ({int(L['y_train'].sum())} in the Hall of Fame), then tested on the ",
        html.B(f"{len(L['y_test'])} QBs who are not yet eligible"),
        ". For them, the team's own list of likely future Hall of Famers stands in as the true answer.",
    ], className="note"),

    section("Baseline: predict \"not HOF\" for everyone"),
    html.Div([
        tile("HOF rate (eligible QBs)", f"{L['base_rate']:.1%}"),
        tile("Accuracy of always guessing no", f"{L['base_accuracy']:.3f}"),
        tile("Log loss, base rate for everyone", f"{L['base_log_loss']:.3f}"),
        tile("Model log loss (5-fold CV)", f"{L['cv_log_loss']:.3f}",
             "lower is better" if L["cv_log_loss"] < L["base_log_loss"] else "worse than baseline"),
    ], className="tile-row"),

    section("Cross-validation on HOF-eligible QBs",
            "5-fold stratified CV, so every player is scored by a model that never saw them."),
    card(control("Decision threshold", dcc.Slider(0.05, 0.95, 0.05, value=0.5, id="lr-cv-threshold",
                                                  marks={v: f"{v:.1f}" for v in [0.1, 0.3, 0.5, 0.7, 0.9]}))),
    html.Div(id="lr-cv-tiles", className="tile-row"),
    html.Div([card(dcc.Graph(id="lr-cv-cm")), card(dcc.Graph(id="lr-roc"))], className="grid-2"),
    card(dcc.Graph(id="lr-cv-probs")),

    section("Test: QBs not yet eligible",
            "The model is fit on all eligible QBs and scores the rest. The notebook uses a 0.2 threshold here. "
            "Debatable picks not on the list: Jalen Hurts, Jared Goff, Joe Flacco."),
    card(control("Decision threshold", dcc.Slider(0.05, 0.95, 0.05, value=0.2, id="lr-test-threshold",
                                                  marks={v: f"{v:.1f}" for v in [0.1, 0.3, 0.5, 0.7, 0.9]}))),
    html.Div(id="lr-test-tiles", className="tile-row"),
    html.Div([card(dcc.Graph(id="lr-test-cm")), card(dcc.Graph(id="lr-test-probs"))], className="grid-2"),

    section("What drives the model"),
    card([
        control("Show top", dcc.Slider(5, len(m.LOGIT_FEATURES), 5, value=15, id="lr-ncoef")),
        dcc.Graph(id="lr-coef"),
    ]),

    section("Player lookup"),
    card([
        control("Quarterback", dcc.Dropdown(sorted(df["name"]), "Patrick Mahomes", id="lr-player", clearable=False)),
        html.Div(id="lr-player-card"),
    ]),
])


def cm_figure(y, pred, title):
    cm = confusion_matrix(y, pred, labels=[0, 1])
    fig = go.Figure(go.Heatmap(
        z=cm, x=["Predicted: not HOF", "Predicted: HOF"], y=["Actual: not HOF", "Actual: HOF"],
        colorscale=SEQUENTIAL, showscale=False, text=cm, texttemplate="%{text}", textfont=dict(size=24),
        xgap=2, ygap=2, hovertemplate="%{y}<br>%{x}<br>%{z} QBs<extra></extra>",
    ))
    style(fig, title, height=400)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return fig


def metric_tiles(y, pred, proba=None):
    tiles = [
        tile("Accuracy", f"{accuracy_score(y, pred):.3f}"),
        tile("Precision", f"{precision_score(y, pred, zero_division=0):.3f}", "of predicted HOF, share correct"),
        tile("Recall", f"{recall_score(y, pred, zero_division=0):.3f}", "of actual HOF, share found"),
    ]
    if proba is not None:
        tiles.append(tile("ROC AUC", f"{roc_auc_score(y, proba):.3f}"))
    return tiles


def prob_bars(names, proba, truth, threshold, title, truth_label):
    order = np.argsort(proba)
    names, proba, truth = np.asarray(names)[order], np.asarray(proba)[order], np.asarray(truth)[order]
    fig = go.Figure()
    for val, nm, col in [(1, truth_label, SERIES[0]), (0, "Not HOF", NEUTRAL)]:
        mask = truth == val
        fig.add_trace(go.Bar(
            x=proba[mask], y=names[mask], orientation="h", name=nm, marker_color=col,
            text=[f"{p:.0%}" if p >= 0.005 else "<1%" for p in proba[mask]], textposition="outside",
            textfont_color=TEXT_2, cliponaxis=False,
            hovertemplate="<b>%{y}</b><br>P(HOF) %{x:.3f}<br>" + nm + "<extra></extra>",
        ))
    fig.add_vline(x=threshold, line=dict(color=TEXT, dash="dot", width=1.5),
                  annotation_text=f"threshold {threshold:.2f}", annotation_position="top")
    style(fig, title, height=max(400, 24 * len(names) + 120))
    fig.update_layout(yaxis=dict(categoryorder="array", categoryarray=list(names)), barmode="overlay",
                      margin=dict(r=50))
    fig.update_xaxes(range=[0, 1], title="P(HOF)", tickformat=".0%")
    return hbar_axes(fig)


@app.callback(
    Output("lr-cv-tiles", "children"), Output("lr-cv-cm", "figure"), Output("lr-roc", "figure"),
    Output("lr-cv-probs", "figure"), Input("lr-cv-threshold", "value"),
)
def update_cv(threshold):
    y, p = L["y_train"].to_numpy(), L["p_cv"]
    pred = (p >= threshold).astype(int)

    fpr, tpr, _ = roc_curve(y, p)
    roc = go.Figure([
        go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=NEUTRAL, dash="dash", width=1.5),
                   name="Chance", hoverinfo="skip"),
        go.Scatter(x=fpr, y=tpr, mode="lines", line=dict(color=SERIES[0], width=2.5, shape="hv"),
                   name=f"Model (AUC {roc_auc_score(y, p):.3f})",
                   hovertemplate="FPR %{x:.2f}<br>TPR %{y:.2f}<extra></extra>"),
    ])
    style(roc, "ROC curve (cross-validated)", height=400)
    roc.update_xaxes(title="False positive rate", range=[0, 1])
    roc.update_yaxes(title="True positive rate", range=[0, 1.02])

    train = df.loc[L["train_idx"]].assign(p=p, y=y)
    show = train[(train["y"] == 1) | (train["p"] >= min(threshold, 0.1))]
    probs = prob_bars(show["name"], show["p"], show["y"], threshold,
                      "Cross-validated P(HOF): all Hall of Famers plus anyone above 10% or the threshold",
                      "Hall of Fame")
    return (metric_tiles(y, pred, p), cm_figure(y, pred, f"Confusion matrix at threshold {threshold:.2f}"),
            roc, probs)


@app.callback(
    Output("lr-test-tiles", "children"), Output("lr-test-cm", "figure"), Output("lr-test-probs", "figure"),
    Input("lr-test-threshold", "value"),
)
def update_test(threshold):
    y, p = L["y_test"].to_numpy(), L["p_test"]
    pred = (p >= threshold).astype(int)
    test = df.loc[L["test_idx"]].assign(p=p, y=y)
    show = test[(test["y"] == 1) | (test["p"] >= 0.01)]
    probs = prob_bars(show["name"], show["p"], show["y"], threshold,
                      "P(HOF) for the team's list of likely future Hall of Famers, plus anyone above 1%",
                      "On the team's list")
    return (metric_tiles(y, pred),
            cm_figure(y, pred, f"Test confusion matrix at threshold {threshold:.2f}"), probs)


@app.callback(Output("lr-coef", "figure"), Input("lr-ncoef", "value"))
def update_coef(n):
    c = L["coefs"].reindex(L["coefs"].abs().sort_values(ascending=False).index).head(n).iloc[::-1]
    fig = go.Figure(go.Bar(
        x=c.values, y=[label(f) for f in c.index], orientation="h",
        marker_color=[SERIES[0] if v >= 0 else SERIES[7] for v in c.values],
        hovertemplate="%{y}<br>coefficient %{x:+.3f}<extra></extra>",
    ))
    style(fig, f"Top {n} coefficients by size (standardized; blue raises HOF odds, red lowers them)",
          height=max(380, 24 * n + 120))
    fig.update_xaxes(zeroline=True, zerolinecolor="#999", title="Change in log-odds per 1 SD")
    return hbar_axes(fig)


@app.callback(Output("lr-player-card", "children"), Input("lr-player", "value"))
def update_player(name):
    r = df[df["name"] == name].iloc[0]
    eligible = r["hof_eligible"] == 1
    source = "cross-validated (model never saw this player)" if eligible else "model trained on eligible QBs"
    truth = r["status"] if eligible else ("On the team's likely-HOF list" if name in m.EST_HOF else "Not on the team's list")
    stats = ["reg_starts", "reg_win_pct", "reg_yds", "reg_td", "reg_pass_rtg", "pro_bowl",
             "all_pro_1st", "ap_mvp_1st", "po_wins", "sb_wins"]
    return html.Div([
        html.Div([
            tile("P(HOF)", f"{r['p_hof']:.1%}", source),
            tile("Status", r["status"], truth if not eligible else None),
            tile("Archetype", r["archetype"]),
            tile("Career", f"{int(r['first_season'])}–{int(r['last_season'])}",
                 "active" if r["active"] == 1 else "retired"),
        ], className="tile-row"),
        html.Div([tile(label(s), num(r[s])) for s in stats], className="tile-row small"),
    ])


# --------------------------------------------------------------------------
# Layout
# --------------------------------------------------------------------------
app.layout = html.Div([
    html.Header([
        html.H1("NFL Quarterback Hall of Fame Predictor"),
        html.P(f"{len(df)} QB careers · {int(df['hof'].sum())} Hall of Famers · "
               f"{int(df['hof_eligible'].sum())} HOF-eligible · source: data/post/qb_careers.csv"),
    ]),
    dcc.Tabs([
        dcc.Tab(explore_tab, label="Explore Data & Clustering", className="tab", selected_className="tab--selected"),
        dcc.Tab(logit_tab, label="Logistic Regression", className="tab", selected_className="tab--selected"),
    ]),
], className="page")


if __name__ == "__main__":
    app.run(debug=True)
