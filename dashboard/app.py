"""
NFL Quarterback Hall of Fame Predictor (Plotly Dash).

Four tabs, each at its own URL (switching happens in the browser, without a reload):
  /         data overview   every career on one timeline, status and decade counts, career leaders,
                            and the full table with search and filters
  /eda      EDA & clusters  what separates Hall of Famers, the K-means archetypes (models/clustering.ipynb),
                            archetype mix, correlations, any two stats
  /model    model           logistic regression (models/logistic_model.ipynb), cross-validated: threshold,
                            metrics, ROC, confusion matrix, coefficients, next in line
  /lookup   player lookup   one player's probability and profile, and a tool that scores typed-in stats

Run locally from the repo root:  python dashboard/app.py   ->  http://127.0.0.1:8050
Models: qb_models.py. Chart colors and Plotly theme: theme.py. Page styles: assets/style.css.
"""
import json
import os

# Avoid scikit-learn's KMeans memory-leak warning on Windows (must be set before numpy/sklearn load)
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Dash, Input, Output, ctx, dash_table, dcc, html
from plotly.subplots import make_subplots
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score, roc_auc_score

import qb_models as m
import theme as t

# --------------------------------------------------------------------------
# Data and models (computed once at start-up)
# --------------------------------------------------------------------------
df = m.load_data()
df["cluster"], df["archetype"], CHOOSE_K, CLUSTER_Z = m.run_clustering(df)
WARD = m.ward_check(CLUSTER_Z, df["archetype"])
L = m.run_logistic(df)
df["p_hof"] = L["proba"]
MODEL = L["model"]

N = len(df)
N_HOF = int(df["hof"].sum())
N_ELIG = int(df["hof_eligible"].sum())
N_TEST = N - N_ELIG
FIRST, LAST = int(df["first_season"].min()), int(df["last_season"].max())
ELIG = df[df["hof_eligible"] == 1]
TRAIN = df.loc[L["train_idx"]].assign(p=L["p_cv"], y=L["y_train"].to_numpy())
HELD = df.loc[L["held_idx"]].assign(p=L["p_held"], y=L["y_held"].to_numpy())   # held-out eligible QBs
TEST = df.loc[L["test_idx"]].assign(p=L["p_test"], y=L["y_test"].to_numpy())   # not yet eligible
OOS = pd.concat([TRAIN, HELD])   # every eligible QB with an out-of-sample probability
AUC = roc_auc_score(TRAIN["y"], TRAIN["p"])
COEFS = L["coefs"].reindex(L["coefs"].abs().sort_values(ascending=False).index)
THRESH_CV = m.THRESHOLD
THRESH_TEST = m.THRESHOLD

ERAS = sorted(df["debut_era"].unique())
TIERS = ["No playoffs", "Made playoffs", "Won playoff game", "Won Super Bowl"]
STATUSES = ["Hall of Fame", "Eligible, not inducted", "Not yet eligible"]
ARCHS = m.ARCHETYPE_ORDER

LABELS = {
    "reg_wins": "Wins", "reg_losses": "Losses", "reg_ties": "Ties",
    "reg_win_pct": "Win %", "po_wins": "Playoff wins", "po_losses": "Playoff losses",
    "po_win_pct": "Playoff win %", "po_games": "Playoff games", "sb_wins": "Super Bowl wins",
    "sb_appearances": "Super Bowl appearances", "reg_pass_rtg": "Passer rating",
    "reg_cmp": "Completions", "reg_att": "Pass attempts", "reg_cmp_pct": "Completion %",
    "reg_td": "Passing TDs", "reg_int": "Interceptions", "reg_td_int_ratio": "TD/INT ratio",
    "reg_yds": "Passing yards", "reg_td_per_g": "TDs per game", "reg_int_per_g": "INTs per game",
    "reg_yds_per_g": "Yards per game", "reg_yds_per_att": "Yards per attempt",
    "reg_rush_yds": "Rushing yards", "reg_rush_td": "Rushing TDs",
    "rush_yds_per_start": "Rushing yards per start",
    "po_pass_rtg": "Playoff passer rating", "po_cmp": "Playoff completions",
    "po_att": "Playoff attempts", "po_cmp_pct": "Playoff completion %", "po_td": "Playoff TDs",
    "po_int": "Playoff INTs", "po_td_int_ratio": "Playoff TD/INT ratio", "po_yds": "Playoff yards",
    "po_td_per_g": "Playoff TDs per game", "po_int_per_g": "Playoff INTs per game",
    "po_yds_per_g": "Playoff yards per game", "po_yds_per_att": "Playoff yards per attempt",
    "po_rush_yds": "Playoff rushing yards", "po_rush_td": "Playoff rushing TDs",
    "games_played": "Games played", "reg_starts": "Starts", "seasons_played": "Seasons",
    "first_season": "First season", "last_season": "Last season", "sacks": "Sacks taken",
    "fumbles": "Fumbles", "ap_mvp_1st": "MVP awards", "ap_mvp_2nd": "MVP runner-up",
    "ap_mvp_3rd": "MVP third place", "all_pro_1st": "First-team All-Pro", "all_pro_2nd": "Second-team All-Pro",
    "ap_opoy": "Offensive Player of the Year", "pro_bowl": "Pro Bowls", "sb_mvp": "Super Bowl MVPs",
    "sb_wins_per_season": "Super Bowl wins per season", "sb_appearances_per_season": "Super Bowl trips per season",
    "reg_rush_yds_per_g": "Rushing yards per game", "reg_rush_td_per_g": "Rushing TDs per game",
    "po_rush_yds_per_g": "Playoff rushing yards per game", "po_rush_td_per_g": "Playoff rushing TDs per game",
    "ap_mvp_1st_per_season": "MVPs per season", "ap_mvp_2nd_per_season": "MVP runner-up per season",
    "ap_mvp_3rd_per_season": "MVP third place per season", "all_pro_1st_per_season": "First-team All-Pro per season",
    "all_pro_2nd_per_season": "Second-team All-Pro per season", "ap_opoy_per_season": "OPOY per season",
    "pro_bowl_per_season": "Pro Bowls per season", "sb_mvp_per_season": "Super Bowl MVPs per season",
    "p_hof": "P(HOF)",
}
SHORT = {"reg_starts": "Starts", "reg_win_pct": "Win %", "reg_pass_rtg": "Rating", "reg_yds_per_g": "Yds/game",
         "rush_yds_per_start": "Rush/start", "pro_bowl": "Pro Bowls", "po_wins": "Playoff wins",
         "sb_appearances": "SB trips"}
STAT_COLS = [c for c in LABELS if c in df.columns and c != "p_hof" and not c.endswith("_per_season")
             and "rush_yds_per_g" not in c and "rush_td_per_g" not in c]
STAT_OPTIONS = [{"label": LABELS[c], "value": c} for c in STAT_COLS]
label = lambda c: LABELS.get(c, c)

GROUPS = {"archetype": "Archetype", "status": "Status", "debut_era": "Debut era", "playoff_tier": "Playoff tier"}
GROUP_OPTIONS = [{"label": v, "value": k} for k, v in GROUPS.items()]
ORDERS = {"archetype": ARCHS, "status": STATUSES, "debut_era": ERAS, "playoff_tier": TIERS}
COLOR_MAPS = {
    "archetype": t.ARCHETYPE_COLORS,
    "status": t.STATUS_COLORS,
    "debut_era": dict(zip(ERAS, t.ERA_RAMP)),
    "playoff_tier": t.TIER_COLORS,
}
SHOW_OPTIONS = [{"label": "All", "value": "all"}, {"label": "Eligible", "value": "eligible"},
                {"label": "Not yet eligible", "value": "test"}]
CORR_DEFAULT = ["pro_bowl", "all_pro_1st", "ap_mvp_1st", "sb_wins", "po_wins",
                "reg_yds", "reg_pass_rtg", "reg_win_pct", "reg_starts"]
LOOKUP_STATS = ["reg_starts", "reg_win_pct", "reg_yds", "reg_td", "reg_pass_rtg", "po_wins",
                "sb_wins", "pro_bowl", "all_pro_1st", "ap_mvp_1st"]

PAGES = [
    ("data", "/", "Data overview"),
    ("eda", "/eda", "EDA & clustering"),
    ("model", "/model", "Model"),
    ("lookup", "/lookup", "Player lookup"),
]
SITE_TITLE = "QB Hall of Fame Predictor"


def num(v) -> str:
    """32942 -> '32,942', 85.7 -> '85.7'"""
    if pd.isna(v):
        return "–"
    v = float(v)
    return f"{v:,.0f}" if v.is_integer() or abs(v) >= 1000 else f"{v:.3g}"


def pct(p) -> str:
    """A probability as a percentage: '>99.9%', '47.9%', '<0.1%'."""
    if pd.isna(p):
        return "–"
    if p >= 0.9995:
        return ">99.9%"
    if p < 0.0005:
        return "<0.1%"
    return f"{p * 100:.1f}%"


def stat_text(c, v) -> str:
    if pd.isna(v):
        return "–"
    if c.endswith("win_pct"):
        return f"{v:.3f}"
    if c in ("reg_pass_rtg", "po_pass_rtg", "reg_cmp_pct", "reg_yds_per_g", "rush_yds_per_start",
             "reg_yds_per_att"):
        return f"{v:.1f}"
    return num(v)


def prose(c) -> str:
    s = label(c)
    keep = ("Pro", "Super", "MVP", "First-team", "Second-team", "Offensive", "TD/INT")
    return s if s.split()[0] in keep else s[0].lower() + s[1:]


def ordinal(n: int) -> str:
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def pct_of(c, v) -> float:
    """Percentile of value v among all careers for stat c (ties count half)."""
    s = df[c]
    return float(((s < v).mean() + 0.5 * (s == v).mean()) * 100)


# --------------------------------------------------------------------------
# Layout helpers
# --------------------------------------------------------------------------
def page(pid, hero, rows):
    """One tab: a blue feature block, then rows of cream panels."""
    return html.Div(id=f"page-{pid}", className="page" if pid == "data" else "page is-hidden", children=[
        html.Div(html.Section(hero, className=f"hero hero--{pid}"), className="wrap"),
        html.Div(rows, className="wrap page__body"),
    ])


def row(*kids):
    return html.Div(list(kids), className="row")


def panel(title, body=None, note=None, controls=None, span=12, title_id=None, cls=""):
    text = [html.H2(title, className="panel__title", **({"id": title_id} if title_id else {}))]
    if note:
        text.append(html.P(note, className="panel__note"))
    head = [html.Div(text, className="panel__text")]
    if controls:
        head.append(html.Div(controls, className="panel__controls"))
    kids = [html.Div(head, className="panel__head")]
    if body is not None:
        kids.append(body)
    return html.Section(kids, className=f"panel span-{span} {cls}".strip())


def graph(gid=None, figure=None, height=400, scroll=False):
    """A chart as wide as its box. Height comes from the figure (or callbacks) because a responsive
    Plotly graph takes its height from its box. scroll=True keeps a minimum width on phones."""
    kw = {"id": gid} if gid else {}
    h = figure.layout.height if figure is not None and figure.layout.height else height
    g = dcc.Graph(figure=figure, config=t.GRAPH_CONFIG, responsive=True,
                  className="graph graph--min" if scroll else "graph", style={"height": f"{h}px"}, **kw)
    return html.Div(g, className="scroll-x") if scroll else g


def height_of(fig):
    return {"height": f"{fig.layout.height}px"}


def control(text, component, cls=""):
    return html.Div([html.Label(text, className="control__label"), component],
                    className=f"control {cls}".strip())


def dropdown(cid, value, options=STAT_OPTIONS, **kw):
    return dcc.Dropdown(options, value, id=cid, clearable=False, **kw)


def seg(sid, options, value):
    return dcc.RadioItems(options, value, id=sid, inline=True, className="seg")


def legend(items, cls=""):
    """items: (name, color) or (name, color, key class)."""
    return html.Div([html.Span([html.I(className=f"key {it[2] if len(it) > 2 else ''}".strip(),
                                       style={"background": it[1]}), it[0]]) for it in items],
                    className=f"legend {cls}".strip())


def slider(sid, value):
    return dcc.Slider(0.05, 0.95, 0.05, value=value, id=sid, className="thr",
                      marks={v: f"{v:.1f}" for v in [0.1, 0.3, 0.5, 0.7, 0.9]},
                      tooltip={"always_visible": False, "placement": "bottom"}, updatemode="drag")


def big(value, name, cls=""):
    return html.Div([html.Div(value, className="big__v"), html.Div(name, className="big__k")],
                    className=f"big {cls}".strip())


# --------------------------------------------------------------------------
# Data overview
# --------------------------------------------------------------------------
def timeline_fig():
    """Every career as a line from first to last season, earliest debut at the top."""
    d = df.sort_values(["first_season", "last_season", "name"]).reset_index(drop=True)
    groups = [("Other careers", (d["hof"] == 0) & (d["active"] == 0), t.OAT_DIM, 1.7),
              ("Active", d["active"] == 1, t.OAT, 2.0),
              ("Hall of Fame", d["hof"] == 1, t.PINK_L, 2.8)]
    fig = go.Figure()
    for name, mask, color, width in groups:
        xs, ys, txt = [], [], []
        for i, r in d[mask].iterrows():
            years = list(range(int(r["first_season"]), int(r["last_season"]) + 1))
            xs += years + [years[-1] + 0.85, None]
            ys += [i] * (len(years) + 1) + [None]
            txt += [f"{r['name']}  {years[0]}–{years[-1]}"] * (len(years) + 1) + [None]
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name=name, line=dict(color=color, width=width),
                                 text=txt, hovertemplate="%{text}<extra></extra>"))
    t.base(fig, height=520, legend=False, dark=True)
    fig.update_yaxes(visible=False, autorange="reversed")
    fig.update_xaxes(range=[FIRST - 0.5, LAST + 1.5], dtick=10, showgrid=True, gridcolor=t.OAT_GRID)
    return fig


def decade_fig():
    ct = pd.crosstab(df["debut_era"], df["status"]).reindex(index=ERAS, columns=STATUSES, fill_value=0)
    fig = go.Figure([go.Bar(x=ct.index, y=ct[s], name=s, marker=dict(color=t.STATUS_COLORS[s],
                                                                     line=dict(color=t.PANEL, width=1.5)),
                            hovertemplate="%{x}: %{y} " + s.lower() + "<extra></extra>") for s in STATUSES])
    t.base(fig, height=330)
    fig.update_layout(barmode="stack", bargap=0.28, barcornerradius=0, legend=dict(y=1.02, traceorder="normal"))
    fig.update_xaxes(showgrid=False, tickfont=dict(color=t.INK))
    fig.update_yaxes(title_text="Quarterbacks")
    return fig


WAFFLE = df.assign(o=df["status"].map({s: i for i, s in enumerate(STATUSES)})) \
           .sort_values(["o", "p_hof"], ascending=[True, False])
STATUS_N = df["status"].value_counts().reindex(STATUSES)

TABLE_COLS = ["name", "status", "archetype", "debut_era", "first_season", "last_season", "reg_starts",
              "reg_win_pct", "reg_yds", "reg_td", "reg_int", "reg_pass_rtg", "reg_rush_yds", "po_wins",
              "sb_wins", "pro_bowl", "all_pro_1st", "ap_mvp_1st"]
TABLE_NAMES = {"name": "Name", "status": "Status", "archetype": "Archetype", "debut_era": "Debut",
               "first_season": "From", "last_season": "To", "reg_starts": "Starts", "reg_win_pct": "Win %",
               "reg_yds": "Yards", "reg_td": "TD", "reg_int": "INT", "reg_pass_rtg": "Rating",
               "reg_rush_yds": "Rush yds", "po_wins": "Playoff W", "sb_wins": "SB W", "pro_bowl": "Pro Bowls",
               "all_pro_1st": "All-Pro", "ap_mvp_1st": "MVP"}
table_df = df[TABLE_COLS].copy()
table_df["reg_win_pct"] = table_df["reg_win_pct"].round(3)
table_df["reg_pass_rtg"] = table_df["reg_pass_rtg"].round(1)
table_df = table_df.sort_values("name")
TABLE_STATUS = [{"label": "All", "value": "all"}] + [{"label": s, "value": s} for s in STATUSES]

data_table = dash_table.DataTable(
    id="data-table", data=table_df.to_dict("records"),
    columns=[{"name": TABLE_NAMES[c], "id": c, **({"type": "numeric"} if c not in ("name", "status", "archetype",
                                                                                  "debut_era") else {})}
             for c in TABLE_COLS],
    page_size=15, sort_action="native", filter_action="native",
    filter_options={"placeholder_text": "filter", "case": "insensitive"},
    fixed_columns={"headers": True, "data": 1},
    style_table={"overflowX": "auto", "minWidth": "100%"},
    style_cell={"fontFamily": t.FONT, "fontSize": 14, "padding": "11px 14px", "color": t.INK,
                "backgroundColor": t.PANEL, "border": "none", "borderBottom": f"1px solid {t.GRID}",
                "textAlign": "left", "minWidth": "84px"},
    style_header={"fontWeight": 700, "color": t.INK, "backgroundColor": t.OAT, "borderBottom": f"2px solid {t.BLUE}",
                  "fontSize": 13, "textTransform": "uppercase", "letterSpacing": "0.04em"},
    style_filter={"backgroundColor": t.PANEL, "color": t.INK},
    style_cell_conditional=[{"if": {"column_id": "name"}, "minWidth": "170px", "fontWeight": 600},
                            {"if": {"column_id": "status"}, "minWidth": "170px"},
                            {"if": {"column_id": "archetype"}, "minWidth": "150px"}],
    style_data_conditional=[{"if": {"filter_query": '{status} = "Hall of Fame"', "column_id": "name"},
                             "color": t.PINK_D}],
)

data_page = page("data", [
    html.Div(className="hero__lead", children=[
        big(str(N), "quarterbacks since 1970", "big--huge"),
        html.Div(className="hero__stats", children=[
            big(str(N_HOF), "Hall of Famers", "big--pink"),
            big(str(N_ELIG), "eligible for the vote"),
            big(str(N_TEST), "not yet eligible"),
        ]),
        html.Div(className="hero__stats", children=[
            big(num(df["seasons_played"].median()), "seasons, median career"),
            big(num(df["reg_starts"].median()), "starts, median career"),
            big(num(df["reg_starts"].max()), f"most starts, {df.loc[df['reg_starts'].idxmax(), 'name']}"),
        ]),
        html.P("Debuted 1970 or later, 32+ starts. Data: Pro Football Reference.", className="hero__fine"),
    ]),
    html.Div(className="hero__chart", children=[
        html.Div([html.H1("Every QB 1970 - 2025"),
                  legend([("Hall of Fame", t.PINK_L), ("Active", t.OAT), ("Other", t.OAT_DIM)], "legend--dark")],
                 className="hero__head"),
        graph(figure=timeline_fig()),
    ]),
], [
    row(panel("Status", html.Div([
                html.Div([html.Span(className="sq", style={"background": t.STATUS_COLORS[s]}, title=f"{n} · {s}")
                          for n, s in zip(WAFFLE["name"], WAFFLE["status"])], className="waffle"),
                html.Div([html.Div([html.I(className="key", style={"background": t.STATUS_COLORS[s]}),
                                    html.Span(s), html.B(int(STATUS_N[s]))], className="waffle__row")
                          for s in STATUSES], className="waffle__legend"),
            ]), note="One square per quarterback.", span=4),
        panel("Debuts by decade", graph(figure=decade_fig()), span=4),
        panel("Career leaders", graph("lead", height=330), span=4,
              controls=[dropdown("lead-by", "pro_bowl")])),
    row(panel("All quarterbacks", data_table,
              controls=[dcc.Input(id="tbl-search", type="search", placeholder="Search a quarterback",
                                  debounce=False, className="search"),
                        seg("tbl-status", TABLE_STATUS, "all")])),
])

# --------------------------------------------------------------------------
# EDA & clustering
# --------------------------------------------------------------------------
HOF_E, NON_E = ELIG[ELIG["hof"] == 1], ELIG[ELIG["hof"] == 0]
DUMB_STATS = ["pro_bowl", "all_pro_1st", "ap_mvp_1st", "po_wins", "sb_appearances", "reg_yds", "reg_td",
              "reg_starts", "reg_win_pct", "reg_pass_rtg", "reg_yds_per_att"]
DUMB = pd.DataFrame([{"stat": c, "hof": HOF_E[c].median(), "non": NON_E[c].median()} for c in DUMB_STATS])
DUMB["p_hof"] = [pct_of(c, v) for c, v in zip(DUMB["stat"], DUMB["hof"])]
DUMB["p_non"] = [pct_of(c, v) for c, v in zip(DUMB["stat"], DUMB["non"])]
DUMB = DUMB.assign(gap=DUMB["p_hof"] - DUMB["p_non"]).sort_values("gap", ascending=False).reset_index(drop=True)


def dumbbell_fig():
    d = DUMB.iloc[::-1]
    y = [label(c) for c in d["stat"]]
    fig = go.Figure()
    for (_, r), yy in zip(d.iterrows(), y):
        fig.add_trace(go.Scatter(x=[r["p_non"], r["p_hof"]], y=[yy, yy], mode="lines", hoverinfo="skip",
                                 line=dict(color=t.OAT_DIM, width=4), showlegend=False))
    right = d["p_hof"] >= d["p_non"]
    fig.add_trace(go.Scatter(
        x=d["p_non"], y=y, mode="markers+text", name="Not inducted",
        marker=dict(size=15, color=t.OAT, line=dict(width=0)),
        text=[stat_text(c, v) for c, v in zip(d["stat"], d["non"])],
        textposition=["middle left" if r else "middle right" for r in right], textfont=dict(color=t.OAT_SOFT, size=12),
        customdata=d["non"], hovertemplate="%{y}: median eligible QB not inducted %{text} (%{x:.0f}th pct)<extra></extra>"))
    fig.add_trace(go.Scatter(
        x=d["p_hof"], y=y, mode="markers+text", name="Hall of Famer",
        marker=dict(size=17, color=t.PINK_L, line=dict(width=0)),
        text=[stat_text(c, v) for c, v in zip(d["stat"], d["hof"])],
        textposition=["middle right" if r else "middle left" for r in right], textfont=dict(color=t.PINK_L, size=13),
        hovertemplate="%{y}: median Hall of Famer %{text} (%{x:.0f}th pct)<extra></extra>"))
    t.base(fig, height=470, legend=False, dark=True)
    fig.update_xaxes(range=[-8, 110], tickvals=[0, 25, 50, 75, 100], title_text="Percentile among all 206 careers")
    fig.update_yaxes(showgrid=False, tickfont=dict(color=t.OAT, size=13))
    return fig


def choose_k_fig():
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.1,
                        subplot_titles=("Within-cluster sum of squares", "Average silhouette"))
    for i, (metric, ks) in enumerate([("WCSS", CHOOSE_K), ("silhouette", CHOOSE_K[CHOOSE_K["K"] > 1])], 1):
        fig.add_trace(go.Scatter(
            x=ks["K"], y=ks[metric], mode="lines+markers", line=dict(color=t.TAUPE, width=2),
            marker=dict(size=[14 if k == m.CLUSTER_K else 8 for k in ks["K"]],
                        color=[t.PINK_D if k == m.CLUSTER_K else t.TAUPE for k in ks["K"]],
                        line=dict(width=2, color=t.PANEL)),
            hovertemplate="k = %{x}<br>" + metric + " %{y:.3f}<extra></extra>", showlegend=False,
        ), row=1, col=i)
    t.base(fig, height=360, legend=False)
    fig.update_xaxes(dtick=1, showgrid=False, title_text="k")
    fig.update_layout(margin=dict(t=30))
    for a, ax in zip(fig.layout.annotations, [fig.layout.xaxis, fig.layout.xaxis2]):
        a.update(x=ax.domain[0], xanchor="left", font=dict(size=13, color=t.INK))
    return fig


df["int_pct"] = 100 * df["reg_int"] / df["reg_att"]
df["td_pct"] = 100 * df["reg_td"] / df["reg_att"]
df["sacks_per_g"] = df["sacks"] / df["games_played"]
ERA_STATS = {"reg_pass_rtg": "Passer rating", "reg_cmp_pct": "Completion %", "int_pct": "INT %",
             "td_pct": "TD %", "reg_yds_per_att": "Yds/attempt", "reg_yds_per_g": "Yds/game"}
DRIFT_STATS = {**ERA_STATS, "reg_td_int_ratio": "TD/INT ratio", "rush_yds_per_start": "Rush yds/start",
               "sacks_per_g": "Sacks/game", "reg_win_pct": "Win %"}
ERA_MED = df.groupby("debut_era")[list(DRIFT_STATS)].median().reindex(ERAS)


def era_grid_fig():
    """Every QB by debut decade for six rate stats, with the decade median (EDA/eda_s.ipynb)."""
    titles = [f"{n} ({100 * (ERA_MED[c].iloc[-1] / ERA_MED[c].iloc[0] - 1):+.0f}%)" for c, n in ERA_STATS.items()]
    fig = make_subplots(rows=2, cols=3, subplot_titles=titles, horizontal_spacing=0.07, vertical_spacing=0.17)
    rng = np.random.default_rng(3)
    jit = rng.uniform(-0.28, 0.28, len(df))
    xpos = df["debut_era"].map({e: i for i, e in enumerate(ERAS)}) + jit
    hof = df["hof"] == 1
    for i, (c, n) in enumerate(ERA_STATS.items()):
        r, k = i // 3 + 1, i % 3 + 1
        for mask, color, size, name in [(~hof, t.rgba(t.TAUPE, 0.5), 6, "QB"), (hof, t.PINK_D, 8, "Hall of Fame")]:
            fig.add_trace(go.Scatter(
                x=xpos[mask], y=df.loc[mask, c], mode="markers", name=name, legendgroup=name, showlegend=i == 0,
                marker=dict(size=size, color=color, line=dict(width=0.8, color=t.PANEL)),
                text=df.loc[mask, "name"], customdata=df.loc[mask, "debut_era"],
                hovertemplate="<b>%{text}</b> (%{customdata})<br>" + n + ": %{y:.2f}<extra></extra>"), row=r, col=k)
        fig.add_trace(go.Scatter(
            x=list(range(len(ERAS))), y=ERA_MED[c], mode="lines+markers", name="Decade median",
            legendgroup="med", showlegend=i == 0, line=dict(color=t.BLUE, width=3),
            marker=dict(size=9, color=t.BLUE, line=dict(width=2, color=t.PANEL)), customdata=ERAS,
            hovertemplate="%{customdata} median: %{y:.2f}<extra></extra>"), row=r, col=k)
    t.base(fig, height=520)
    fig.update_layout(margin=dict(t=44), legend=dict(y=1.07))
    fig.update_xaxes(tickvals=list(range(len(ERAS))), ticktext=[e.replace("s", "s") for e in ERAS],
                     showgrid=False, range=[-0.5, len(ERAS) - 0.5], tickfont=dict(size=11))
    for an in fig.layout.annotations:
        an.update(font=dict(size=13, color=t.INK))
    return fig


def drift_fig():
    chg = (100 * (ERA_MED.iloc[-1] / ERA_MED.iloc[0] - 1)).rename(DRIFT_STATS).sort_values()
    fig = go.Figure(go.Bar(
        x=chg.values, y=chg.index, orientation="h",
        marker=dict(color=[t.PINK_D if v < 0 else t.BLUE for v in chg.values]),
        text=[f"{v:+.0f}%" for v in chg.values],
        textposition=["inside" if v < 0 else "outside" for v in chg.values], insidetextanchor="middle",
        textfont=dict(color=[t.PANEL if v < 0 else t.INK for v in chg.values], size=12),
        cliponaxis=False, hovertemplate="%{y}: %{x:+.0f}%<extra></extra>"))
    t.base(fig, height=520, legend=False)
    fig.update_layout(bargap=0.32, margin=dict(r=44, l=8))
    fig.update_xaxes(zeroline=True, zerolinecolor=t.AXIS, zerolinewidth=1.5, ticksuffix="%",
                     range=[chg.min() - 25, chg.max() + 30])
    fig.update_yaxes(showgrid=False, tickfont=dict(color=t.INK))
    return fig


def box_grid_fig():
    """One box per archetype for each standardized clustering stat (the notebook's catplot)."""
    feats = m.CLUSTER_FEATURES
    fig = make_subplots(rows=2, cols=4, subplot_titles=[SHORT[c] for c in feats],
                        shared_yaxes=False, horizontal_spacing=0.05, vertical_spacing=0.14)
    for i, c in enumerate(feats):
        r, k = i // 4 + 1, i % 4 + 1
        for a in ARCHS:
            z = CLUSTER_Z.loc[df["archetype"] == a, c]
            color = t.ARCHETYPE_COLORS[a]
            fig.add_trace(go.Box(
                y=z, name=a, legendgroup=a, showlegend=i == 0, marker=dict(color=color, size=4),
                line=dict(color=color, width=1.5), fillcolor=t.rgba(color, 0.25), boxpoints="outliers",
                text=df.loc[z.index, "name"],
                hovertemplate="%{text}<br>" + a + ": z = %{y:.2f}<extra></extra>"), row=r, col=k)
    t.base(fig, height=470)
    fig.update_layout(boxgap=0.25, margin=dict(t=40), legend=dict(y=1.06))
    fig.update_xaxes(showticklabels=False, showgrid=False)
    fig.update_yaxes(zeroline=True, zerolinecolor=t.AXIS)
    fig.update_yaxes(title_text="z-score", row=1, col=1)
    fig.update_yaxes(title_text="z-score", row=2, col=1)
    for an in fig.layout.annotations:
        an.update(font=dict(size=13, color=t.INK))
    return fig


COUNTS = df["archetype"].value_counts().reindex(ARCHS)
SIL_K = float(CHOOSE_K.loc[CHOOSE_K["K"] == m.CLUSTER_K, "silhouette"].iloc[0])
ARCH_RAW = df.groupby("archetype")[m.CLUSTER_FEATURES].mean().reindex(ARCHS)
HOF_BY_ARCH = ELIG.groupby("archetype")["hof"].agg(["sum", "size"]).reindex(ARCHS).fillna(0).astype(int)


def radar_fig(a):
    vals = [pct_of(c, ARCH_RAW.loc[a, c]) for c in m.CLUSTER_FEATURES]
    theta = [SHORT[c] for c in m.CLUSTER_FEATURES]
    color = t.ARCHETYPE_COLORS[a]
    fig = go.Figure(go.Scatterpolar(
        r=vals + vals[:1], theta=theta + theta[:1], fill="toself", fillcolor=t.rgba(color, 0.22),
        line=dict(color=color, width=2.2), marker=dict(size=5, color=color),
        customdata=[stat_text(c, ARCH_RAW.loc[a, c]) for c in m.CLUSTER_FEATURES] * 2,
        hovertemplate="%{theta}: average %{customdata} (%{r:.0f}th pct)<extra></extra>"))
    t.base(fig, height=270, legend=False)
    fig.update_layout(margin=dict(l=54, r=54, t=24, b=22), polar=dict(
        bgcolor="rgba(0,0,0,0)",
        radialaxis=dict(range=[0, 100], tickvals=[25, 50, 75, 100], showticklabels=False, gridcolor=t.GRID,
                        linecolor="rgba(0,0,0,0)", ticks=""),
        angularaxis=dict(gridcolor=t.GRID, linecolor=t.GRID, tickfont=dict(size=11, color=t.MUTED))))
    return fig


def arch_card(a):
    s = HOF_BY_ARCH.loc[a]
    return html.Section(className="panel span-3 arch", children=[
        html.Div([html.I(className="dot", style={"background": t.ARCHETYPE_COLORS[a]}), html.H2(a)],
                 className="arch__name"),
        html.Div([html.Span(int(COUNTS[a]), className="arch__n"), html.Span("QBs", className="arch__u")],
                 className="arch__count"),
        html.P(f"{s['sum']} of {s['size']} eligible inducted", className="arch__rate"),
        graph(figure=radar_fig(a)),
    ])


def radial_fig():
    """Every quarterback as one bar from the centre, clockwise by debut year like a clock face:
    length = seasons played, colour = archetype, a bead past the tip for Hall of Famers."""
    order = {a: i for i, a in enumerate(ARCHS)}
    d = (df.assign(_o=df["archetype"].map(order))
           .sort_values(["first_season", "_o", "seasons_played"], ascending=[True, True, False]).reset_index(drop=True))
    top_gap = 16                                          # empty slots at twelve o'clock for the ring labels
    n = len(d)
    deg = 360 / (n + top_gap)
    d["theta"] = (np.arange(n) + top_gap / 2 + 0.5) * deg
    hole = 5.0                                            # bars start on a ring, not at a point
    out = hole + 23                                       # longest career ends here

    fig = go.Figure()
    for v in (5, 10, 15, 20):                             # season rings
        fig.add_trace(go.Scatterpolar(r=[hole + v] * 241, theta=np.linspace(0, 360, 241), mode="lines",
                                      line=dict(color="rgba(241,238,219,0.13)", width=1, dash="dot"),
                                      hoverinfo="skip", showlegend=False))
    rim = out + 2.2                                       # a faint bezel with a tick at each decade
    fig.add_trace(go.Scatterpolar(r=[rim] * 241, theta=np.linspace(deg * top_gap / 2, 360 - deg * top_gap / 2, 241),
                                  mode="lines", hoverinfo="skip", showlegend=False,
                                  line=dict(color="rgba(241,238,219,0.30)", width=1)))
    for dec in range(1970, 2030, 10):
        first = d[d["first_season"] >= dec]
        if first.empty:
            continue
        th = float(first["theta"].iloc[0] - deg / 2)
        fig.add_trace(go.Scatterpolar(r=[rim, rim + 1.3], theta=[th, th], mode="lines", hoverinfo="skip",
                                      showlegend=False, line=dict(color=t.OAT_SOFT, width=1.5)))
        fig.add_trace(go.Scatterpolar(r=[rim + 3.6], theta=[th], mode="text", hoverinfo="skip", showlegend=False,
                                      text=[f"<b>{dec}</b>"],
                                      textfont=dict(color=t.OAT, size=16, family=t.DISPLAY_FONT)))
    for a in ARCHS:
        sub = d[d["archetype"] == a]
        fig.add_trace(go.Barpolar(
            r=sub["seasons_played"], theta=sub["theta"], base=hole, width=deg * 0.84, name=a,
            marker=dict(color=t.ARCHETYPE_COLORS_DARK[a], line=dict(width=0)),
            customdata=np.stack([sub["name"], sub["first_season"], sub["last_season"], [a] * len(sub)], axis=-1),
            hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[3]}<br>%{r} seasons, "
                          "%{customdata[1]}–%{customdata[2]}<extra></extra>"))
    hof = d[d["hof"] == 1]
    fig.add_trace(go.Scatterpolar(r=hole + hof["seasons_played"] + 1.0, theta=hof["theta"], mode="markers",
                                  marker=dict(size=6, color=t.OAT, line=dict(width=0)),
                                  hoverinfo="skip", showlegend=False))
    for v in (5, 10, 15, 20):                             # ring values in the gap at the top
        fig.add_trace(go.Scatterpolar(r=[hole + v], theta=[0], mode="text", hoverinfo="skip", showlegend=False,
                                      text=[str(v)], textfont=dict(color=t.OAT_SOFT, size=11.5)))
    fig.add_trace(go.Scatterpolar(r=[out + 0.6], theta=[0], mode="text", hoverinfo="skip", showlegend=False,
                                  text=["SEASONS"], textfont=dict(color=t.OAT_SOFT, size=11, family=t.DISPLAY_FONT)))
    fig.add_annotation(x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False,
                       text=f"<b>{n}</b>", font=dict(color=t.OAT, size=28, family=t.DISPLAY_FONT))
    t.base(fig, height=600, legend=False, dark=True)
    fig.update_layout(
        margin=dict(t=4, b=4, l=4, r=4), hoverlabel=dict(bgcolor=t.OAT, font=dict(color=t.INK)),
        polar=dict(bgcolor="rgba(0,0,0,0)", hole=0, barmode="overlay", domain=dict(x=[0, 1], y=[0, 1]),
                   radialaxis=dict(range=[0, rim + 5], visible=False),
                   angularaxis=dict(visible=False, rotation=90, direction="clockwise")))
    return fig


cluster_hero = html.Section(className="hero hero--clusters", children=[
    html.Div(className="hero__lead", children=[
        html.H1("Quarterback Clustering"),
        html.Div(className="tribes", children=[
            html.Div(className="tribe", children=[
                html.Div([html.I(className="dot", style={"background": t.ARCHETYPE_COLORS_DARK[a]}), a],
                         className="tribe__k"),
                html.Div(int(COUNTS[a]), className="tribe__n",
                         style={"color": t.ARCHETYPE_COLORS_DARK[a]}),
                html.Div(f"{HOF_BY_ARCH.loc[a, 'sum']} of {HOF_BY_ARCH.loc[a, 'size']} eligible inducted",
                         className="tribe__r"),
            ]) for a in ARCHS]),
    ]),
    html.Div(className="hero__chart", children=[
        html.Div([html.H1("Every career, by debut year"),
                  legend([("Hall of Famer", t.OAT, "key--bead")], "legend--dark")], className="hero__head"),
        graph(figure=radial_fig()),
    ]),
])

eda_page = page("eda", [
    html.Div(className="hero__lead", children=[
        html.H1("What separates Hall of Famers?"),
        html.P("Median Hall of Famer against the median eligible QB who was not inducted.", className="hero__sub"),
        html.Div(className="duels", children=[
            html.Div([html.Div(label(r["stat"]), className="duel__k"),
                      html.Div([html.Span(stat_text(r["stat"], r["hof"]), className="duel__a"),
                                html.Span("vs", className="duel__vs"),
                                html.Span(stat_text(r["stat"], r["non"]), className="duel__b")], className="duel__v")],
                     className="duel") for _, r in DUMB.head(3).iterrows()
        ]),
    ]),
    html.Div(className="hero__chart", children=[
        html.Div(legend([("Hall of Famer", t.PINK_L), ("Not inducted", t.OAT)], "legend--dark"), className="hero__head"),
        graph(figure=dumbbell_fig(), scroll=True),
    ]),
], [
    row(panel("QB stats over eras", graph(figure=era_grid_fig(), scroll=True),
              span=8),
        panel("Largest Stat Changes", graph(figure=drift_fig()),
              note="Change in median, 1970s vs. 2020s debuts.", span=4)),
    cluster_hero,
    row(panel("Compare any two stats", graph("ex-scatter", height=520), title_id="ex-scatter-title",
              controls=[control("X", dropdown("ex-x", "reg_starts")),
                        control("Y", dropdown("ex-y", "reg_pass_rtg")),
                        control("Color", dropdown("ex-color", "archetype", GROUP_OPTIONS)),
                        control("Show", seg("ex-show", SHOW_OPTIONS, "all"), "control--auto")])),
    row(panel("Each stat by archetype", graph(figure=box_grid_fig(), scroll=True),
              note="Standardized clustering stats.", span=8),
        panel("WCSS & Silhouette", graph(figure=choose_k_fig()), span=4)),
    row(*[arch_card(a) for a in ARCHS]),
    row(panel("Archetype mix", graph("mix", height=380), span=6,
              controls=[dropdown("mix-by", "debut_era",
                                 [{"label": "By debut era", "value": "debut_era"},
                                  {"label": "By playoff tier", "value": "playoff_tier"},
                                  {"label": "By status", "value": "status"}])]),
        panel("Model Correlation Matrix", html.Div(graph("ex-corr", height=380, scroll=True)), span=6,
              controls=[dropdown("ex-corr-cols", CORR_DEFAULT, multi=True, className="dd-wide")])),
])

# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
_rng = np.random.default_rng(7)
TRAIN = TRAIN.assign(jit=_rng.uniform(-1, 1, len(TRAIN)))
OV_TEST = TEST[((TEST["y"] == 1) | (TEST["p"] >= 0.01)) & (TEST["name"] != "Brock Purdy")]


def strip_fig(threshold):
    fig = go.Figure()
    for y, name, color, size in [(0, "Not inducted", t.OAT_SOFT, 9), (1, "Hall of Fame", t.PINK_L, 14)]:
        s = TRAIN[TRAIN["y"] == y]
        fig.add_trace(go.Scatter(
            x=s["p"], y=s["jit"], mode="markers", name=name,
            marker=dict(size=size, color=color, line=dict(width=1.2, color=t.BLUE)),
            text=s["name"], customdata=[pct(p) for p in s["p"]],
            hovertemplate="<b>%{text}</b><br>P(HOF) %{customdata}<extra></extra>"))
    fig.add_vline(x=threshold, line=dict(color=t.OAT, dash="dash", width=1.4))
    fig.add_annotation(x=threshold, y=1.0, yref="paper", yanchor="bottom", xanchor="left", xshift=6,
                       text=f"threshold {threshold:.2f}", showarrow=False, font=dict(color=t.OAT, size=12))
    t.base(fig, height=390, legend=False, dark=True)
    fig.update_layout(margin=dict(t=24))
    fig.update_xaxes(range=[-0.04, 1.04], tickformat=".0%", title_text="Cross-validated probability of induction")
    fig.update_yaxes(visible=False, range=[-1.7, 1.7])
    return fig


def cm_fig(y, pred, row_names):
    cm = confusion_matrix(y, pred, labels=[0, 1])
    share = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig = go.Figure(go.Heatmap(
        z=share, zmin=0, zmax=1, x=["Predicted no", "Predicted yes"], y=row_names,
        colorscale=t.SEQUENTIAL, showscale=False, text=cm, texttemplate="%{text}",
        textfont=dict(size=34, family=t.DISPLAY_FONT), xgap=5, ygap=5,
        hovertemplate="%{y}, %{x}<br>%{text} quarterbacks (%{z:.0%} of the row)<extra></extra>",
    ))
    t.base(fig, height=330, legend=False)
    fig.update_yaxes(autorange="reversed", showgrid=False, tickfont=dict(color=t.INK))
    fig.update_xaxes(showgrid=False, side="bottom", tickfont=dict(color=t.INK))
    return fig


def next_fig():
    d = OV_TEST.sort_values("p")
    fig = go.Figure(go.Bar(
        x=np.maximum(d["p"], 0.004), y=d["name"], orientation="h",
        marker=dict(color=[t.PINK_D if v == 1 else t.TAUPE for v in d["y"]]),
        text=[pct(p) for p in d["p"]], textposition="outside", textfont=dict(color=t.MUTED, size=12),
        cliponaxis=False, hovertemplate="<b>%{y}</b><br>P(HOF) %{text}<extra></extra>"))
    t.base(fig, height=max(320, 26 * len(d) + 70), legend=False)
    fig.update_layout(bargap=0.3, margin=dict(r=56))
    fig.update_xaxes(range=[0, 1], tickformat=".0%")
    fig.update_yaxes(showgrid=False, tickfont=dict(color=t.INK))
    return fig


_tp_test = int(((TEST["p"] >= THRESH_TEST) & (TEST["y"] == 1)).sum())
_fp_test = int(((TEST["p"] >= THRESH_TEST) & (TEST["y"] == 0)).sum())

model_page = page("model", [
    html.Div(className="hero__lead", children=[
        big(f"{AUC:.3f}", "ROC AUC, 5-fold cross-validation", "big--huge"),
        html.Div(className="hero__slider", children=[html.Label("Threshold", className="hero__label"),
                                                     slider("cv-thr", THRESH_CV)]),
        html.Div(id="cv-metrics", className="hero__stats hero__stats--3"),
        html.P(f"Ridge logistic regression, {len(m.LOGIT_FEATURES)} stats, trained on {len(TRAIN)} of the "
               f"{N_ELIG} eligible QBs ({len(HELD)} held out). Baseline accuracy {L['base_accuracy']:.3f}.",
               className="hero__fine"),
    ]),
    html.Div(className="hero__chart", children=[
        html.Div([html.H1(f"{len(TRAIN)} training QBs, scored"),
                  legend([("Hall of Fame", t.PINK_L), ("Not inducted", t.OAT_SOFT)], "legend--dark")],
                 className="hero__head"),
        graph("cv-strip", height=390),
    ]),
], [
    row(panel("Confusion matrix", graph("cv-cm", height=330), span=6),
        panel("Biggest misses", html.Div(id="cv-disagree", className="misses"), span=6)),
    row(panel("What the model weighs", graph("coef", height=420), note="Log-odds per standard deviation.", span=7,
              controls=[dropdown("coef-n", 15, [{"label": f"Top {n}", "value": n} for n in (10, 15, 25)])]),
        panel("Next in line", html.Div([legend([("On our list", t.PINK_D), ("Not on our list", t.TAUPE)]),
                                        graph(figure=next_fig())]),
              note=f"Not yet eligible. At {THRESH_TEST}: {_tp_test} of {int(TEST['y'].sum())} on our list, "
                   f"{_fp_test} others.", span=5)),
])

# --------------------------------------------------------------------------
# Player lookup and the what-if tool
# --------------------------------------------------------------------------
QB0 = df.fillna(0)
HOF_MEDIAN = df[df["hof"] == 1][LOOKUP_STATS].median()
HOF_MEDIAN_PCT = {c: pct_of(c, HOF_MEDIAN[c]) for c in LOOKUP_STATS}
PCT_RANK = df[LOOKUP_STATS].rank(pct=True) * 100
Z = CLUSTER_Z.to_numpy()

SIM_GROUPS = [
    ("Career", [("seasons_played", "Seasons"), ("games_played", "Games"), ("reg_starts", "Starts"),
                ("reg_wins", "Wins"), ("reg_losses", "Losses")]),
    ("Passing", [("reg_att", "Attempts"), ("reg_cmp", "Completions"), ("reg_yds", "Yards"),
                 ("reg_td", "TDs"), ("reg_int", "INTs")]),
    ("Rushing & sacks", [("reg_rush_yds", "Rush yards"), ("reg_rush_td", "Rush TDs"), ("sacks", "Sacks"),
                         ("fumbles", "Fumbles"), ("po_rush_yds", "Playoff rush yds"), ("po_rush_td", "Playoff rush TDs")]),
    ("Playoffs", [("po_wins", "Wins"), ("po_losses", "Losses"), ("po_att", "Attempts"), ("po_cmp", "Completions"),
                  ("po_yds", "Yards"), ("po_td", "TDs"), ("po_int", "INTs"), ("sb_appearances", "Super Bowls"),
                  ("sb_wins", "Super Bowl wins")]),
    ("Honors", [("pro_bowl", "Pro Bowls"), ("all_pro_1st", "All-Pro 1st"), ("all_pro_2nd", "All-Pro 2nd"),
                ("ap_mvp_1st", "MVP"), ("ap_mvp_2nd", "MVP 2nd"), ("ap_mvp_3rd", "MVP 3rd"), ("ap_opoy", "OPOY"),
                ("sb_mvp", "Super Bowl MVP")]),
]
SIM_KEYS = [k for _, fields in SIM_GROUPS for k, _ in fields]


def games_of(r, pre):
    """Games behind a player's per-game stats. The data divides by games appeared in, which is not
    stored (a backup can play a playoff game without a decision), so recover it from a total and its
    per-game rate."""
    for s in ("yds", "td", "int", "rush_yds", "rush_td"):
        if r[f"{pre}_{s}_per_g"] != 0:
            return float(r[f"{pre}_{s}"] / r[f"{pre}_{s}_per_g"])
    return None


def decisions(r, pre):
    return float(r["games_played"] if pre == "reg" else r["po_wins"] + r["po_losses"])


# games appeared in per game played (regular season) or per playoff decision, for typed-in totals
RATIO = {pre: float(np.nanmedian([(games_of(r, pre) or np.nan) / decisions(r, pre)
                                  for _, r in QB0.iterrows() if decisions(r, pre) > 0]))
         for pre in ("reg", "po")}


def per_game_den(pre, f, base):
    """The games to divide typed-in totals by: the player's own count, scaled when the games change."""
    g, g0, den = (f["games_played"] if pre == "reg" else f["po_wins"] + f["po_losses"],
                  base[f"{pre}_g0"], base[f"{pre}_den"])
    if den is None:
        den = g * RATIO[pre]
    elif g0 > 0:
        den = den * g / g0
    else:
        den = den + g * RATIO[pre]
    if den == 0 and any(f[f"{pre}_{s}"] for s in ("yds", "td", "int", "rush_yds", "rush_td")):
        den = 1.0
    return den


def rating(cmp_, att, yds, td, it):
    if att <= 0:
        return 0.0
    clip = lambda x: min(max(x, 0.0), 2.375)
    return (clip((cmp_ / att - 0.3) * 5) + clip((yds / att - 3) * 0.25) + clip(td / att * 20)
            + clip(2.375 - it / att * 25)) / 6 * 100


def sim_features(raw, base):
    """Typed-in totals -> the model's features, with rate stats recomputed the way the dataset does."""
    f = {k: float(raw.get(k) or 0) for k in SIM_KEYS}
    f["reg_ties"] = base["reg_ties"]
    w, l_, ties = f["reg_wins"], f["reg_losses"], f["reg_ties"]
    f["reg_win_pct"] = (w + 0.5 * ties) / (w + l_ + ties) if w + l_ + ties else 0.0
    po_games = f["po_wins"] + f["po_losses"]
    f["po_win_pct"] = f["po_wins"] / po_games if po_games else 0.0
    for pre in ("reg", "po"):
        games = per_game_den(pre, f, base)
        att, cmp_, yds, td, it = (f[f"{pre}_{s}"] for s in ("att", "cmp", "yds", "td", "int"))
        f[f"{pre}_cmp_pct"] = 100 * cmp_ / att if att else 0.0
        f[f"{pre}_yds_per_att"] = yds / att if att else 0.0
        f[f"{pre}_td_int_ratio"] = td / it if it else td
        f[f"{pre}_pass_rtg"] = rating(cmp_, att, yds, td, it)
        for s in ("td", "int", "yds", "rush_yds", "rush_td"):
            f[f"{pre}_{s}_per_g"] = f[f"{pre}_{s}"] / games if games else 0.0
    seasons = f["seasons_played"]
    for k in ("sb_wins", "sb_appearances", "ap_mvp_1st", "ap_mvp_2nd", "ap_mvp_3rd", "all_pro_1st", "all_pro_2nd",
              "ap_opoy", "pro_bowl", "sb_mvp"):
        f[f"{k}_per_season"] = f[k] / seasons if seasons else 0.0
    return pd.DataFrame([{k: f[k] for k in m.LOGIT_FEATURES}])


def sim_base(name=None):
    """Starting values for the tool: a player's own totals, or the median eligible QB."""
    if name is None:
        raw = {k: float(round(ELIG[k].fillna(0).median())) for k in SIM_KEYS}
        base = {"reg_ties": 0.0, "reg_den": None, "po_den": None, "reg_g0": 0.0, "po_g0": 0.0,
                "label": "the median eligible QB"}
    else:
        r = QB0[QB0["name"] == name].iloc[0]
        raw = {k: float(r[k]) for k in SIM_KEYS}
        base = {"reg_ties": float(r["reg_ties"]), "label": name,
                **{f"{pre}_den": games_of(r, pre) for pre in ("reg", "po")},
                **{f"{pre}_g0": decisions(r, pre) for pre in ("reg", "po")}}
    base["p0"] = float(MODEL.predict_proba(sim_features(raw, base))[0, 1])
    return raw, base


def sim_group(name, fields):
    return html.Div(className="sim__group", children=[html.H3(name)] + [
        html.Label([html.Span(lbl), dcc.Input(id=f"sim-{k}", type="number", min=0, step=1 if k != "ap_mvp_1st" else 1,
                                              debounce=False, className="sim__input")], className="sim__field")
        for k, lbl in fields])


lookup_page = page("lookup", [
    html.Div(className="hero__lead", children=[
        dcc.Dropdown(sorted(df["name"]), None, id="lk-player", clearable=False, searchable=True,
                     className="dd-hero", placeholder="Search a quarterback"),
        html.Div(id="lk-head", className="player"),
    ]),
    html.Div(id="lk-ring", className="hero__ring"),
], [
    row(panel("Against the field", html.Div(id="lk-bars", className="bars"), note="Percentile among all 206 QBs.",
              controls=legend([("Percentile", t.BLUE, "key--bar"), ("Median Hall of Famer", t.PINK_D, "key--tick")]),
              span=7),
        panel("Most similar careers", html.Div(id="lk-similar", className="similar"),
              note="Nearest on the 8 clustering stats.", span=5)),
    row(panel("Try your own numbers", html.Div(className="sim", children=[
        html.Div(className="sim__result", children=[
            html.Div([html.Div("Model probability", className="sim__k"), html.Div(id="sim-p", className="sim__p")],
                     className="sim__score"),
            html.Div(id="sim-delta", className="sim__delta"),
            html.Div(className="sim__actions", children=[
                html.Button("Reset to player", id="sim-reset", className="btn"),
                html.Button("Start from median QB", id="sim-median", className="btn btn--ghost"),
            ]),
        ]),
        html.Div([sim_group(n, f) for n, f in SIM_GROUPS], className="sim__groups"),
    ]))),
    dcc.Store(id="sim-base"),
])

header = html.Header(className="topbar", children=html.Div(className="wrap topbar__row", children=[
    dcc.Link([html.Span("QB", className="brand__mark", **{"aria-hidden": "true"}),
              html.Span("Hall of Fame Predictor", className="brand__name")], href="/", className="brand",
             title=SITE_TITLE),
    html.Nav(className="tabs", **{"aria-label": "Pages"}, children=[
        dcc.Link(name, href=path, id=f"tab-{pid}", className="tab is-active" if pid == "data" else "tab")
        for pid, path, name in PAGES]),
]))

footer = html.Footer(className="footer", children=html.Div(className="wrap footer__inner", children=[
    html.Span([html.A("Pro Football Reference", href="https://www.pro-football-reference.com/"), " · ",
               html.A("GitHub", href="https://github.com/jisungl/HOF-Predictor")]),
]))

# --------------------------------------------------------------------------
# App
# --------------------------------------------------------------------------
app = Dash(__name__, title=SITE_TITLE, update_title=None)
server = app.server  # for gunicorn: gunicorn app:server

app.index_string = """<!DOCTYPE html>
<html lang="en">
<head>
{%metas%}
<meta name="description" content="Every NFL quarterback career since 1970, K-means archetypes and a logistic regression that estimates each player's chance of making the Pro Football Hall of Fame.">
<meta name="theme-color" content="#005DAC">
<title>{%title%}</title>
<link rel="icon" href="/assets/favicon.svg" type="image/svg+xml">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Archivo:wght@400;500;600;700&family=Big+Shoulders+Display:wght@700;800;900&display=swap">
{%css%}
</head>
<body>
{%app_entry%}
<footer>{%config%}{%scripts%}{%renderer%}</footer>
</body>
</html>"""

app.layout = html.Div([
    dcc.Location(id="url"),
    html.A("Skip to content", href="#main", className="skip"),
    header,
    html.Main(id="main", children=[data_page, eda_page, model_page, lookup_page]),
    footer,
])

# Tabs: show the page for the current path, mark its tab, scroll to the top and let Plotly re-measure
# the charts that were hidden. Runs in the browser, so switching tabs needs no server round trip.
app.clientside_callback(
    """
    function(path) {
        const pages = %s, names = %s, site = %s;
        const clean = (path || "/").replace(/\\/+$/, "") || "/";
        let i = pages.indexOf(clean);
        if (i < 0) i = 0;
        if (window.__hofPage !== undefined && window.__hofPage !== i) window.scrollTo(0, 0);
        window.__hofPage = i;
        document.title = i === 0 ? site : names[i] + " · " + site;
        setTimeout(() => window.dispatchEvent(new Event("resize")), 30);
        return pages.map((_, k) => k === i ? "page" : "page is-hidden")
            .concat(pages.map((_, k) => k === i ? "tab is-active" : "tab"));
    }
    """ % (json.dumps([p for _, p, _ in PAGES]), json.dumps([n for _, _, n in PAGES]), json.dumps(SITE_TITLE)),
    [Output(f"page-{pid}", "className") for pid, _, _ in PAGES]
    + [Output(f"tab-{pid}", "className") for pid, _, _ in PAGES],
    Input("url", "pathname"),
)


# --------------------------------------------------------------------------
# Callbacks: data overview
# --------------------------------------------------------------------------
@app.callback(Output("lead", "figure"), Input("lead-by", "value"))
def update_leaders(stat):
    d = df.dropna(subset=[stat]).nlargest(10, stat).sort_values(stat)
    fig = go.Figure(go.Bar(
        x=d[stat], y=d["name"], orientation="h", marker=dict(color=[t.STATUS_COLORS[s] for s in d["status"]]),
        text=[stat_text(stat, v) for v in d[stat]], textposition="outside", textfont=dict(color=t.INK),
        cliponaxis=False, customdata=d["status"],
        hovertemplate="<b>%{y}</b><br>" + f"{label(stat)}: " + "%{x:,.4~g}<br>%{customdata}<extra></extra>"))
    t.base(fig, height=330, legend=False)
    fig.update_layout(bargap=0.3, margin=dict(r=44))
    fig.update_xaxes(showticklabels=False, showgrid=False)
    fig.update_yaxes(showgrid=False, tickfont=dict(color=t.INK))
    return fig


@app.callback(Output("data-table", "data"), Input("tbl-search", "value"), Input("tbl-status", "value"))
def update_table(q, status):
    d = table_df
    if status and status != "all":
        d = d[d["status"] == status]
    if q:
        d = d[d["name"].str.contains(q.strip(), case=False, regex=False)]
    return d.to_dict("records")


# --------------------------------------------------------------------------
# Callbacks: EDA
# --------------------------------------------------------------------------
def subset(show):
    if show == "eligible":
        return df[df["hof_eligible"] == 1]
    if show == "test":
        return df[df["hof_eligible"] == 0]
    return df


@app.callback(Output("ex-scatter", "figure"), Output("ex-scatter-title", "children"),
              Input("ex-x", "value"), Input("ex-y", "value"), Input("ex-color", "value"), Input("ex-show", "value"))
def update_scatter(x, y, color, show):
    d = subset(show)
    cmap = COLOR_MAPS[color]
    fig = go.Figure()
    for g in ORDERS[color]:
        s = d[d[color] == g]
        if s.empty:
            continue
        fig.add_trace(go.Scatter(
            x=s[x], y=s[y], mode="markers", name=g,
            marker=dict(size=10, color=cmap[g], opacity=0.92, line=dict(width=1.2, color=t.PANEL)),
            customdata=np.stack([s["name"], s["archetype"], s["status"], s["first_season"], s["last_season"]],
                                axis=-1),
            hovertemplate="<b>%{customdata[0]}</b> (%{customdata[3]}–%{customdata[4]})<br>"
                          f"{label(x)}: %{{x:,.4~g}}<br>{label(y)}: %{{y:,.4~g}}<br>"
                          "%{customdata[1]} · %{customdata[2]}<extra></extra>"))
    h = d[d["hof"] == 1]
    fig.add_trace(go.Scatter(x=h[x], y=h[y], mode="markers", name="Hall of Fame", hoverinfo="skip",
                             marker=dict(symbol="circle-open", size=19, color=t.INK, line=dict(width=1.5))))
    t.base(fig, height=520)
    fig.update_xaxes(title_text=label(x))
    fig.update_yaxes(title_text=label(y))
    fig.update_layout(legend=dict(y=1.02))
    return fig, f"{label(y)} vs. {prose(x)}"


@app.callback(Output("mix", "figure"), Input("mix-by", "value"))
def update_mix(by):
    ct = pd.crosstab(df[by], df["archetype"], normalize="index").reindex(index=ORDERS[by], columns=ARCHS).fillna(0)
    n = df[by].value_counts().reindex(ORDERS[by]).fillna(0).astype(int)
    ticks = [f"{g}<br>n={k}" for g, k in zip(ct.index, n)]
    fig = go.Figure([go.Bar(x=ticks, y=ct[a], name=a, customdata=n,
                            marker=dict(color=t.ARCHETYPE_COLORS[a]),
                            text=[f"{v:.0%}" if v > 0 else "" for v in ct[a]], textposition="outside",
                            textfont=dict(color=t.MUTED, size=10.5), cliponaxis=False,
                            hovertemplate=f"{a}: " + "%{y:.0%} of %{customdata}<extra></extra>")
                     for a in ARCHS])
    t.base(fig, height=380)
    fig.update_layout(barmode="group", bargap=0.2, bargroupgap=0.08, legend=dict(y=1.02, traceorder="normal"))
    fig.update_yaxes(tickformat=".0%", range=[0, min(1, ct.values.max() * 1.18)], rangemode="tozero")
    fig.update_xaxes(showgrid=False, tickfont=dict(color=t.INK))
    return fig


@app.callback(Output("ex-corr", "figure"), Output("ex-corr", "style"), Input("ex-corr-cols", "value"))
def update_corr(cols):
    cols = [c for c in (cols or []) if c in df.columns]
    if len(cols) < 2:
        fig = t.empty("Choose at least two statistics.", height=320)
        return fig, height_of(fig)
    corr = df[cols + ["hof"]].corr()
    labels = [label(c) for c in cols] + ["Hall of Fame"]
    n = len(labels)
    fig = go.Figure(go.Heatmap(
        z=corr.values, x=labels, y=labels, zmin=-1, zmax=1, colorscale=t.DIVERGING,
        text=corr.round(2).values, texttemplate="%{text}" if n <= 12 else "", textfont=dict(size=11),
        xgap=3, ygap=3, hovertemplate="%{y} × %{x}<br>r = %{z:.2f}<extra></extra>",
        colorbar=dict(thickness=10, outlinewidth=0, len=0.8)))
    t.base(fig, height=max(380, 30 * n + 120), legend=False)
    fig.update_yaxes(autorange="reversed", showgrid=False, tickfont=dict(color=t.INK, size=12))
    fig.update_xaxes(showgrid=False, tickangle=-40, tickfont=dict(color=t.INK, size=12))
    return fig, height_of(fig)


# --------------------------------------------------------------------------
# Callbacks: model
# --------------------------------------------------------------------------
@app.callback(Output("cv-metrics", "children"), Output("cv-strip", "figure"), Output("cv-cm", "figure"),
              Output("cv-disagree", "children"), Input("cv-thr", "value"))
def update_cv(threshold):
    y, p = TRAIN["y"].to_numpy(), TRAIN["p"].to_numpy()
    pred = (p >= threshold).astype(int)
    metrics = [big(f"{accuracy_score(y, pred):.3f}", "accuracy"),
               big(f"{precision_score(y, pred, zero_division=0):.3f}", "precision"),
               big(f"{recall_score(y, pred, zero_division=0):.3f}", "recall")]

    snubs = OOS[OOS["y"] == 0].sort_values("p", ascending=False).head(3)
    misses = OOS[OOS["y"] == 1].sort_values("p").head(3)
    rows = lambda d, cls: html.Div([html.Div([html.Span(r["name"]), html.B(pct(r["p"]))], className=f"miss {cls}")
                                    for _, r in d.iterrows()])
    disagree = [html.H3("Scored high, not inducted"), rows(snubs, "miss--snub"),
                html.H3("Hall of Famers scored low"), rows(misses, "miss--hof")]
    return metrics, strip_fig(threshold), cm_fig(y, pred, ["Not inducted", "Inducted"]), disagree


@app.callback(Output("coef", "figure"), Output("coef", "style"), Input("coef-n", "value"))
def update_coef(n):
    c = COEFS.head(n).iloc[::-1]
    fig = go.Figure(go.Bar(
        x=c.values, y=[label(f) for f in c.index], orientation="h",
        marker=dict(color=[t.PINK_D if v >= 0 else t.BLUE for v in c.values]),
        hovertemplate="%{y}<br>coefficient %{x:+.3f}<extra></extra>"))
    t.base(fig, height=max(320, 26 * n + 60), legend=False)
    fig.update_layout(bargap=0.3)
    fig.update_xaxes(zeroline=True, zerolinecolor=t.AXIS, zerolinewidth=1.5)
    fig.update_yaxes(showgrid=False, tickfont=dict(color=t.INK))
    return fig, height_of(fig)


# --------------------------------------------------------------------------
# Callbacks: lookup
# --------------------------------------------------------------------------
@app.callback(Output("lk-head", "children"), Output("lk-ring", "children"), Output("lk-bars", "children"),
              Output("lk-similar", "children"), Input("lk-player", "value"))
def update_lookup(name):
    if not name:   # nothing picked yet: an empty ring and empty panels
        ring = html.Div(className="ring ring--empty", style={"background": t.rgba("#F1EEDB", 0.14)},
                        children=html.Div(className="ring__in"))
        hint = lambda text: html.P(text, className="empty-hint")
        head = [html.H1("Pick a quarterback", className="player__name player__name--empty")]
        return head, ring, hint("Select a quarterback above."), hint("Select a quarterback above.")
    idx = df.index[df["name"] == name][0]
    r = df.loc[idx]
    eligible = r["hof_eligible"] == 1
    status = r["status"] if eligible else (
        "Not yet eligible · on our list" if name in m.EST_HOF else "Not yet eligible")
    head = [
        html.H1(r["name"], className="player__name"),
        html.Div(className="player__chips", children=[
            html.Span(status, className="chip chip--hof" if r["hof"] == 1 else "chip"),
            html.Span([html.I(className="dot", style={"background": t.ARCHETYPE_COLORS[r["archetype"]]}),
                       r["archetype"]], className="chip"),
            html.Span(f"{int(r['first_season'])}–{int(r['last_season'])}", className="chip"),
        ]),
    ]
    p = float(r["p_hof"])
    ring = html.Div(className="ring", style={"background": f"conic-gradient({t.PINK_L} 0deg {p * 360:.1f}deg, "
                                                           f"{t.rgba('#F1EEDB', 0.14)} {p * 360:.1f}deg 360deg)"},
                    children=html.Div(className="ring__in", children=[
                        html.Div(pct(p), className="ring__v"),
                        html.Div("chance of induction", className="ring__k"),
                        html.Div({"cv": "cross-validated", "held": "held-out test set"}.get(
                            L["source"][idx], "model fit on training QBs"), className="ring__s"),
                    ]))

    bars = []
    for c in LOOKUP_STATS:
        q = float(PCT_RANK.loc[idx, c])
        bars.append(html.Div(className="bar", children=[
            html.Span(label(c), className="bar__k"),
            html.Span(stat_text(c, r[c]), className="bar__v"),
            html.Div(className="bar__track", children=[
                html.Div(className="bar__fill", style={"width": f"{q:.1f}%"}),
                html.Div(className="bar__mark", style={"left": f"{HOF_MEDIAN_PCT[c]:.1f}%"},
                         title=f"Median Hall of Famer: {stat_text(c, HOF_MEDIAN[c])}"),
            ]),
            html.Span(ordinal(int(round(q))), className="bar__p"),
        ]))

    dist = np.linalg.norm(Z - Z[df.index.get_loc(idx)], axis=1)
    near = df.iloc[np.argsort(dist)[1:6]]
    similar = [html.Div(className="sim-row", children=[
        html.I(className="dot", style={"background": t.ARCHETYPE_COLORS[s["archetype"]]}),
        html.Span(s["name"], className="sim-row__name"),
        html.Span(s["status"], className="sim-row__status"),
        html.B(pct(s["p_hof"]), className="sim-row__p"),
    ]) for _, s in near.iterrows()]
    return head, ring, bars, similar


@app.callback([Output(f"sim-{k}", "value") for k in SIM_KEYS] + [Output("sim-base", "data")],
              Input("lk-player", "value"), Input("sim-reset", "n_clicks"), Input("sim-median", "n_clicks"))
def fill_sim(name, _reset, _median):
    if not name and ctx.triggered_id != "sim-median":
        return [None] * len(SIM_KEYS) + [None]
    raw, base = sim_base(None if ctx.triggered_id == "sim-median" else name)
    return [int(raw[k]) if float(raw[k]).is_integer() else raw[k] for k in SIM_KEYS] + [base]


@app.callback(Output("sim-p", "children"), Output("sim-delta", "children"),
              [Input(f"sim-{k}", "value") for k in SIM_KEYS] + [Input("sim-base", "data")])
def score_sim(*values):
    *vals, base = values
    if not base:
        return "–", ""
    p = float(MODEL.predict_proba(sim_features(dict(zip(SIM_KEYS, vals)), base))[0, 1])
    d = (p - base["p0"]) * 100
    if abs(d) < 0.05:
        delta = f"Same as {base['label']}'s own numbers"
    else:
        delta = [html.B(f"{'+' if d > 0 else '−'}{abs(d):.1f} pts", className="up" if d > 0 else "down"),
                 f" vs. {base['label']} ({pct(base['p0'])})"]
    return pct(p), delta


if __name__ == "__main__":
    # DASH_DEBUG=0 hides Dash's dev-tools badge; PORT changes the port
    app.run(debug=True, dev_tools_ui=os.environ.get("DASH_DEBUG", "1") != "0",
            port=int(os.environ.get("PORT", "8050")))
