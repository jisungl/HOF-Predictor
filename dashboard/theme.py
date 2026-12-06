"""
Colors and the shared Plotly look for the dashboard.

Brand colors (Pantone, screen approximations): P 3-9 C oat #F1EEDB for the page, P 104-8 C blue #005DAC
for structure and the feature blocks, P 73-7 C pink #EE478C for the Hall of Fame. Charts sit either on the
cream panels (light) or on the blue feature blocks (dark), and each surface has its own pink so the
marks keep enough contrast: #E0367E on cream, #FF93C1 on blue.

The archetype set (pink, blue, ochre, sky) passes the dataviz palette validator on the cream panel
(all pairs, colour-blind simulation included); the sky blue sits under 3:1 against cream, so every chart
that uses it also has a legend and hover labels.
"""
import plotly.graph_objects as go

# ---- surfaces and ink (mirrors assets/style.css)
OAT = "#F1EEDB"
PANEL = "#FBF9F0"
BLUE = "#005DAC"
BLUE_DEEP = "#003F7A"
PINK = "#EE478C"
INK = "#14233D"
MUTED = "#5E6472"
GRID = "#E8E4D2"
AXIS = "#CFC9B2"
OAT_SOFT = "rgba(241,238,219,0.72)"
OAT_DIM = "rgba(241,238,219,0.34)"
OAT_GRID = "rgba(241,238,219,0.14)"
FONT = "Archivo, Segoe UI, system-ui, sans-serif"
DISPLAY_FONT = "Big Shoulders Display, Archivo, Segoe UI, sans-serif"

# ---- data colors
PINK_D = "#E0367E"      # Hall of Fame on cream
PINK_L = "#FF93C1"      # Hall of Fame on blue
TAUPE = "#A59D86"       # neutral group: eligible, not inducted
SKY = "#3E9FD8"
OCHRE = "#B87800"

ARCHETYPE_COLORS = {"Elite": PINK_D, "Starter": BLUE, "Dual threat": OCHRE, "Short-term starter": SKY}
# the same archetypes on the blue feature blocks (each >= 3:1 on blue; lines are also labeled by name)
ARCHETYPE_COLORS_DARK = {"Elite": PINK_L, "Starter": OAT, "Dual threat": "#F2B84B", "Short-term starter": "#7FCBF5"}
STATUS_COLORS = {"Hall of Fame": PINK_D, "Eligible, not inducted": TAUPE, "Not yet eligible": BLUE}
ERA_RAMP = ["#A9C9EA", "#7AAADD", "#4C8BCB", "#2470B8", BLUE, BLUE_DEEP]
TIER_COLORS = {"No playoffs": "#F6BFD5", "Made playoffs": "#EE8DB5", "Won playoff game": PINK_D,
               "Won Super Bowl": "#A3195A"}
# blue (low / negative) -> cream -> pink (high / positive)
DIVERGING = [[0.0, BLUE], [0.5, "#F6F3E6"], [1.0, PINK_D]]
# counts and shares: cream -> deep blue
SEQUENTIAL = [[0.0, "#F4F1E2"], [0.5, "#6FA0D3"], [1.0, BLUE_DEEP]]

GRAPH_CONFIG = {"displayModeBar": False}


def rgba(hex_color: str, alpha: float) -> str:
    """'#E0367E', 0.2 -> 'rgba(224,54,126,0.2)'"""
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def base(fig: go.Figure, height: int = 400, legend: bool = True, dark: bool = False) -> go.Figure:
    """The shared chart look. dark=True for charts on the blue feature blocks."""
    text, ink, grid = (OAT_SOFT, OAT, OAT_GRID) if dark else (MUTED, INK, GRID)
    fig.update_layout(
        height=height,
        template="none",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, color=text, size=13),
        margin=dict(l=8, r=8, t=8, b=8),
        showlegend=legend,
        legend=dict(
            orientation="h", x=0, xanchor="left", y=1.0, yanchor="bottom",
            font=dict(color=ink, size=13), bgcolor="rgba(0,0,0,0)", itemsizing="constant", title_text="",
        ),
        hoverlabel=dict(bgcolor=OAT if dark else "#FFFFFF", bordercolor=AXIS,
                        font=dict(family=FONT, color=INK, size=13)),
        hovermode="closest",
        barcornerradius=4,
    )
    axis = dict(
        gridcolor=grid, gridwidth=1, zeroline=False, showline=False, ticks="",
        tickfont=dict(color=text, size=12.5), title=dict(font=dict(color=text, size=13), standoff=12),
        automargin=True,
    )
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis, ticklabelstandoff=8)
    return fig


def empty(message: str, height: int = 400) -> go.Figure:
    fig = base(go.Figure(), height=height, legend=False)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    fig.add_annotation(text=message, x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False,
                       font=dict(color=MUTED, size=14))
    return fig
