"""Charts of the Insights page (Plotly, dark theme)."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

BLUE, GREY, INK, MUTED, LINE = "#3987E5", "#5C5C5C", "#EDEDED", "#8A8A8A", "#262626"


def _style(fig, height: int, title: str):
    fig.update_layout(title=dict(text=title, font=dict(size=15, color=INK), x=0), height=height, showlegend=False,
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", bargap=0.35,
                      font=dict(family="Inter, sans-serif", color=MUTED, size=12), margin=dict(l=0, r=30, t=44, b=8),
                      hoverlabel=dict(bgcolor="#1C1C1C", bordercolor="#333333", font=dict(color=INK)))
    fig.update_xaxes(gridcolor=LINE, zeroline=False)
    fig.update_yaxes(gridcolor=LINE, zeroline=False)
    return fig


def bars(counts: pd.Series, title: str, unit: str = "answers"):
    """Horizontal bars, largest first, with the value at the end of each bar."""
    s = counts.sort_values()
    fig = go.Figure(go.Bar(x=s.values, y=[str(i) for i in s.index], orientation="h", marker=dict(color=BLUE, cornerradius=4),
                           text=[f"{v:,}" for v in s.values], textposition="outside", textfont=dict(color=INK),
                           cliponaxis=False, hovertemplate="%{y}: %{x:,} " + unit + "<extra></extra>"))
    fig = _style(fig, 70 + 27 * len(s), title)
    fig.update_xaxes(showticklabels=False, showgrid=False, range=[0, s.max() * 1.12])
    fig.update_yaxes(tickfont=dict(color=INK), showgrid=False)
    return fig


def histogram(values: pd.Series, title: str, xlabel: str):
    fig = px.histogram(x=values, nbins=40, color_discrete_sequence=[BLUE])
    fig.update_traces(hovertemplate="%{x} words: %{y:,} passages<extra></extra>", marker_line_width=0)
    fig = _style(fig, 330, title)
    fig.update_layout(bargap=0.08, xaxis_title=xlabel, yaxis_title="Passages")
    return fig


def topic_map(tm: pd.DataFrame, selected: str | None):
    """All passages in grey; the chosen K-means topic in blue. One highlight instead of a colour per
    cluster, because dozens of colours cannot be told apart."""
    fig = go.Figure()
    for part, colour, size, opacity in ((tm[tm.topic != selected], GREY, 4, 0.45), (tm[tm.topic == selected], BLUE, 6, 0.9)):
        fig.add_trace(go.Scattergl(x=part.x, y=part.y, mode="markers", customdata=part[["focus", "topic"]].values,
                                   marker=dict(color=colour, size=size, opacity=opacity),
                                   hovertemplate="%{customdata[0]}<br>Cluster: %{customdata[1]}<extra></extra>"))
    fig = _style(fig, 520, "")
    fig.update_layout(margin=dict(t=8), xaxis_title="PCA component 1", yaxis_title="PCA component 2")
    fig.update_xaxes(showticklabels=False, showgrid=False)
    fig.update_yaxes(showticklabels=False, showgrid=False)
    return fig
