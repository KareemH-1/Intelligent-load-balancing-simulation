"""Charts. Every series comes from a run passed in by the caller."""

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from dashboard import ui
from dashboard.runs import BIN_SECONDS, LEARNED, SHAPES, SHAPE_ORDER


def _base(fig, height=340, x_title=None, y_title=None, legend=False):
    fig.update_layout(
        template="none",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="IBM Plex Sans, system-ui, sans-serif", color=ui.BODY, size=12),
        height=height,
        margin=dict(l=8, r=8, t=16, b=34),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0,
                    bgcolor="rgba(0,0,0,0)", font=dict(size=11)),
        hoverlabel=dict(bgcolor="#16213A", bordercolor=ui.HAIRLINE,
                        font=dict(color=ui.INK, size=12)),
        bargap=0.35,
    )
    axis = dict(
        zeroline=False,
        linecolor=ui.HAIRLINE,
        tickfont=dict(size=11, color=ui.MUTED),
        title_font=dict(size=11, color=ui.MUTED),
        automargin=True,
    )
    fig.update_xaxes(title_text=x_title, showgrid=False, gridcolor="rgba(0,0,0,0)", **axis)
    fig.update_yaxes(title_text=y_title, gridcolor="#1B2740", **axis)
    return fig


def show(fig, key=None):
    import streamlit as st
    st.plotly_chart(fig, width="stretch", theme=None, key=key,
                    config={"displayModeBar": False})


def colour_for(name):
    return ui.OURS if name == LEARNED else "#5A6B8C"


# ---------------------------------------------------------------------------
# Problem page
# ---------------------------------------------------------------------------

def capacity_chart(machines):
    machines = sorted(machines, key=lambda m: m["mhz"])
    labels = [f"VM {m['vm']}" for m in machines]
    values = [m["mhz"] / 1000.0 for m in machines]

    fig = go.Figure(go.Bar(
        x=values,
        y=labels,
        orientation="h",
        marker=dict(color="#3C5A8C", line=dict(width=0)),
        text=[f"{v:.1f}" for v in values],
        textposition="outside",
        textfont=dict(size=10, color=ui.BODY),
        cliponaxis=False,
        hovertemplate="%{y}: %{x:.1f} GHz<extra></extra>",
    ))
    _base(fig, height=380, x_title="CPU capacity (GHz)")
    fig.update_xaxes(range=[0, max(values) * 1.3])
    fig.update_yaxes(showgrid=False, tickfont=dict(size=10, color=ui.MUTED))
    fig.update_layout(margin=dict(l=8, r=8, t=8, b=34))
    return fig


def workload_panels(profiles):
    """One small panel per workload shape, shared vertical scale."""
    palette = {
        "steady": "#5A6B8C",
        "burst": ui.ACCENT,
        "saturated": "#7E8CA8",
        "periodic": ui.OURS,
    }
    fig = make_subplots(
        rows=2, cols=2, shared_xaxes=True, shared_yaxes=True,
        vertical_spacing=0.16, horizontal_spacing=0.07,
        subplot_titles=[SHAPES[s]["label"] for s in SHAPE_ORDER],
    )
    peak = 0.0
    for index, shape in enumerate(SHAPE_ORDER):
        counts = profiles[shape]
        x = [(i + 0.5) * BIN_SECONDS / 60.0 for i in range(len(counts))]
        y = [c / BIN_SECONDS for c in counts]
        peak = max(peak, max(y))
        fig.add_trace(go.Scatter(
            x=x, y=y, mode="lines", showlegend=False,
            line=dict(color=palette[shape], width=1.8, shape="hv"),
            fill="tozeroy", fillcolor="rgba(76,201,240,0.10)",
            hovertemplate="%{y:.1f} req/s<extra>" + SHAPES[shape]["label"] + "</extra>",
        ), row=1 + index // 2, col=1 + index % 2)

    _base(fig, height=380, x_title=None, y_title=None)
    fig.update_layout(margin=dict(l=8, r=8, t=26, b=30))
    fig.update_annotations(font=dict(size=12, color=ui.BODY))
    span_minutes = len(next(iter(profiles.values()))) * BIN_SECONDS / 60.0

    fig.update_yaxes(range=[0, peak * 1.15], dtick=2, gridcolor="#1B2740")
    fig.update_xaxes(range=[0, span_minutes], dtick=5)
    fig.add_annotation(
        text=f"minutes of the run, 0 to {span_minutes:.0f}",
        x=0.5, y=-0.10, xref="paper", yref="paper",
        showarrow=False, font=dict(size=10, color=ui.MUTED),
    )
    return fig


# ---------------------------------------------------------------------------
# Demo page
# ---------------------------------------------------------------------------

def pressure_chart(summary, show_pool=True):
    """Work still waiting or in progress, and the pool that has to carry it."""
    bins = len(summary["routers"][0]["arrivals"])
    x = [(i + 1) * BIN_SECONDS / 60.0 for i in range(bins)]

    if show_pool:
        fig = make_subplots(
            rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.10,
            row_heights=[0.64, 0.36],
        )
    else:
        fig = make_subplots(rows=1, cols=1)

    best = max(summary["routers"], key=lambda r: r["completion"])

    for router in summary["routers"]:
        backlog = []
        running = 0
        for arrived, done in zip(router["arrivals"], router["completions"]):
            running += arrived - done
            backlog.append(running)

        is_ours = router["name"] == LEARNED
        is_best = router["name"] == best["name"]

        if is_ours:
            colour, width, opacity = ui.OURS, 2.4, 1.0
        elif is_best:
            colour, width, opacity = ui.ACCENT, 2.2, 1.0
        else:
            colour, width, opacity = "#5A6B8C", 1.2, 0.55

        fig.add_trace(go.Scatter(
            x=x, y=backlog, mode="lines",
            name=router["name"],
            line=dict(color=colour, width=width, shape="hv"),
            opacity=opacity,
            hovertemplate=router["name"] + ": %{y:,} unfinished<extra></extra>",
        ), row=1, col=1)

        if is_ours or is_best:
            fig.add_annotation(
                x=x[-1], y=backlog[-1],
                text=("learned" if is_ours else router["name"]),
                showarrow=False, xanchor="left", xshift=6,
                font=dict(size=10, color=colour),
                row=1, col=1,
            )

    learned = next(r for r in summary["routers"] if r["name"] == LEARNED)
    pool = learned["pool"]

    if show_pool:
        fig.add_trace(go.Scatter(
            x=[p[0] / 60.0 for p in pool],
            y=[p[1] for p in pool],
            mode="lines", name="Machines on",
            line=dict(color=ui.GOOD, width=1.6, shape="hv"),
            hovertemplate="%{y} machines on<extra></extra>",
            showlegend=False,
        ), row=2, col=1)

        for moment, delta in learned["events"]:
            fig.add_trace(go.Scatter(
                x=[moment / 60.0],
                y=[_pool_at(pool, moment)],
                mode="markers",
                marker=dict(
                    size=9,
                    color=ui.GOOD if delta > 0 else ui.BAD,
                    symbol="triangle-up" if delta > 0 else "triangle-down",
                    line=dict(width=0),
                ),
                showlegend=False,
                hovertemplate=(
                    "machine switched on" if delta > 0 else "machine switched off"
                ) + " at %{x:.0f} min<extra></extra>",
            ), row=2, col=1)

    highest = max(
        max(sum(r["arrivals"][:i + 1]) - sum(r["completions"][:i + 1])
            for i in range(bins))
        for r in summary["routers"]
    )

    _base(fig, height=430 if show_pool else 380, legend=False)
    fig.update_layout(margin=dict(l=58, r=64, t=18, b=34))
    fig.update_yaxes(range=[0, highest * 1.10], row=1, col=1)
    fig.update_xaxes(showgrid=False, linecolor=ui.HAIRLINE,
                     tickfont=dict(size=11, color=ui.MUTED))
    fig.update_yaxes(gridcolor="#1B2740", zeroline=False,
                     tickfont=dict(size=11, color=ui.MUTED),
                     title_font=dict(size=11, color=ui.MUTED))
    fig.update_yaxes(title_text="Unfinished requests", row=1, col=1)

    if show_pool:
        fig.update_yaxes(title_text="Machines on", row=2, col=1, dtick=1)
        fig.update_xaxes(title_text="Minutes into the run", row=2, col=1)
    else:
        fig.update_xaxes(title_text="Minutes into the run", row=1, col=1)

    fig.update_xaxes(range=[0, x[-1] * 1.16])
    return fig


def _pool_at(pool, moment):
    value = pool[0][1] if pool else 0
    for sample in pool:
        if sample[0] <= moment:
            value = sample[1]
        else:
            break
    return value


def unfinished_chart(summary):
    """Requests each router failed to finish. Lower is better."""
    routers = sorted(summary["routers"], key=lambda r: -r["unserved"])
    fewest = min(r["unserved"] for r in routers)

    fig = go.Figure(go.Bar(
        x=[r["unserved"] for r in routers],
        y=[r["name"] for r in routers],
        orientation="h",
        marker=dict(
            color=[colour_for(r["name"]) for r in routers],
            opacity=[1.0 if r["unserved"] == fewest else 0.5 for r in routers],
            line=dict(width=0),
        ),
        text=[f"{r['unserved']:,}" for r in routers],
        textposition="outside",
        textfont=dict(size=11, color=ui.BODY),
        cliponaxis=False,
        hovertemplate="%{y}: %{x:,} requests not finished<extra></extra>",
    ))
    _base(fig, height=290, x_title="Requests not finished, of "
          f"{summary['total_requests']:,} offered")
    fig.update_xaxes(range=[0, max(r["unserved"] for r in routers) * 1.22])
    fig.update_yaxes(showgrid=False, tickfont=dict(size=11, color=ui.BODY))
    return fig


# ---------------------------------------------------------------------------
# Comparison page
# ---------------------------------------------------------------------------

def gap_chart(grid):
    """Average distance from the best router on each workload."""
    names = [r["name"] for r in grid["steady"]["routers"]]
    gaps = {name: [] for name in names}

    for shape in SHAPE_ORDER:
        best = max(r["completion"] for r in grid[shape]["routers"])
        for router in grid[shape]["routers"]:
            gaps[router["name"]].append(best - router["completion"])

    means = {name: sum(values) / len(values) for name, values in gaps.items()}
    ordered = sorted(names, key=lambda name: means[name])

    fig = go.Figure(go.Bar(
        x=[means[name] for name in ordered],
        y=ordered,
        orientation="h",
        marker=dict(
            color=[colour_for(name) for name in ordered],
            opacity=[1.0 if means[name] < 0.01 else 0.7 for name in ordered],
            line=dict(width=0),
        ),
        text=[f"{means[name]:.2f}" for name in ordered],
        textposition="outside",
        textfont=dict(size=11, color=ui.BODY),
        cliponaxis=False,
        hovertemplate="%{y}: %{x:.2f} points behind the best<extra></extra>",
    ))
    _base(fig, height=300, x_title="Average gap to the best router (completion points)")
    fig.update_xaxes(range=[0, max(means.values()) * 1.25])
    fig.update_yaxes(showgrid=False, tickfont=dict(size=11, color=ui.BODY))
    return fig


# ---------------------------------------------------------------------------
# System page
# ---------------------------------------------------------------------------

def forecast_chart(trace):
    points = trace["points"]
    x = [p["hours"] for p in points]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=x, y=[p["actual"] for p in points], mode="lines", name="Actual CPU",
        line=dict(color="#3C5A8C", width=2),
        hovertemplate="%{y:.0f}% actual<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=x, y=[p["predicted"] for p in points], mode="lines",
        name="GRU forecast, 15 min ahead",
        line=dict(color=ui.ACCENT, width=1.8, dash="dot"),
        hovertemplate="%{y:.0f}% predicted<extra></extra>",
    ))
    _base(fig, height=320, x_title="Hours of held-out history", y_title="CPU utilization (%)",
          legend=True)
    fig.update_layout(legend=dict(orientation="h", y=1.09, x=0))
    return fig
