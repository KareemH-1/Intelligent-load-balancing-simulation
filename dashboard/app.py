import base64
import sys
import traceback
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard import charts, fleet, runs, ui

st.set_page_config(
    page_title="Adaptive load balancing",
    page_icon="⚖",
    layout="wide",
    initial_sidebar_state="collapsed",
)

ui.install()


# ---------------------------------------------------------------------------
# Navigation
# ---------------------------------------------------------------------------

PAGES = ["Project", "System", "Demo", "Comparison", "Live Request"]

if "page" not in st.session_state:
    st.session_state["page"] = "Project"

try:
    requested = st.query_params.get("page")
    if requested in PAGES:
        st.session_state["page"] = requested
except Exception:
    pass

with st.container(key="navbar"):
    brand_column, nav_column = st.columns([1, 2], vertical_alignment="center")
    brand_column.markdown(
        '<div class="brand">Adaptive load balancing '
        '<span>&nbsp;/ GRU + DQN </span></div>',
        unsafe_allow_html=True,
    )
    page = nav_column.radio(
        "Main navigation",
        PAGES,
        horizontal=True,
        label_visibility="collapsed",
        key="page",
    )


# ---------------------------------------------------------------------------
# Run helpers
# ---------------------------------------------------------------------------

class Progress:
    """A progress indicator around one run of every algorithm."""

    def __init__(self, label):
        self.slot = st.empty()
        self.label = label
        self.done = 0

    def __call__(self, algorithm, status, value, metrics):
        if status == "completed":
            self.done += 1
        total = len(runs.ALGORITHMS)
        fraction = min(1.0, (self.done + (value or 0)) / total)
        self.slot.progress(fraction, text=f"{self.label}: {algorithm}")

    def clear(self):
        self.slot.empty()


def run_or_explain(shape, scaling=False, refresh=False):
    label = runs.SHAPES[shape]["label"].lower()
    pool = "forecast-scaled pool" if scaling else "fixed pool"
    progress = Progress(f"Simulating {label}, {pool}")
    try:
        summary = runs.get_run(
            shape, scaling=scaling, progress=progress, refresh=refresh
        )
    except Exception as error:
        progress.clear()
        st.error(
            f"The run could not be completed: {type(error).__name__}: {error}"
        )
        with st.expander("Details"):
            st.code(traceback.format_exc())
        return None
    progress.clear()
    return summary


def ordinal(number):
    if 10 <= number % 100 <= 20:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(number % 10, "th")
    return f"{number}{suffix}"


def router_by_name(summary, name):
    return next(r for r in summary["routers"] if r["name"] == name)


def best_router(summary):
    return max(summary["routers"], key=lambda r: r["completion"])


# Two cells are the same figure when they differ by less than this; the tables
# print two decimals, so a smaller difference is not visible on the page.
TIE = 0.005


ROUTER_BASIS = {
    "DQN": "learned score per machine, with the forecast in its state",
    "Shortest Queue": "fewest requests waiting",
    "Round Robin": "fixed rotation through the pool",
    "Power of Two Choices": "two machines at random, the lower average CPU and memory",
    "Least Connections": "fewest active requests",
    "Least Loaded": "lowest average CPU and memory utilisation",
    "Least CPU": "lowest CPU utilisation",
    "Least Memory": "lowest memory utilisation",
    "Random": "uniform choice from the pool",
    "Weighted Round Robin": "rotation weighted by machine capacity",
    "Weighted Least Connections": "active requests divided by CPU capacity",
}


# ---------------------------------------------------------------------------
# Page 1: the project
# ---------------------------------------------------------------------------

def page_project():
    st.title("The Project")

    ui.lede(
        "a GRU forecaster, a DQN router, and a pool manager that switches machines on and off based on the forecast, all tested on real data from a cluster of 20 virtual machines."
    )

    facts = runs.dataset_facts()
    machines = runs.machine_capacities()

    ui.section("The data", first=True)

    ui.kpis([
        (f"{facts['rows']:,}", "", "number of rows, CPU and memory", False),
        (f"{facts['machines']}", "", "machines monitored", False),
        (f"{facts['days']}", " days", "of continuous history", False),
        (f"{facts['step_minutes']}", " min", "between readings", False),
    ])

    ui.note(
        "The simulator replays this file rather than inventing machine "
        "behaviour: capacity, memory and load for each machine come from the "
        "recorded series."
    )

    ui.section("The machines")

    lowest = min(machines, key=lambda m: m["mhz"])
    highest = max(machines, key=lambda m: m["mhz"])
    ratio = highest["mhz"] / lowest["mhz"]

    st.markdown(f"**CPU capacity of the {len(machines)} machines**")
    charts.show(charts.capacity_chart(machines), key="capacity")
    ui.note(
        f"{lowest['mhz'] / 1000:.1f} GHz to {highest['mhz'] / 1000:.1f} GHz"
        "the same work in half the time, so the pool is not a set of identical "
        "slots."
    )

    ui.section("The workloads")

    profiles = {shape: runs.workload_profile(shape) for shape in runs.SHAPE_ORDER}
    charts.show(charts.workload_panels(profiles), key="workload")
    ui.note(
        "Four shapes of traffic, each thirty minutes long: steady at two requests a "
        "second, one four-minute surge, four steps up to ten a second, and a "
        "cycle with bursts on top. Every comparison in the project uses these "
        "four."
    )

    ui.section("The algorithms")

    st.markdown(
        f"**{len(runs.ALGORITHMS)} algorithms, compared on identical traffic**"
    )

    rows = []
    for name in runs.ALGORITHMS:
        rows.append({
            "cells": [name, ROUTER_BASIS.get(name, "")],
            "css": "ours" if name == runs.LEARNED else "",
            "best_col": None,
        })

    ui.table(
        ["Algorithm", "Decides by"],
        rows,
        caption=(
            "All eleven are registered in the project's algorithm registry and "
            "run on the same requests, the same pool and the same pool manager."
        ),
        left=[1],
    )

    ui.section("The system")

    ui.claim(
        "our model scores every machine before each request, a GRU "
        "forecaster predicts machine resources fifteen minutes ahead, and a pool "
        "manager switches machines on and off on that prediction."
    )

    ui.note(
        "The demo replays one workload through all eleven algorithms at once, "
        "thirty minutes of simulated time in a few seconds, and the comparison "
        "runs the same test on all four workloads."
    )


# ---------------------------------------------------------------------------
# Page 2: the system
# ---------------------------------------------------------------------------

def page_system():
    st.title("The System Architecture")

    ui.lede(
        "The simulator replays real machine capacity from the server resources file. On "
        "top of it sit three parts: the router that picks a machine, the "
        "forecaster that predicts pressure, and the manager that switches "
        "machines on and off."
    )

    ui.section("How a request moves through the system", first=True)

    encoded = base64.b64encode(architecture_svg().encode("utf-8")).decode("ascii")
    st.markdown(
        '<div style="overflow-x:auto">'
        f'<img src="data:image/svg+xml;base64,{encoded}" alt="Request generator, '
        'load balancer, simulation engine, server pool and metrics, with the DQN '
        'agent and the GRU forecaster feeding the routing decision and the '
        'resource manager." style="width:100%;min-width:820px">'
        "</div>",
        unsafe_allow_html=True,
    )

    ui.section("Components: ")

    router_column, forecast_column, manager_column = st.columns(3, gap="large")

    with router_column:
        st.markdown("**The router**")
        st.markdown(
            "A DQN scores every machine and picks one. It sees each "
            "machine's current and predicted CPU and memory, how many requests "
            "it holds, its capacity, whether it is a standby, and how recently "
            "it served this class of request. Trained offline; it does not "
            "learn during a run."
        )

    with forecast_column:
        st.markdown("**The forecaster**")
        st.markdown(
            "A GRU reads the last hour of per-machine CPU and memory and "
            "predicts both fifteen minutes ahead. The router sees the "
            "prediction as part of its state; the manager uses it to decide "
            "whether to add a machine."
        )

    with manager_column:
        st.markdown("**The pool manager**")
        st.markdown(
            "When predicted pressure passes the scale-out threshold the manager "
            "activates a standby machine, which takes time to warm up. When "
            "pressure falls it drains a machine and switches it off."
        )

    ui.section("The forecast, on held-out history")

    trace = runs.forecast_trace()

    if trace is None:
        st.warning("The forecaster produced no predictions for this window.")
        return

    charts.show(charts.forecast_chart(trace), key="forecast")

    ui.note(
        "Dotted line: what the model said this machine would be doing fifteen "
        "minutes later, over the most recent day of held-out history."
    )


def architecture_svg():
    machines = len(runs.machine_capacities())
    standby = runs.BASE["standby_server_count"]
    nodes = [
        (20, 190, "Request generator", "Four workload shapes", "#4CC9F0"),
        (265, 190, "Load balancer", "Eleven routers", "#4CC9F0"),
        (510, 190, "Simulation engine", "Queues and service", "#4CC9F0"),
        (755, 190, "Server pool", f"{machines} machines, {standby} standby", "#4CC9F0"),
        (1000, 190, "Metrics", "Completion, latency", "#4ADE9C"),
        (265, 40, "DQN router", "Picks a machine", "#4CC9F0"),
        (510, 40, "GRU forecaster", "15 minutes ahead", "#B69CFF"),
        (755, 340, "Pool manager", "Scale out, scale in", "#FFB454"),
    ]
    links = [
        ("M210 225H265", "#4CC9F0", "", 0, 0),
        ("M455 225H510", "#4CC9F0", "", 0, 0),
        ("M700 225H755", "#4CC9F0", "", 0, 0),
        ("M945 225H1000", "#4ADE9C", "", 0, 0),
        ("M510 75H455", "#B69CFF", "forecast", 482, 65),
        ("M360 110V190", "#4CC9F0", "chosen machine", 415, 155),
        ("M1095 190V75H700", "#B69CFF", "resource history", 900, 65),
        ("M605 110V375H755", "#B69CFF", "predicted pressure", 672, 395),
        ("M850 340V260", "#FFB454", "switch on or off", 935, 305),
    ]
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1210 440" '
        'font-family="system-ui,sans-serif" text-anchor="middle">'
        "<style>.f{stroke-dasharray:7 7;animation:m 1s linear infinite}"
        "@keyframes m{to{stroke-dashoffset:-14}}"
        "@media(prefers-reduced-motion:reduce){.f{animation:none}.d{display:none}}</style>"
        '<rect width="1210" height="440" rx="6" fill="#111B30"/>'
    ]

    for number, (path, color, label, x, y) in enumerate(links):
        parts.append(
            f'<path class="f" d="{path}" fill="none" stroke="{color}" stroke-width="2"/>'
            f'<circle class="d" r="4.5" fill="{color}"><animateMotion dur="2.2s" '
            f'begin="{number * 0.2:.1f}s" repeatCount="indefinite" path="{path}"/></circle>'
        )
        if label:
            parts.append(f'<text x="{x}" y="{y}" fill="#8B9BB8" font-size="12">{label}</text>')

    for x, y, title, detail, color in nodes:
        parts.append(
            f'<rect x="{x}" y="{y}" width="190" height="70" rx="6" fill="#1A2742" '
            f'stroke="{color}" stroke-width="1.5"/>'
            f'<text x="{x + 95}" y="{y + 30}" fill="#F4F7FC" font-size="15" '
            f'font-weight="600">{title}</text>'
            f'<text x="{x + 95}" y="{y + 51}" fill="#8B9BB8" font-size="12">{detail}</text>'
        )

    return "".join(parts) + "</svg>"


# ---------------------------------------------------------------------------
# Page 3: the demo
# ---------------------------------------------------------------------------

def page_demo():
    st.title("One workload, eleven routers, the same requests")

    ui.lede(
        "A thirty-minute run. Every router receives the same requests, in the same "
        "order, on the same pool of machines; only the choice of machine "
        "differs. The run is made twice, once with the pool fixed and once with "
        "the pool growing on the forecast, because those answer two different "
        "questions."
    )

    controls, pool_choice, action = st.columns([3, 2, 1], vertical_alignment="bottom")

    with controls:
        shape = st.selectbox(
            "Workload",
            runs.SHAPE_ORDER,
            index=runs.SHAPE_ORDER.index("saturated"),
            format_func=lambda key: f"{runs.SHAPES[key]['label']} — {runs.SHAPES[key]['blurb']}",
            key="demo_shape",
        )

    with pool_choice:
        scaled = st.selectbox(
            "Pool",
            [False, True],
            format_func=lambda on: (
                "Forecast-scaled pool" if on else "Fixed pool"
            ),
            key="demo_pool",
        )

    with action:
        refresh = st.button("Run again", width="stretch")

    fixed = run_or_explain(shape, scaling=False, refresh=refresh)
    growing = run_or_explain(shape, scaling=True, refresh=refresh)

    if fixed is None or growing is None:
        return

    summary = growing if scaled else fixed
    learned = router_by_name(summary, runs.LEARNED)
    best = best_router(summary)
    servers_on = max((p[1] for p in learned["pool"]), default=0)
    servers_start = learned["pool"][0][1] if learned["pool"] else 0

    pool_kpi = (
        (f"{servers_start} → {servers_on}", "", "machines on, start to peak", False)
        if scaled else
        (f"{servers_start}", "", "machines in the pool, fixed", False)
    )

    kpis = [
        (f"{summary['total_requests']:,}", "", "requests in the run", False),
        (
            f"{best['completion']:.2f}",
            "%",
            (
                "best of the eleven, the learned router"
                if best["name"] == runs.LEARNED else
                f"best of the eleven, {best['name']}"
            ),
            best["name"] == runs.LEARNED,
        ),
    ]

    if best["name"] != runs.LEARNED:
        kpis.append(
            (f"{learned['completion']:.2f}", "%", "finished by the learned router", True)
        )

    kpis.append(pool_kpi)

    ui.kpis(kpis)

    ui.section("The run, minute by minute", first=True)

    charts.show(
        charts.pressure_chart(summary, show_pool=scaled),
        key=f"pressure-{shape}-{int(scaled)}",
    )
    ui.note(
        "Requests that have arrived and not yet finished, running total, one line "
        "per router, in thirty-second bins. A line that keeps climbing is a router "
        "falling behind."
        + (
            " Below it, the machines switched on during the run, for the learned "
            "router."
            if scaled else
            " The pool is fixed, so no machine is switched on."
        )
    )

    ui.section("The same run with the pool fixed and with it growing")

    fixed_by_name = {r["name"]: r for r in fixed["routers"]}
    growing_by_name = {r["name"]: r for r in growing["routers"]}

    rows = []
    for name in sorted(fixed_by_name, key=lambda n: -fixed_by_name[n]["completion"]):
        change = growing_by_name[name]["completion"] - fixed_by_name[name]["completion"]
        rows.append({
            "cells": [
                name,
                f"{fixed_by_name[name]['completion']:.2f}",
                f"{growing_by_name[name]['completion']:.2f}",
                f"{change:+.2f}",
            ],
            "css": "ours" if name == runs.LEARNED else "",
            "best_col": None,
        })

    ui.table(
        ["Router", "Fixed pool", "Forecast-scaled", "Change"],
        rows,
        caption=(
            "Requests finished, per cent, over the same requests in both columns. "
            "Fixed: twenty machines, none switched on or off. Forecast-scaled: "
            "three standby machines that the pool manager switches on when the "
            "forecast predicts pressure and off when it falls. The right-hand "
            "column is not a routing result on its own; from the first scale-out "
            "the pool is a different pool."
        ),
    )

    ui.section(
        "What the run finished, "
        + ("with the forecast-scaled pool" if scaled else "with the pool fixed")
    )

    rows = []
    for router in sorted(summary["routers"], key=lambda r: -r["completion"]):
        rows.append({
            "cells": [
                router["name"],
                f"{router['completion']:.2f}%",
                f"{router['served']:,}",
                f"{router['unserved']:,}",
                f"{router['response']:.1f} s",
                f"{router['p95']:.1f} s",
                f"+{router['scale_out']} / -{router['scale_in']}",
            ],
            "css": "ours" if router["name"] == runs.LEARNED else "",
            "best_col": 1 if router["name"] == best["name"] else None,
        })

    ui.table(
        ["Algorithm", "Finished", "Served", "Not served", "Mean response", "P95",
         "Machines switched on / off"],
        rows,
        caption=(
            f"One run per algorithm, "
            f"{summary['duration'] // 60} minutes of simulated time, "
            + ("forecast-scaled pool" if scaled else "fixed pool")
            + ". Response times cover finished requests only, so they are read "
            "beside the completion column."
        ),
    )

    ahead_of = [
        r for r in summary["routers"]
        if r["name"] != runs.LEARNED
        and learned["completion"] - r["completion"] > TIE
    ]
    level_with = [
        r for r in summary["routers"]
        if r["name"] != runs.LEARNED
        and abs(learned["completion"] - r["completion"]) <= TIE
    ]
    behind = [
        r for r in summary["routers"]
        if r["name"] != runs.LEARNED
        and r["completion"] - learned["completion"] > TIE
    ]

    if behind:
        gap = best["completion"] - learned["completion"]
        ui.claim(
            f"{best['name']} finishes the most work at "
            f"<strong>{best['completion']:.2f}%</strong>. The learned router "
            f"finishes <strong>{learned['completion']:.2f}%</strong>, {gap:.2f} "
            f"points behind it, ahead of {len(ahead_of)} of the other ten"
            + (
                f" and level with {len(level_with)}."
                if level_with else "."
            ),
            warn=True,
        )
    else:
        runner_up = max(ahead_of, key=lambda r: r["completion"])
        ui.claim(
            f"The learned router finishes the most work at "
            f"<strong>{learned['completion']:.2f}%</strong>, "
            f"{learned['completion'] - runner_up['completion']:.2f} points ahead "
            f"of {runner_up['name']}"
            + (
                f", and level with {len(level_with)} others on the same figure."
                if level_with else "."
            )
            + " This is one seed: on the project's other seed it is level with "
            "the two capacity-aware rules rather than ahead of them."
        )

    other = fixed if scaled else growing
    other_learned = router_by_name(other, runs.LEARNED)
    other_rank = 1 + sum(
        1 for r in other["routers"]
        if r["name"] != runs.LEARNED
        and r["completion"] - other_learned["completion"] > TIE
    )

    ui.note(
        f"With the pool "
        + ("fixed" if scaled else "growing on the forecast")
        + f", the same router finishes {other_learned['completion']:.2f}% and "
        f"stands {ordinal(other_rank)} of eleven."
    )


# ---------------------------------------------------------------------------
# Page 4: the comparison
# ---------------------------------------------------------------------------

def page_comparison():
    st.title("Comparison on the 11 algorithms on all the 4 worklods")

    ui.lede(
        "Four workloads, eleven algorithms, pool fixed: no machine is switched on or "
        "off, so the difference between two cells in a row is the routing "
        "decision and nothing else. The same grid with the forecast-driven pool "
        "is in the last table, and part of what it shows belongs to the pool "
        "manager."
    )

    try:
        with st.spinner("Running four workloads through eleven algorithms"):
            grid = runs.get_grid(scaling=False)
        with st.spinner("Running the same grid with the forecast-driven pool"):
            scaled_grid = runs.get_grid(scaling=True)
    except Exception as error:
        st.error(f"The comparison could not be completed: {type(error).__name__}: {error}")
        with st.expander("Details"):
            st.code(traceback.format_exc())
        return

    learned_key = runs.LEARNED
    names = [r["name"] for r in grid["steady"]["routers"]]

    ahead = {}
    behind = {}
    level = {}
    for name in names:
        if name == learned_key:
            continue
        won = tied = lost = 0
        worst = 0.0
        for shape in runs.SHAPE_ORDER:
            ours = router_by_name(grid[shape], learned_key)["completion"]
            theirs = router_by_name(grid[shape], name)["completion"]
            difference = ours - theirs
            if abs(difference) <= TIE:
                tied += 1
            elif difference > 0:
                won += 1
            else:
                lost += 1
                worst = max(worst, -difference)
        if won and not lost:
            ahead[name] = (won, tied)
        elif lost and not won:
            behind[name] = (lost, worst)
        elif tied == len(runs.SHAPE_ORDER):
            level[name] = tied

    ui.section("Distance from the best router on each workload", first=True)

    charts.show(charts.gap_chart(grid), key="gap")
    ui.note(
        "Completion points behind whichever router won that workload, averaged "
        "over the four, with the pool fixed. Zero means it was the best on every "
        "one."
    )

    ui.section("Finished requests, workload by workload, pool fixed")

    rows = []
    for shape in runs.SHAPE_ORDER:
        summary = grid[shape]
        best = best_router(summary)
        cells = [runs.SHAPES[shape]["label"]]
        for name in names:
            router = router_by_name(summary, name)
            cells.append(f"{router['completion']:.2f}")
        rows.append({
            "cells": cells,
            "css": "",
            "best_col": 1 + names.index(best["name"]),
        })

    totals = ["Mean"]
    for name in names:
        mean = sum(
            router_by_name(grid[s], name)["completion"] for s in runs.SHAPE_ORDER
        ) / len(runs.SHAPE_ORDER)
        totals.append(f"{mean:.2f}")
    rows.append({"cells": totals, "css": "total", "best_col": None})

    ui.table(
        ["Workload"] + names,
        rows,
        caption=(
            f"Requests finished, per cent. One simulation per cell, seed "
            f"{grid['steady']['duration'] // 60} minutes each, identical requests "
            "within a row, pool fixed. The best algorithm on each workload is marked."
        ),
    )

    ui.section("The verdict these rows support")

    if ahead:
        ahead_text = ", ".join(
            f"<strong>{name}</strong> ({count} of 4)"
            + (f", level on {tied}" if tied else "")
            for name, (count, tied) in ahead.items()
        )
        st.markdown(
            f'<div class="claim">Never behind, ahead on at least one: {ahead_text}.</div>',
            unsafe_allow_html=True,
        )

    if level:
        st.markdown(
            '<div class="claim">Level on all four workloads: '
            + ", ".join(f"<strong>{name}</strong>" for name in level)
            + ".</div>",
            unsafe_allow_html=True,
        )

    if behind:
        behind_text = ", ".join(
            f"<strong>{name}</strong> (all 4, by up to {worst:.2f} points)"
            for name, (count, worst) in behind.items()
        )
        st.markdown(
            f'<div class="claim warn">Behind on every workload: {behind_text}.</div>',
            unsafe_allow_html=True,
        )

    mixed = [
        name for name in names
        if name != learned_key
        and name not in ahead
        and name not in behind
        and name not in level
    ]
    if mixed:
        ui.note("Split across the four workloads: " + ", ".join(mixed) + ".")

    ui.section("The same grid with the forecast-driven pool")

    scaled_rows = []
    for shape in runs.SHAPE_ORDER:
        summary = scaled_grid[shape]
        best = best_router(summary)
        cells = [runs.SHAPES[shape]["label"]]
        for name in names:
            cells.append(f"{router_by_name(summary, name)['completion']:.2f}")
        scaled_rows.append({
            "cells": cells,
            "css": "",
            "best_col": 1 + names.index(best["name"]),
        })

    scaled_totals = ["Mean"]
    for name in names:
        mean = sum(
            router_by_name(scaled_grid[s], name)["completion"]
            for s in runs.SHAPE_ORDER
        ) / len(runs.SHAPE_ORDER)
        scaled_totals.append(f"{mean:.2f}")
    scaled_rows.append({"cells": scaled_totals, "css": "total", "best_col": None})

    ui.table(
        ["Workload"] + names,
        scaled_rows,
        caption=(
            "Requests finished, same requests and same algorithms as the "
            "table above, with three standby machines switched on when the "
            "forecast predicts pressure. The forecast drives the pool as well as "
            "the router, so a lead in this table is the router and the pool "
            "manager together, not the router alone."
        ),
    )

    ui.section("The limits")

    learned = router_by_name(grid["steady"], learned_key)

    means = {}
    for name in names:
        means[name] = sum(
            router_by_name(grid[s], name)["completion"] for s in runs.SHAPE_ORDER
        ) / len(runs.SHAPE_ORDER)

    order = sorted(names, key=lambda name: -means[name])
    above = [
        name for name in order
        if name != learned_key and means[name] - means[learned_key] > TIE
    ]
    below = [
        name for name in order
        if name != learned_key and means[learned_key] - means[name] > TIE
    ]
    rank = 1 + len(above)

    responses = {}
    for name in names:
        responses[name] = sum(
            router_by_name(grid[s], name)["response"] for s in runs.SHAPE_ORDER
        ) / len(runs.SHAPE_ORDER)

    latency_order = sorted(names, key=lambda name: responses[name])
    latency_rank = 1 + sum(
        1 for name in latency_order
        if name != learned_key
        and responses[name] - responses[learned_key] < -TIE
    )
    fastest = latency_order[0]

    bullets = []

    if rank == 1:
        placement = (
            f"<b>First of eleven on completion, pool fixed.</b> It averages "
            f"{means[learned_key]:.2f}% over the four workloads, "
            f"{means[learned_key] - means[order[1]]:.2f} points ahead of "
            f"{order[1]}. That is one seed. On the project's second seed the "
            "learned model is level with the two capacity-aware rules and clear "
            "of Shortest Queue, so the result is a draw with the best of them, "
            "not a win over them."
        )
    else:
        placement = (
            f"<b>{ordinal(rank)} of eleven on completion, pool fixed.</b> It "
            f"averages {means[learned_key]:.2f}% over the four workloads"
        )
    if rank > 1:
        if above:
            leader = max(above, key=lambda name: means[name])
            placement += f", behind {leader} at {means[leader]:.2f}%"
            if len(above) > 1:
                placement += (
                    f" and {len(above) - 1} other"
                    + ("s" if len(above) > 2 else "")
                )
    if rank > 1 and below:
        placement += f", ahead of {below[0]} ({means[below[0]]:.2f}%) and the rest"
    if rank > 1:
        placement += (
            ". The routers above it are rules that rank machines by current load; "
            "none of them reads the forecast."
            if above else
            "."
        )
    bullets.append(placement)

    bullets.append(
        f"<b>{ordinal(latency_rank)} of eleven on mean response time, pool "
        f"fixed.</b> Its finished requests average {responses[learned_key]:.1f} s "
        f"against {responses[fastest]:.1f} s for {fastest}. Response times cover "
        "finished requests only, so a router that leaves work unfinished is not "
        "charged for it here."
    )

    scaled_means = {}
    for name in names:
        scaled_means[name] = sum(
            router_by_name(scaled_grid[s], name)["completion"]
            for s in runs.SHAPE_ORDER
        ) / len(runs.SHAPE_ORDER)

    scaled_order = sorted(names, key=lambda name: -scaled_means[name])
    scaled_rank = scaled_order.index(learned_key) + 1

    if scaled_rank == 1:
        scaling_line = (
            f"<b>With the forecast-driven pool it is first, at "
            f"{scaled_means[learned_key]:.2f}%</b>, "
            f"{scaled_means[learned_key] - scaled_means[scaled_order[1]]:.2f} "
            f"points ahead of {scaled_order[1]}."
        )
    else:
        scaling_line = (
            f"<b>With the forecast-driven pool it is {ordinal(scaled_rank)}, at "
            f"{scaled_means[learned_key]:.2f}%</b>, against "
            f"{scaled_means[scaled_order[0]]:.2f}% for {scaled_order[0]}."
        )
    bullets.append(
        scaling_line
        + " The same forecast decides when machines are switched on, so part of "
        "that result belongs to the pool manager. The two configurations answer "
        "different questions and neither replaces the other."
    )

    trace = runs.forecast_trace()

    if trace is not None:
        if trace["mae"] < trace["naive_mae"]:
            forecast_line = (
                f"{trace['naive_mae'] - trace['mae']:.1f} points closer than "
                "assuming the value does not change."
            )
        else:
            forecast_line = (
                f"assuming the value does not change gives "
                f"{trace['naive_mae']:.1f}, so the model is "
                f"{trace['mae'] - trace['naive_mae']:.1f} points worse on this "
                "window."
            )
        bullets.append(
            f"<b>The forecaster does not beat persistence on CPU.</b> Over the "
            f"last {trace['span_hours']:.0f} hours on one machine its "
            f"fifteen-minute CPU forecast has a mean error of "
            f"{trace['mae']:.1f} points; {forecast_line}"
        )

    unserved = learned["unserved"]
    steadiest = best_router(grid["steady"])
    bullets.append(
        f"<b>The comparison covers routing only.</b> With the pool fixed the "
        f"forecast has no job in the baselines, so prediction is not tested in "
        f"the first table. On the steady workload the learned router leaves "
        f"{unserved:,} requests unfinished against {steadiest['unserved']:,} for "
        f"{steadiest['name']}."
    )

    choice = grid["steady"].get("choice")

    if choice:
        random_mean = (choice["candidates"] + 1) / 2.0
        random_best = 100.0 / choice["candidates"]
        bullets.append(
            f"<b>Where the learned router's pick lands.</b> Ranked against the "
            f"analytic rule's own score at each of {choice['n']:,} decisions, its "
            f"pick averages rank {choice['mean']:.2f} of {choice['candidates']} "
            f"and is the best machine {choice['best_share']:.1f}% of the time. A "
            f"uniform random pick averages {random_mean:.1f} and finds the best "
            f"{random_best:.1f}% of the time."
        )

    st.markdown(
        '<ul class="plain">' + "".join(f"<li>{b}</li>" for b in bullets) + "</ul>",
        unsafe_allow_html=True,
    )


if page == "Project":
    page_project()
elif page == "System":
    page_system()
elif page == "Demo":
    page_demo()
elif page == "Comparison":
    page_comparison()
else:
    fleet.page_fleet()
