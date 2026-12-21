import base64
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from simulation.algorithms.registry import algorithm_registry
from dashboard.experiment_runner import run_experiment


RESULTS_DIRECTORY = PROJECT_ROOT / "results"
HISTORY_PATH = RESULTS_DIRECTORY / "dashboard_experiments.csv"
AGGREGATE_PATH = RESULTS_DIRECTORY / "all_scenarios_comparison.csv"

DQN_COLOR = "#4CC9F0"
OTHER_COLORS = [
    "#94A3B8", "#B69CFF", "#FFB454", "#4ADE9C", "#F87171",
    "#60A5FA", "#E879F9", "#A3E635", "#FB923C", "#2DD4BF"
]

MINIMIZE_METRICS = {
    "average_response_time", "p95_response_time", "average_waiting_time",
    "p95_waiting_time", "rejection_rate_pct", "pending_rate_pct",
    "average_load_std_dev_pct", "average_load_cv",
    "average_cpu_utilization_pct", "average_memory_utilization_pct",
    "total_scaling_events"
}

MAXIMIZE_METRICS = {"throughput", "completion_rate_pct"}

METRICS = {
    "average_response_time": "Average response time",
    "p95_response_time": "P95 response time",
    "average_waiting_time": "Average waiting time",
    "p95_waiting_time": "P95 waiting time",
    "throughput": "Throughput",
    "completion_rate_pct": "Completion rate",
    "rejection_rate_pct": "Rejection rate",
    "pending_rate_pct": "Pending rate",
    "average_cpu_utilization_pct": "CPU utilization",
    "average_memory_utilization_pct": "Memory utilization",
    "average_load_std_dev_pct": "Load standard deviation",
    "average_load_cv": "Load coefficient of variation",
    "average_active_servers": "Average active servers",
    "average_active_standby_servers": "Active standby servers",
    "total_scaling_events": "Scaling events"
}


st.set_page_config(
    page_title="Adaptive Load Balancing",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ---------------------------------------------------------
# THEME
# ---------------------------------------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');
:root { color-scheme: dark; }
.stApp { background: #0E1626; color: #D5DEEC; }
.stApp p, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
.stApp button, .stApp input { font-family: 'IBM Plex Sans', system-ui, sans-serif; }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebar"] { display: none; }
.block-container { max-width: 1280px; padding: 3.5rem 2rem 4rem; }
.stApp h1 { font-size: 2rem; color: #F4F7FC; padding-bottom: .25rem; }
.stApp h2, .stApp h3, .stApp h4 { color: #F4F7FC; margin-top: .75rem; }
.stApp p, .stApp label { color: #D5DEEC; }

/* Navbar */
.st-key-navbar { background: #16213A; border: 1px solid #2A3A5C; border-radius: 14px;
    padding: .7rem 1.1rem; margin-bottom: 1.75rem; }
.brand { color: #F4F7FC; font-size: 1.15rem; font-weight: 700; white-space: nowrap; }
.st-key-navbar [data-testid="stRadio"], .st-key-navbar [data-testid="stRadio"] > div { width: 100%; }
.st-key-navbar [role="radiogroup"] { justify-content: flex-end; gap: .35rem; }
.st-key-navbar [role="radiogroup"] label { padding: .45rem 1rem; border-radius: 9px; margin: 0; cursor: pointer; }
.st-key-navbar [role="radiogroup"] label > div:first-child { display: none; }
.st-key-navbar [role="radiogroup"] label:hover { background: #22304F; }
.st-key-navbar [role="radiogroup"] label:has(input:checked) { background: #4CC9F0; }
.st-key-navbar [role="radiogroup"] label:has(input:checked) p { color: #07111F; font-weight: 600; }
.st-key-navbar [role="radiogroup"] label:has(input:focus-visible) { outline: 2px solid #F4F7FC; }

/* Surfaces and controls */
.stApp .subtitle { color: #93A4C3; margin-bottom: 1.5rem; }
[data-testid="stMetric"], [data-testid="stForm"], [data-testid="stExpander"] details {
    background: #16213A; border: 1px solid #2A3A5C; border-radius: 12px; }
[data-testid="stMetric"] { padding: 1rem 1.25rem; }
[data-testid="stForm"] { padding: 1.5rem 1.75rem; }
[data-baseweb="select"] > div, [data-baseweb="input"], [data-baseweb="input"] input {
    background: #0E1626 !important; color: #F4F7FC !important; }
[data-testid="stNumberInput"] button { background: #22304F; color: #D5DEEC; }
[data-baseweb="tag"] { background: #22304F !important; }
.stTabs [data-baseweb="tab-list"] { gap: 1.5rem; }
.stButton button, .stFormSubmitButton button, .stDownloadButton button {
    border-radius: 9px; font-weight: 600; min-height: 2.75rem;
    background: #22304F; color: #F4F7FC; border: 1px solid #2A3A5C; }
.stFormSubmitButton button { background: #4CC9F0; border: 0; }
.stFormSubmitButton button p { color: #07111F; }
.algorithm-card { background: #16213A; border: 1px solid #2A3A5C; border-radius: 12px;
    padding: 1rem; min-height: 108px; margin-bottom: .75rem; }
.algorithm-name { color: #F4F7FC; font-weight: 600; }
.algorithm-status { color: #93A4C3; font-size: .82rem; margin-top: .5rem; }
hr { border-color: #2A3A5C; margin: 1.75rem 0; }
</style>
""", unsafe_allow_html=True)


def page_header(title, subtitle):
    st.title(title)
    st.markdown(f'<p class="subtitle">{subtitle}</p>', unsafe_allow_html=True)


# ---------------------------------------------------------
# NAVIGATION
# ---------------------------------------------------------

if "page" not in st.session_state:
    st.session_state["page"] = "Overview"

if "last_experiment" not in st.session_state:
    st.session_state["last_experiment"] = None

with st.container(key="navbar"):
    brand_column, nav_column = st.columns([1, 2], vertical_alignment="center")
    brand_column.markdown('<div class="brand">Load Balance AI</div>', unsafe_allow_html=True)
    page = nav_column.radio(
        "Main navigation",
        ["Overview", "Experiments", "Historical Results"],
        horizontal=True,
        label_visibility="collapsed",
        key="page"
    )


# ---------------------------------------------------------
# DATA LOADING
# ---------------------------------------------------------

@st.cache_data
def read_csv_file(path_string, modified_time):
    return pd.read_csv(path_string)


def load_historical_results():
    if AGGREGATE_PATH.exists():
        sources = [(AGGREGATE_PATH, AGGREGATE_PATH.name)]
    else:
        sources = [
            (RESULTS_DIRECTORY / f"{name}_comparison.csv", f"{name}_comparison.csv")
            for name in ["steady", "spike", "burst"]
        ]

    sources.append((HISTORY_PATH, "Dashboard experiments"))
    frames = []

    for path, label in sources:
        if not path.exists():
            continue

        try:
            frame = read_csv_file(str(path), path.stat().st_mtime)
            frame["source_file"] = label
            frames.append(frame)
        except Exception as error:
            st.warning(f"Could not load {path.name}: {error}")

    if not frames:
        return pd.DataFrame()

    data = pd.concat(frames, ignore_index=True)

    for column in ["algorithm", "scenario"]:
        if column in data.columns:
            data[column] = data[column].astype(str)

    return data


def save_experiment(experiment):
    RESULTS_DIRECTORY.mkdir(parents=True, exist_ok=True)

    frame = pd.DataFrame(experiment["metrics"])

    for key in ["scenario", "duration", "seed", "scaling_enabled"]:
        frame[key] = experiment[key]

    if HISTORY_PATH.exists():
        frame = pd.concat([pd.read_csv(HISTORY_PATH), frame], ignore_index=True)

    frame.to_csv(HISTORY_PATH, index=False)


# ---------------------------------------------------------
# CHART HELPERS
# ---------------------------------------------------------

def algorithm_color(name):
    """Give each algorithm the same colour on every chart."""
    if str(name).strip().lower() == "dqn":
        return DQN_COLOR

    names = sorted(algorithm_registry.get_available_algorithms())
    position = names.index(name) if name in names else 0

    return OTHER_COLORS[position % len(OTHER_COLORS)]


def show_chart(figure, title, x_title=None, y_title=None, legend=False):
    axis = dict(gridcolor="#2A3A5C", zerolinecolor="#2A3A5C", automargin=True)

    figure.update_layout(
        template="plotly_dark",
        paper_bgcolor="#16213A",
        plot_bgcolor="#16213A",
        font=dict(family="IBM Plex Sans, sans-serif", color="#D5DEEC", size=12),
        title=title,
        height=400,
        margin=dict(l=20, r=20, t=60, b=40),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="top", y=-0.25, x=0),
        xaxis=dict(title=x_title, **axis),
        yaxis=dict(title=y_title, **axis)
    )

    st.plotly_chart(figure, width="stretch", theme=None)


def comparison_chart(data, metric, title, scenario=None):
    if data.empty or metric not in data.columns:
        st.info(f"No data available for {title.lower()}.")
        return

    frame = data.copy()

    if scenario and scenario != "All scenarios":
        frame = frame[frame["scenario"] == scenario]

    frame[metric] = pd.to_numeric(frame[metric], errors="coerce")
    frame = frame.dropna(subset=[metric])

    if frame.empty:
        st.info(f"No numeric values for {title.lower()}.")
        return

    # Repeated runs are averaged so their bars do not overlap.
    frame = frame.groupby(["scenario", "algorithm"], as_index=False)[metric].mean()
    grouped = scenario == "All scenarios"
    figure = go.Figure()

    for algorithm in frame["algorithm"].unique():
        subset = frame[frame["algorithm"] == algorithm]

        figure.add_trace(go.Bar(
            x=subset["scenario"] if grouped else subset["algorithm"],
            y=subset[metric],
            name=algorithm,
            marker_color=algorithm_color(algorithm),
            hovertemplate="<b>%{fullData.name}</b><br>%{x}<br>%{y:.4f}<extra></extra>"
        ))

    figure.update_layout(barmode="group")

    show_chart(
        figure,
        title,
        x_title="Scenario" if grouped else None,
        y_title=METRICS.get(metric, metric),
        legend=grouped
    )


# ---------------------------------------------------------
# ARCHITECTURE
# ---------------------------------------------------------

def architecture_svg():
    """Build the animated architecture diagram."""
    nodes = [
        (20, 190, "Request generator", "Steady, spike, burst", "#4CC9F0"),
        (265, 190, "Load balancer", "Algorithm registry", "#4CC9F0"),
        (510, 190, "Simulation engine", "Virtual clock, events", "#4CC9F0"),
        (755, 190, "Server pool", "20 historical + 3 standby", "#4CC9F0"),
        (1000, 190, "Metrics collector", "Latency, throughput", "#4ADE9C"),
        (265, 40, "DQN agent", "Picks a server", "#4CC9F0"),
        (510, 40, "GRU predictor", "5-minute CPU and memory", "#B69CFF"),
        (755, 340, "Resource manager", "Scale out, scale in", "#FFB454")
    ]
    # path, colour, label, label x, label y
    links = [
        ("M210 225H265", "#4CC9F0", "", 0, 0),
        ("M455 225H510", "#4CC9F0", "", 0, 0),
        ("M700 225H755", "#4CC9F0", "", 0, 0),
        ("M945 225H1000", "#4ADE9C", "", 0, 0),
        ("M510 75H455", "#B69CFF", "Forecast", 482, 65),
        ("M360 110V190", "#4CC9F0", "Selected server", 415, 155),
        ("M1095 190V75H700", "#B69CFF", "Resource history", 900, 65),
        ("M605 110V375H755", "#B69CFF", "Predicted pressure", 672, 395),
        ("M850 340V260", "#FFB454", "Activate or deactivate", 935, 305)
    ]
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1210 440" '
        'font-family="system-ui,sans-serif" text-anchor="middle">'
        '<style>.f{stroke-dasharray:7 7;animation:m 1s linear infinite}'
        '@keyframes m{to{stroke-dashoffset:-14}}'
        '@media(prefers-reduced-motion:reduce){.f{animation:none}.d{display:none}}</style>'
        '<rect width="1210" height="440" rx="14" fill="#111B30"/>'
    ]

    for number, (path, color, label, x, y) in enumerate(links):
        parts.append(
            f'<path class="f" d="{path}" fill="none" stroke="{color}" stroke-width="2"/>'
            f'<circle class="d" r="4.5" fill="{color}"><animateMotion dur="2.2s" '
            f'begin="{number * 0.2:.1f}s" repeatCount="indefinite" path="{path}"/></circle>'
        )
        if label:
            parts.append(f'<text x="{x}" y="{y}" fill="#93A4C3" font-size="12">{label}</text>')

    for x, y, title, detail, color in nodes:
        parts.append(
            f'<rect x="{x}" y="{y}" width="190" height="70" rx="11" fill="#1A2742" stroke="{color}" stroke-width="1.5"/>'
            f'<text x="{x + 95}" y="{y + 30}" fill="#F4F7FC" font-size="15" font-weight="600">{title}</text>'
            f'<text x="{x + 95}" y="{y + 51}" fill="#93A4C3" font-size="12">{detail}</text>'
        )

    return "".join(parts) + "</svg>"


def render_architecture():
    st.subheader("System architecture")
    st.caption("How requests, forecasts and scaling decisions move through the system.")

    encoded = base64.b64encode(architecture_svg().encode("utf-8")).decode("ascii")
    st.markdown(
        '<div style="overflow-x:auto">'
        f'<img src="data:image/svg+xml;base64,{encoded}" '
        'alt="Requests pass through the load balancer, engine and servers to metrics. '
        'GRU forecasts feed the DQN agent and resource manager." '
        'style="width:100%;min-width:850px"></div>',
        unsafe_allow_html=True
    )

    st.markdown("#### How the pipeline works")
    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.markdown("**Request processing**")
        st.write(
            "The workload generator creates requests. The selected algorithm "
            "routes each request to a server, and the simulation engine handles "
            "queues, execution, completion, and rejection."
        )
        st.markdown("**DQN routing**")
        st.write(
            "The GRU forecast is included in the DQN state. The trained DQN "
            "checkpoint selects an eligible server. It is not retrained during "
            "dashboard experiments."
        )

    with col2:
        st.markdown("**Scale out**")
        st.write(
            "Scale out activates an available standby server when predicted "
            "resource pressure exceeds the scale-out threshold. This adds "
            "processing capacity."
        )
        st.markdown("**Scale in**")
        st.write(
            "Scale in deactivates an eligible active standby server when "
            "predicted pressure falls below the scale-in threshold. A server "
            "cannot be deactivated while it has active or queued requests."
        )


# ---------------------------------------------------------
# OVERVIEW
# ---------------------------------------------------------

def render_overview():
    page_header("Performance overview", "Historical benchmark results and system architecture.")

    data = load_historical_results()

    if data.empty:
        st.warning("No historical comparison CSV was found in the results folder.")
        render_architecture()
        return

    if not {"algorithm", "scenario"}.issubset(data.columns):
        st.error("Historical results are missing algorithm or scenario columns.")
        return

    scenarios = sorted(data["scenario"].dropna().unique())
    scenario = st.selectbox(
        "Benchmark scenario",
        ["All scenarios"] + scenarios,
        key="overview_scenario"
    )

    filtered = data if scenario == "All scenarios" else data[data["scenario"] == scenario]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Benchmark records", len(filtered))
    col2.metric("Algorithms", filtered["algorithm"].nunique())
    col3.metric("Scenarios", filtered["scenario"].nunique())
    col4.metric("DQN records", int((filtered["algorithm"].str.lower() == "dqn").sum()))

    st.divider()
    st.subheader("Algorithm performance")
    st.caption("Bars show the mean of all matching runs, including runs with different settings.")

    groups = {
        "Response time": ["average_response_time", "p95_response_time"],
        "Delivery": ["throughput", "completion_rate_pct", "pending_rate_pct"],
        "Resources": [
            "average_cpu_utilization_pct",
            "average_memory_utilization_pct",
            "average_load_std_dev_pct"
        ]
    }

    for tab, metrics in zip(st.tabs(list(groups)), groups.values()):
        with tab:
            columns = st.columns(2)

            for index, metric in enumerate(metrics):
                with columns[index % 2]:
                    comparison_chart(filtered, metric, METRICS[metric], scenario)

    st.divider()
    render_architecture()


# ---------------------------------------------------------
# EXPERIMENT RESULT ANALYSIS
# ---------------------------------------------------------

def pareto_analysis(data, objectives):
    if data.empty or not objectives:
        return pd.DataFrame()

    valid = data.copy()

    for metric in objectives:
        valid[metric] = pd.to_numeric(valid[metric], errors="coerce")

    valid = valid.dropna(subset=objectives).reset_index(drop=True)

    if valid.empty:
        return valid

    # Flip maximised metrics so that lower is always better.
    scores = valid[objectives].copy()

    for metric in objectives:
        if metric not in MINIMIZE_METRICS:
            scores[metric] = -scores[metric]

    values = scores.to_numpy()
    valid["pareto_status"] = [
        "Dominated"
        if ((values <= row).all(axis=1) & (values < row).any(axis=1)).any()
        else "Non-dominated"
        for row in values
    ]

    return valid


def render_experiment_results(experiment):
    data = pd.DataFrame(experiment["metrics"])

    st.divider()
    st.header("Experiment results")
    st.caption(
        f"{experiment['scenario'].title()} workload, "
        f"{experiment['total_requests']:,} requests, "
        f"{len(experiment['algorithms'])} algorithms"
    )

    comparison_tab, scaling_tab, pareto_tab, raw_tab = st.tabs(
        ["Comparison", "AI and scaling", "Multi-objective", "Raw results"]
    )

    with comparison_tab:
        keys = [
            "average_response_time", "p95_response_time", "average_waiting_time",
            "throughput", "completion_rate_pct", "rejection_rate_pct",
            "pending_rate_pct", "average_cpu_utilization_pct",
            "average_memory_utilization_pct", "average_load_std_dev_pct"
        ]
        metric = st.selectbox(
            "Comparison metric",
            [key for key in keys if key in data.columns],
            format_func=METRICS.get,
            key="experiment_metric"
        )

        figure = go.Figure(go.Bar(
            x=data["algorithm"],
            y=data[metric],
            marker_color=[algorithm_color(name) for name in data["algorithm"]],
            text=[f"{value:.3f}" for value in data[metric]],
            textposition="outside",
            cliponaxis=False
        ))
        show_chart(figure, METRICS[metric], y_title=METRICS[metric])

        st.subheader("Full metrics table")
        st.dataframe(data, width="stretch", hide_index=True)
        st.download_button(
            "Download experiment CSV",
            data=data.to_csv(index=False).encode("utf-8"),
            file_name="experiment_results.csv",
            mime="text/csv",
            width="stretch"
        )

    with scaling_tab:
        st.subheader("AI and resource management")

        raw_results = experiment["raw_results"]
        selected_algorithm = st.selectbox("Algorithm", list(raw_results), key="ai_algorithm")
        raw = raw_results[selected_algorithm]

        if selected_algorithm == "DQN":
            st.info(
                "DQN used the trained checkpoint in inference mode. Its state "
                "builder uses server conditions, GRU forecasts, and incoming "
                "request features."
            )

        st.markdown("#### Server resource states")
        server_data = pd.DataFrame.from_dict(raw["server_states"], orient="index")
        server_data.index.name = "Server ID"
        st.dataframe(server_data, width="stretch")

        st.markdown("#### Scaling history")
        scaling_data = pd.DataFrame(raw["scaling_history"])

        if scaling_data.empty:
            st.info("No scaling decisions were recorded.")
        else:
            st.dataframe(scaling_data, width="stretch", hide_index=True)

            if "action" in scaling_data.columns:
                counts = scaling_data["action"].value_counts()
                figure = go.Figure(go.Bar(
                    x=counts.index.astype(str),
                    y=counts.values,
                    marker_color="#FFB454"
                ))
                show_chart(figure, "Scaling decisions", y_title="Count")

        st.caption(
            "Per-request DQN decisions and full GRU prediction histories are "
            "not currently returned by the simulation engine."
        )

    with pareto_tab:
        st.subheader("Pareto analysis")

        available = [
            key for key in METRICS
            if key in data.columns and key in MINIMIZE_METRICS | MAXIMIZE_METRICS
        ]
        defaults = [
            key for key in ["average_response_time", "completion_rate_pct", "throughput"]
            if key in available
        ]
        objectives = st.multiselect(
            "Objectives",
            available,
            default=defaults,
            format_func=METRICS.get
        )

        if not objectives:
            st.info("Select at least one objective.")
        else:
            pareto = pareto_analysis(data, objectives)

            if not pareto.empty:
                st.metric(
                    "Non-dominated algorithms",
                    int((pareto["pareto_status"] == "Non-dominated").sum())
                )
                st.dataframe(
                    pareto[["algorithm"] + objectives + ["pareto_status"]],
                    width="stretch",
                    hide_index=True
                )

            if not pareto.empty and len(objectives) >= 2:
                x_metric, y_metric = objectives[:2]
                figure = go.Figure()

                for status, color in [("Non-dominated", DQN_COLOR), ("Dominated", "#64748B")]:
                    subset = pareto[pareto["pareto_status"] == status]
                    figure.add_trace(go.Scatter(
                        x=subset[x_metric],
                        y=subset[y_metric],
                        mode="markers+text",
                        text=subset["algorithm"],
                        textposition="top center",
                        name=status,
                        marker=dict(size=12, color=color, line=dict(width=1, color="#F4F7FC"))
                    ))

                show_chart(
                    figure,
                    "Pareto objective space",
                    x_title=METRICS[x_metric],
                    y_title=METRICS[y_metric],
                    legend=True
                )

    with raw_tab:
        st.json({
            key: experiment[key]
            for key in [
                "scenario", "duration", "seed", "algorithms",
                "scaling_enabled", "total_requests"
            ]
        })


# ---------------------------------------------------------
# EXPERIMENT BUILDER
# ---------------------------------------------------------

def algorithm_card(slot, name, status, detail="", color="#93A4C3"):
    slot.markdown(
        f'<div class="algorithm-card"><div class="algorithm-name">{name}</div>'
        f'<div class="algorithm-status" style="color:{color}">{status}</div>'
        f'<div class="algorithm-status">{detail}</div></div>',
        unsafe_allow_html=True
    )


def render_experiments():
    page_header(
        "Experiment workspace",
        "Configure a workload, run selected algorithms, and inspect their results."
    )

    available = algorithm_registry.get_available_algorithms()

    # Outside the form so the spike and burst settings appear immediately.
    scenario = st.selectbox("Workload pattern", ["steady", "spike", "burst"], format_func=str.title)

    with st.form("experiment_configuration"):
        st.subheader("Workload")
        col1, col2, col3 = st.columns(3)

        duration = col1.number_input(
            "Duration (seconds)", min_value=300, max_value=43200, value=3600, step=300
        )
        arrival_rate = col2.number_input(
            "Normal arrival rate", min_value=0.01, max_value=10.0, value=0.5, step=0.05
        )
        seed = col3.number_input(
            "Random seed", min_value=0, max_value=1000000, value=42,
            help="The same workload is copied for each algorithm."
        )

        spike_rate, spike_start, spike_duration = 2.5, 1800, 120
        burst_rate, burst_start, burst_duration = 2.5, 1200, 600

        if scenario != "steady":
            label = scenario.title()
            start_default, length_default = (1800, 120) if scenario == "spike" else (1200, 600)

            st.subheader(f"{label} settings")
            a, b, c = st.columns(3)

            # Fixed limits: the form does not rerun while duration is edited.
            rate = a.number_input(f"{label} rate", min_value=0.01, max_value=20.0, value=2.5)
            start = b.number_input(
                f"{label} start (seconds)", min_value=0, max_value=43199, value=start_default
            )
            length = c.number_input(
                f"{label} duration (seconds)", min_value=1, max_value=43200, value=length_default
            )

            if scenario == "spike":
                spike_rate, spike_start, spike_duration = rate, start, length
            else:
                burst_rate, burst_start, burst_duration = rate, start, length

        st.divider()
        st.subheader("Algorithms")
        selected = st.multiselect(
            "Select algorithms",
            available,
            default=[n for n in ["Shortest Queue", "DQN", "Round Robin"] if n in available]
        )

        st.divider()
        st.subheader("Predictive scaling")
        scaling_enabled = st.checkbox("Enable GRU-based predictive scaling", value=False)

        a, b, c = st.columns(3)
        scale_out = a.number_input(
            "Scale-out threshold (%)", min_value=1.0, max_value=100.0, value=25.0,
            help="Above this predicted pressure, a standby server is activated."
        )
        scale_in = b.number_input(
            "Scale-in threshold (%)", min_value=0.0, max_value=99.0, value=15.0,
            help="Below this predicted pressure, an idle standby server can be deactivated."
        )
        cooldown = c.number_input(
            "Cooldown (seconds)", min_value=0, max_value=7200, value=600, step=60,
            help="Minimum time between successful scaling actions."
        )

        st.caption(
            "DQN uses GRU forecasts for its state even if predictive scaling is "
            "disabled. The scaling checkbox controls the resource manager."
        )

        submitted = st.form_submit_button("Run experiment", type="primary", width="stretch")

    if submitted:
        if not selected:
            st.error("Select at least one algorithm.")
        elif scaling_enabled and scale_in >= scale_out:
            st.error("Scale-in threshold must be lower than scale-out.")
        elif scenario != "steady" and (start >= duration or length > duration):
            st.error(f"{scenario.title()} start and duration must fit inside the run duration.")
        else:
            st.session_state["last_experiment"] = None
            st.subheader("Execution progress")

            overall_progress = st.progress(0.0)
            overall_label = st.empty()
            card_columns = st.columns(min(3, len(selected)))
            cards = {}

            for index, name in enumerate(selected):
                with card_columns[index % len(card_columns)]:
                    cards[name] = st.empty()
                    algorithm_card(cards[name], name, "Waiting to start")

            completed = set()

            def update_progress(name, status, progress, metrics):
                if status == "running":
                    overall = (selected.index(name) + progress) / len(selected)
                    algorithm_card(cards[name], name, f"Running, {progress * 100:.0f}%")
                else:
                    completed.add(name)
                    overall = len(completed) / len(selected)
                    detail = ""

                    if metrics:
                        detail = (
                            f"Response: {metrics.get('average_response_time', 0):.2f}s<br>"
                            f"Completion: {metrics.get('completion_rate_pct', 0):.2f}%"
                        )

                    algorithm_card(cards[name], name, "Completed", detail, "#4ADE9C")

                overall_progress.progress(min(overall, 1.0))
                overall_label.caption(f"{len(completed)} of {len(selected)} algorithms completed")

            try:
                experiment = run_experiment(
                    algorithms=selected,
                    scenario=scenario,
                    duration=int(duration),
                    arrival_rate=float(arrival_rate),
                    seed=int(seed),
                    enable_scaling=scaling_enabled,
                    scale_out_threshold=float(scale_out),
                    scale_in_threshold=float(scale_in),
                    scaling_cooldown=int(cooldown),
                    spike_rate=float(spike_rate),
                    spike_start=int(spike_start),
                    spike_duration=int(spike_duration),
                    burst_rate=float(burst_rate),
                    burst_start=int(burst_start),
                    burst_duration=int(burst_duration),
                    progress_callback=update_progress
                )

                st.session_state["last_experiment"] = experiment
                save_experiment(experiment)
                overall_progress.progress(1.0)
                overall_label.success("All simulations completed.")

            except Exception as error:
                st.error(f"Experiment failed: {error}")

    if st.session_state.get("last_experiment") is not None:
        render_experiment_results(st.session_state["last_experiment"])


# ---------------------------------------------------------
# HISTORICAL RESULTS
# ---------------------------------------------------------

def render_historical_results():
    page_header("Historical results", "Browse benchmark CSV files and saved dashboard experiments.")

    data = load_historical_results()

    if data.empty:
        st.info("No historical results yet. Run an experiment to create one.")
        return

    col1, col2 = st.columns(2)

    if "source_file" in data.columns:
        sources = sorted(data["source_file"].dropna().unique())
        source = col1.selectbox("Source", ["All sources"] + sources)

        if source != "All sources":
            data = data[data["source_file"] == source]

    if "scenario" in data.columns:
        scenarios = sorted(data["scenario"].dropna().unique())
        scenario = col2.selectbox("Scenario", ["All scenarios"] + scenarios)

        if scenario != "All scenarios":
            data = data[data["scenario"] == scenario]

    algorithms = sorted(data["algorithm"].dropna().unique())
    selected = st.multiselect("Algorithms", algorithms, default=algorithms)
    data = data[data["algorithm"].isin(selected)]

    st.metric("Displayed records", len(data))
    st.dataframe(data, width="stretch", hide_index=True)
    st.download_button(
        "Export filtered results",
        data=data.to_csv(index=False).encode("utf-8"),
        file_name="historical_results.csv",
        mime="text/csv",
        width="stretch"
    )

    st.divider()
    st.subheader("Historical metric comparison")

    keys = [key for key in METRICS if key in data.columns]

    if keys:
        metric = st.selectbox("Metric", keys, format_func=METRICS.get, key="historical_metric")
        comparison_chart(data, metric, METRICS[metric], scenario="All scenarios")


# ---------------------------------------------------------
# PAGE ROUTER
# ---------------------------------------------------------

if page == "Overview":
    render_overview()
elif page == "Experiments":
    render_experiments()
elif page == "Historical Results":
    render_historical_results()