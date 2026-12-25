"""The fleet page: one request at a time through the real router and the real pool.

Every placement here is made by the shipped algorithm against the engine's own
candidate list, and every figure under a machine is read off that machine's live
state. Nothing on this page is a mock.
"""

import html
import os

import streamlit as st

import dashboard.experiment_runner as er
from dashboard import ui
from simulation.historical_data_loader import HistoricalDataLoader
from simulation.request import Request
from simulation.simulation_engine import SimulationEngine

STEP_SECONDS = 1.0

# How long a request takes to travel from the balancer to the machine it was
# given, in seconds. The destination is marked when the request arrives.
FLIGHT_SECONDS = float(os.environ.get("FLEET_FLIGHT_SECONDS", "1.1"))

BACKGROUND = ui.BACKGROUND
INK = ui.INK
BODY = ui.BODY
MUTED = ui.MUTED
HAIRLINE = ui.HAIRLINE
ACCENT = ui.ACCENT
GOOD = ui.GOOD
BAD = ui.BAD
OURS = ui.OURS


class Fleet:
    """A live pool: real engine, real router, one request at a time."""

    def __init__(self, router, seed_start=None):
        loader = HistoricalDataLoader(er.DATA_PATH)
        predictor = er.get_predictor()
        algorithm = er.create_algorithm(router)

        self.engine = SimulationEngine(
            historical_loader=loader,
            algorithm=algorithm,
            requests=[],
            start_timestamp=seed_start,
            resource_manager=None,
            standby_server_count=er.STANDBY_SERVER_COUNT,
            predictor=predictor,
            include_standby_servers=True,
            placement_cap=2.0,
            cold_start_seconds=60.0,
            network_delay=0.1,
        )

        if hasattr(algorithm, "set_pool"):
            algorithm.set_pool(self.engine.servers)

        algorithm.on_simulation_start(
            servers=self.engine.servers,
            predictor=predictor if getattr(algorithm, "uses_forecast", False) else None,
            start_timestamp=self.engine.start_timestamp,
        )

        self.router = router
        self.next_id = 1
        self.log = []

    def step(self, seconds=STEP_SECONDS):
        engine = self.engine
        engine.current_time += seconds
        engine.advance_all_servers(seconds)
        engine.process_completions()
        engine.process_queued_requests()

    def submit(self, request_type, cpu, memory_mb, execution_time, count):
        engine = self.engine
        placements = []

        for _ in range(max(1, int(count))):
            self.step()

            request = Request(
                request_id=self.next_id,
                arrival_time=engine.current_time,
                cpu_demand_pct=float(cpu),
                memory_demand_kb=float(memory_mb) * 1024.0,
                execution_time=float(execution_time),
                request_type=request_type,
            )
            request.network_delay = engine.network_delay
            self.next_id += 1

            candidates = engine.get_routing_candidates(request)
            chosen = engine.algorithm.select_server(request, candidates)

            if chosen is None:
                placements.append({
                    "machine": None,
                    "status": "rejected",
                    "reason": "no machine could be offered for this request",
                })
                continue

            chosen.note_assignment(engine.start_timestamp + engine.current_time)
            engine.total_assigned += 1

            if chosen.can_accept(request):
                chosen.start_request(request, engine.current_time)
                placements.append({
                    "machine": chosen.vm_id,
                    "status": "started",
                    "reason": "",
                })
            else:
                free_memory_mb = chosen.get_available_memory_kb() / 1024.0
                free_cpu = chosen.get_available_cpu_pct()
                if request.memory_demand_kb / 1024.0 > free_memory_mb:
                    reason = (
                        f"memory: needs {memory_mb:.0f} MB, "
                        f"{free_memory_mb:.0f} MB free"
                    )
                elif request.cpu_demand_pct > free_cpu:
                    reason = (
                        f"CPU: needs {request.cpu_demand_pct:.0f}%, "
                        f"{free_cpu:.0f}% free"
                    )
                else:
                    reason = "at its concurrency limit"
                chosen.enqueue_request(request)
                placements.append({
                    "machine": chosen.vm_id,
                    "status": "queued",
                    "reason": reason,
                })

        self.log = placements
        return placements

    def machines(self):
        rows = []
        for vm_id in sorted(self.engine.servers):
            server = self.engine.servers[vm_id]
            if not server.is_active:
                continue
            rows.append({
                "vm": vm_id,
                "capacity": (server.historical_state["cpu_capacity_mhz"] or 0.0) / 1000.0,
                "cpu": server.get_effective_cpu_usage() or 0.0,
                "memory": server.get_effective_memory_usage_pct() or 0.0,
                "queue": len(server.active_requests) + len(server.request_queue),
                "running": len(server.active_requests),
                "available": bool(server.is_available),
            })
        return rows


def _tile(machine, chosen, status):
    x = machine["x"]
    y = machine["y"]
    stroke = HAIRLINE
    width = 1.0
    fill = "#141F35"

    cpu_width = max(2.0, min(1.0, machine["cpu"] / 100.0) * 138.0)
    mem_width = max(2.0, min(1.0, machine["memory"] / 100.0) * 138.0)
    queue_colour = BAD if machine["queue"] >= 5 else (GOOD if machine["queue"] == 0 else INK)

    parts = [
        f'<rect x="{x}" y="{y}" width="240" height="140" rx="3" '
        f'fill="{fill}" stroke="{stroke}" stroke-width="{width}"/>',
        f'<text x="{x + 14}" y="{y + 30}" fill="{INK}" font-size="19" '
        f'font-weight="600" font-family="IBM Plex Mono, monospace">VM {machine["vm"]}</text>',
        f'<text x="{x + 226}" y="{y + 30}" fill="{MUTED}" font-size="13" '
        f'text-anchor="end">{machine["capacity"]:.1f} GHz</text>',
        # utilisation bars
        f'<rect x="{x + 14}" y="{y + 46}" width="138" height="6" fill="#1B2740"/>',
        f'<rect x="{x + 14}" y="{y + 46}" width="{cpu_width:.0f}" height="6" fill="{ACCENT}"/>',
        f'<text x="{x + 226}" y="{y + 53}" fill="{BODY}" font-size="13" text-anchor="end">CPU {machine["cpu"]:.0f}%</text>',
        f'<rect x="{x + 14}" y="{y + 64}" width="138" height="6" fill="#1B2740"/>',
        f'<rect x="{x + 14}" y="{y + 64}" width="{mem_width:.0f}" height="6" fill="{OURS}"/>',
        f'<text x="{x + 226}" y="{y + 71}" fill="{BODY}" font-size="13" text-anchor="end">MEM {machine["memory"]:.0f}%</text>',
        # queue
        f'<text x="{x + 14}" y="{y + 116}" fill="{MUTED}" font-size="12">queue</text>',
        f'<text x="{x + 68}" y="{y + 122}" fill="{queue_colour}" font-size="30" '
        f'font-weight="600" font-family="IBM Plex Mono, monospace">{machine["queue"]}</text>',
        f'<text x="{x + 226}" y="{y + 116}" fill="{MUTED}" font-size="12" '
        f'text-anchor="end">{machine["running"]} running</text>',
    ]

    if chosen:
        label = "receiving" if status != "queued" else "queued here"
        colour = BAD if status == "queued" else ACCENT
        parts.append(
            f'<rect x="{x}" y="{y}" width="240" height="140" rx="3" fill="none" '
            f'stroke="{colour}" stroke-width="2.4" opacity="0">'
            f'<animate attributeName="opacity" from="0" to="1" begin="{FLIGHT_SECONDS}s" '
            f'dur="0.01s" fill="freeze"/></rect>'
        )
        parts.append(
            f'<text x="{x + 14}" y="{y + 134}" fill="{colour}" font-size="13" '
            f'font-weight="600" opacity="0">{label}'
            f'<animate attributeName="opacity" from="0" to="1" begin="{FLIGHT_SECONDS}s" '
            f'dur="0.01s" fill="freeze"/></text>'
        )

    return "".join(parts)


def render(machines, flight, router, size=(1560, 700)):
    """The pool as one drawing: the balancer on the left, the fleet on the right."""
    width, height = size
    cols = 5
    origin_x, origin_y = 300, 30
    step_x, step_y = 252, 168

    for index, machine in enumerate(machines):
        machine["x"] = origin_x + (index % cols) * step_x
        machine["y"] = origin_y + (index // cols) * step_y

    chosen_id = flight["machine"] if flight else None
    status = flight["status"] if flight else ""

    parts = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" '
        f'preserveAspectRatio="xMidYMid meet" style="max-height:760px">',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="{BACKGROUND}"/>',
        # balancer
        f'<rect x="24" y="270" width="210" height="160" rx="3" fill="#182944" '
        f'stroke="{OURS}" stroke-width="1.6"/>',
        f'<text x="129" y="312" fill="{INK}" font-size="19" font-weight="600" '
        f'text-anchor="middle">Load balancer</text>',
        f'<text x="129" y="338" fill="{MUTED}" font-size="13" text-anchor="middle">'
        f'{html.escape(router)}</text>',
        f'<text x="129" y="378" fill="{BODY}" font-size="13" text-anchor="middle">'
        f'candidate list from</text>',
        f'<text x="129" y="398" fill="{BODY}" font-size="13" text-anchor="middle">'
        f'the engine</text>',
    ]

    for machine in machines:
        parts.append(_tile(machine, machine["vm"] == chosen_id, status))

    # the flight, drawn over the fleet so no tile can hide it
    if flight and chosen_id is not None:
        target = next(m for m in machines if m["vm"] == chosen_id)
        x1, y1 = 234, 350
        x2, y2 = target["x"] + 120, target["y"] + 70
        parts.append(
            f'<path d="M {x1} {y1} C {x1 + 60} {y1}, {x2 - 90} {y2}, {x2} {y2}" '
            f'fill="none" stroke="{ACCENT}" stroke-width="2" stroke-dasharray="7 7" '
            f'opacity="0.55"/>'
        )
        parts.append(
            f'<circle r="8" fill="{ACCENT}">'
            f'<animateMotion dur="{FLIGHT_SECONDS}s" fill="freeze" '
            f'path="M {x1} {y1} C {x1 + 60} {y1}, {x2 - 90} {y2}, {x2} {y2}"/>'
            f'</circle>'
        )
        parts.append(
            f'<circle r="16" fill="{ACCENT}" opacity="0.22">'
            f'<animateMotion dur="{FLIGHT_SECONDS}s" fill="freeze" '
            f'path="M {x1} {y1} C {x1 + 60} {y1}, {x2 - 90} {y2}, {x2} {y2}"/>'
            f'</circle>'
        )


    parts.append("</svg>")
    return "".join(parts)


def page_fleet():
    st.title("Send a request")

    ui.lede(
        "One request at a time through the real router and the real pool. The "
        "machine a request travels to is the machine the chosen router picked "
        "from the engine's candidate list, and the figures under each machine are "
        "that machine's live state."
    )

    left, right = st.columns([1.15, 1], vertical_alignment="bottom")

    with left:
        router = st.selectbox("Router", runs_router_names(), key="fleet_router")

    with right:
        count = st.slider("Requests to send", 1, 20, 1, key="fleet_count")

    row1, row2, row3 = st.columns(3)

    with row1:
        request_type = st.selectbox(
            "Request class",
            list(REQUEST_CLASSES),
            key="fleet_class",
        )

    with row2:
        cpu = st.slider("CPU demand (% of a machine)", 1, 60, 18, key="fleet_cpu")

    with row3:
        memory_mb = st.slider("Memory demand (MB)", 20, 4000, 400, step=20, key="fleet_mem")

    row4, row5 = st.columns([1, 3])

    with row4:
        execution_time = st.slider(
            "Execution time (s)", 1.0, 60.0, 12.0, step=0.5, key="fleet_exec"
        )

    with row5:
        st.markdown(
            f'<div style="color:{MUTED};font-size:.9rem;padding-bottom:.5rem">'
            f"Class ranges: light 2-8% CPU, 50-150 MB, 2-8 s &nbsp;·&nbsp; "
            f"medium 8-20%, 150-400 MB, 8-20 s &nbsp;·&nbsp; "
            f"heavy 20-40%, 400-1000 MB, 20-45 s &nbsp;·&nbsp; "
            f"io 4-12%, 300-700 MB, 10-25 s &nbsp;·&nbsp; "
            f"compute 25-45%, 100-250 MB, 15-35 s</div>",
            unsafe_allow_html=True,
        )

    key = f"{router}"
    if st.session_state.get("fleet_key") != key:
        st.session_state["fleet"] = Fleet(router)
        st.session_state["fleet_key"] = key
        st.session_state["fleet_flight"] = None

    fleet = st.session_state["fleet"]

    if st.button("Send request" if count == 1 else f"Send {count} requests", type="primary"):
        placements = fleet.submit(request_type, cpu, memory_mb, execution_time, count)
        st.session_state["fleet_flight"] = placements[-1]
        st.session_state["fleet_log"] = placements

    flight = st.session_state.get("fleet_flight")

    machines = fleet.machines()
    st.markdown(
        render(machines, flight, router),
        unsafe_allow_html=True,
    )

    if flight:
        if flight["machine"] is None:
            ui.claim(
                f"<strong>No machine took the request.</strong> {flight['reason']}.",
                warn=True,
            )
        elif flight["status"] == "queued":
            ui.claim(
                f"<strong>VM {flight['machine']} could not start it, so the request "
                f"is queued there.</strong> {flight['reason']}.",
                warn=True,
            )
        else:
            ui.claim(
                f"<strong>VM {flight['machine']} took the request</strong> and is "
                f"running it now."
            )

    log = st.session_state.get("fleet_log") or []

    if len(log) > 1:
        ui.section("Where the requests went")
        rows = []
        for index, placement in enumerate(log, start=1):
            rows.append({
                "cells": [
                    str(index),
                    f"VM {placement['machine']}" if placement["machine"] is not None else "none",
                    placement["status"],
                    placement["reason"] or "started on arrival",
                ],
                "css": "",
                "best_col": None,
            })
        ui.table(
            ["#", "Machine", "Result", "Why"],
            rows,
            
        )

    ui.note(
        "Three standby machines are switched off in this view: the pool is fixed, "
        "so nothing scales. The clock advances one second per request sent, which "
        "is why work finishes and queues drain as you send."
    )


def runs_router_names():
    import dashboard.runs as runs
    return runs.ALGORITHMS


REQUEST_CLASSES = ["light", "medium", "heavy", "io", "compute"]
