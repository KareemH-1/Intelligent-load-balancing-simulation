"""The live request page: requests through the real router, one flight at a time.

Every placement here is made by the shipped algorithm against the engine's own
candidate list, and every figure under a machine is read off that machine's live
state. Nothing on this page is a mock.
"""

import html
import math
import os

import streamlit as st

import dashboard.experiment_runner as er
from dashboard import ui
from simulation.historical_data_loader import HistoricalDataLoader
from simulation.request import Request
from simulation.simulation_engine import SimulationEngine

STEP_SECONDS = 1.0

LEG_IN = 0.55
BEAT = 0.30
LEG_OUT = 0.95
SETTLE = 0.20
PERIOD = LEG_IN + BEAT + LEG_OUT + SETTLE
SCALE = float(os.environ.get("FLEET_TIMING_SCALE", "1.0"))

BACKGROUND = ui.BACKGROUND
INK = ui.INK
BODY = ui.BODY
MUTED = ui.MUTED
HAIRLINE = ui.HAIRLINE
ACCENT = ui.ACCENT
GOOD = ui.GOOD
BAD = ui.BAD
OURS = ui.OURS


def _s(value):
    """Seconds on the page's timeline."""
    return round(value * SCALE, 3)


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

    def state(self):
        return {
            vm_id: (
                len(server.active_requests) + len(server.request_queue),
                server.get_effective_cpu_usage() or 0.0,
                server.get_effective_memory_usage_pct() or 0.0,
            )
            for vm_id, server in self.engine.servers.items()
            if server.is_active
        }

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
            number = self.next_id
            self.next_id += 1

            candidates = engine.get_routing_candidates(request)
            chosen = engine.algorithm.select_server(request, candidates)

            if chosen is None:
                placements.append({
                    "number": number,
                    "machine": None,
                    "status": "rejected",
                    "reason": "no machine could be offered for this request",
                })
                continue

            chosen.note_assignment(engine.start_timestamp + engine.current_time)
            engine.total_assigned += 1

            if chosen.can_accept(request):
                chosen.start_request(request, engine.current_time)
                status, reason = "started", ""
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
                status = "queued"

            placements.append({
                "number": number,
                "machine": chosen.vm_id,
                "status": status,
                "reason": reason,
                "queue": len(chosen.active_requests) + len(chosen.request_queue),
                "cpu": chosen.get_effective_cpu_usage() or 0.0,
                "memory": chosen.get_effective_memory_usage_pct() or 0.0,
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
            })
        return rows


def _route(points, radius=13.0):
    """A path that runs the gutters, with rounded corners, plus a sampler on it.

    Returns (path_d, sample) where sample(t) gives the point a fraction t along
    the path by arc length, so a packet moves at a steady speed round the turns.
    """
    pts = []
    for point in points:
        if not pts or abs(point[0] - pts[-1][0]) > 1e-6 or abs(point[1] - pts[-1][1]) > 1e-6:
            pts.append((float(point[0]), float(point[1])))
    if len(pts) < 2:
        return f"M {pts[0][0]:.1f} {pts[0][1]:.1f}", (lambda t: pts[0])

    commands = [f"M {pts[0][0]:.1f} {pts[0][1]:.1f}"]
    segments = []
    current = pts[0]

    for index in range(1, len(pts) - 1):
        previous, corner, following = pts[index - 1], pts[index], pts[index + 1]
        v1 = (corner[0] - previous[0], corner[1] - previous[1])
        v2 = (following[0] - corner[0], following[1] - corner[1])
        l1, l2 = math.hypot(*v1), math.hypot(*v2)
        if l1 < 1e-6 or l2 < 1e-6:
            continue
        cut = min(radius, l1 / 2.0, l2 / 2.0)
        a = (corner[0] - v1[0] / l1 * cut, corner[1] - v1[1] / l1 * cut)
        b = (corner[0] + v2[0] / l2 * cut, corner[1] + v2[1] / l2 * cut)
        segments.append(("line", (current, a)))
        segments.append(("quad", (a, corner, b)))
        commands.append(f"L {a[0]:.1f} {a[1]:.1f}")
        commands.append(f"Q {corner[0]:.1f} {corner[1]:.1f} {b[0]:.1f} {b[1]:.1f}")
        current = b

    segments.append(("line", (current, pts[-1])))
    commands.append(f"L {pts[-1][0]:.1f} {pts[-1][1]:.1f}")

    lengths = []
    for kind, data in segments:
        if kind == "line":
            a, b = data
            lengths.append(math.hypot(b[0] - a[0], b[1] - a[1]))
        else:
            a, c, b = data
            running = 0.0
            last = a
            for step in range(1, 13):
                t = step / 12.0
                u = 1.0 - t
                point = (
                    u * u * a[0] + 2 * u * t * c[0] + t * t * b[0],
                    u * u * a[1] + 2 * u * t * c[1] + t * t * b[1],
                )
                running += math.hypot(point[0] - last[0], point[1] - last[1])
                last = point
            lengths.append(running)

    cumulative = [0.0]
    for length in lengths:
        cumulative.append(cumulative[-1] + length)
    total_length = cumulative[-1] or 1.0

    def sample(t):
        distance = max(0.0, min(1.0, t)) * total_length
        for index, (kind, data) in enumerate(segments):
            if distance <= cumulative[index + 1] or index == len(segments) - 1:
                local = (distance - cumulative[index]) / (lengths[index] or 1.0)
                local = max(0.0, min(1.0, local))
                if kind == "line":
                    a, b = data
                    return (a[0] + (b[0] - a[0]) * local, a[1] + (b[1] - a[1]) * local)
                a, c, b = data
                u = 1.0 - local
                return (
                    u * u * a[0] + 2 * u * local * c[0] + local * local * b[0],
                    u * u * a[1] + 2 * u * local * c[1] + local * local * b[1],
                )
        return pts[-1]

    return " ".join(commands), sample


def _series(x, y, size, weight, colour, steps, anchor="start"):
    """A number that steps to a new value at known moments (absolute seconds)."""
    out = []
    for start, end, text in steps:
        animation = f"animation: show 0.001s linear {start:.3f}s both"
        if end is not None:
            animation += f", hide 0.001s linear {end:.3f}s both"
        out.append(
            f'<text x="{x}" y="{y}" fill="{colour}" font-size="{size}" '
            f'font-weight="{weight}" text-anchor="{anchor}" opacity="0" '
            f'font-family="IBM Plex Mono, monospace" style="{animation}">{text}</text>'
        )
    return "".join(out)


def _bar(name, x, y, colour, steps, total):
    """A utilisation bar that grows at known moments."""
    frames = []
    for moment, width in steps:
        frames.append(f"{100.0 * moment / total:.2f}% {{ width: {width:.0f}px }}")
    if len(steps) == 1:
        frames.append(f"100% {{ width: {steps[0][1]:.0f}px }}")
    return (
        f'<rect x="{x}" y="{y}" width="{steps[0][1]:.0f}" height="6" fill="{colour}" '
        f'style="animation: {name} {total:.3f}s linear both"/>'
    ), " ".join(frames)


def render(machines, placements, router, baseline, size=(1620, 720)):
    """The pool as one drawing, with a burst played as a sequence of flights.

    Every animation is CSS with an absolute delay, so the timeline starts when
    the drawing is inserted rather than at the document's own zero.
    """
    width, height = size
    cols = 5
    origin_x, origin_y = 364, 40
    step_x, step_y = 248, 168

    for index, machine in enumerate(machines):
        machine["x"] = origin_x + (index % cols) * step_x
        machine["y"] = origin_y + (index // cols) * step_y

    placements = placements or []
    events = {}
    timeline_end = 0.0

    # Nothing starts in the same frame the drawing is inserted.
    lead = 0.2

    for index, placement in enumerate(placements):
        arrival = _s(index * PERIOD + LEG_IN + BEAT + LEG_OUT) + lead
        placement["arrival"] = arrival
        timeline_end = max(timeline_end, arrival)
        if placement["machine"] is not None:
            events.setdefault(placement["machine"], []).append((arrival, placement))

    total = timeline_end + 1.4
    frames = []

    parts = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" '
        f'preserveAspectRatio="xMidYMid meet" style="max-height:780px">',
        f'<defs><radialGradient id="glow">'
        f'<stop offset="0%" stop-color="{ACCENT}" stop-opacity="0.55"/>'
        f'<stop offset="100%" stop-color="{ACCENT}" stop-opacity="0"/>'
        f'</radialGradient></defs>',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="{BACKGROUND}"/>',
        f'<circle cx="160" cy="96" r="7" fill="none" stroke="{MUTED}" stroke-width="1.4"/>',
        f'<text x="160" y="76" fill="{MUTED}" font-size="13" text-anchor="middle">incoming</text>',
        f'<line x1="160" y1="104" x2="160" y2="252" stroke="{HAIRLINE}" stroke-width="1.4" '
        f'stroke-dasharray="4 6"/>',
        f'<rect x="24" y="258" width="272" height="176" rx="3" fill="#16233A" '
        f'stroke="{OURS}" stroke-width="1.4"/>',
        f'<text x="160" y="300" fill="{INK}" font-size="20" font-weight="600" '
        f'text-anchor="middle">Load balancer</text>',
        f'<text x="160" y="326" fill="{MUTED}" font-size="14" text-anchor="middle">'
        f'{html.escape(router)}</text>',
        f'<text x="160" y="368" fill="{BODY}" font-size="13" text-anchor="middle">'
        f'candidate list</text>',
        f'<text x="160" y="388" fill="{BODY}" font-size="13" text-anchor="middle">'
        f'from the engine</text>',
    ]

    for machine in machines:
        vm = machine["vm"]
        x, y = machine["x"], machine["y"]
        base_queue, base_cpu, base_memory = baseline.get(
            vm, (machine["queue"], machine["cpu"], machine["memory"])
        )

        queue_steps = [(0.0, base_queue, str(base_queue))]
        cpu_steps = [(0.0, base_cpu, f"{base_cpu:.0f}%")]
        mem_steps = [(0.0, base_memory, f"{base_memory:.0f}%")]
        bar_cpu = [(0.0, max(2.0, min(1.0, base_cpu / 100.0) * 150.0))]
        bar_mem = [(0.0, max(2.0, min(1.0, base_memory / 100.0) * 150.0))]

        for arrival, placement in events.get(vm, []):
            queue_steps.append((arrival, placement["queue"], str(placement["queue"])))
            cpu_steps.append((arrival, placement["cpu"], f"{placement['cpu']:.0f}%"))
            mem_steps.append((arrival, placement["memory"], f"{placement['memory']:.0f}%"))
            bar_cpu.append((arrival, max(2.0, min(1.0, placement["cpu"] / 100.0) * 150.0)))
            bar_mem.append((arrival, max(2.0, min(1.0, placement["memory"] / 100.0) * 150.0)))

        def closed(steps):
            out = []
            for position, step in enumerate(steps):
                end = steps[position + 1][0] if position + 1 < len(steps) else None
                out.append((step[0], end, step[2]))
            return out

        cpu_bar, cpu_frames = _bar(f"cpu{vm}", x + 14, y + 44, ACCENT, bar_cpu, total)
        mem_bar, mem_frames = _bar(f"mem{vm}", x + 14, y + 62, OURS, bar_mem, total)
        frames.append(f"@keyframes cpu{vm} {{ {cpu_frames} }}")
        frames.append(f"@keyframes mem{vm} {{ {mem_frames} }}")

        parts.append(
            f'<rect x="{x}" y="{y}" width="232" height="140" rx="3" fill="#131E32" '
            f'stroke="{HAIRLINE}" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{x + 14}" y="{y + 28}" fill="{INK}" font-size="17" '
            f'font-weight="600" font-family="IBM Plex Mono, monospace">VM {vm}</text>'
        )
        parts.append(
            f'<text x="{x + 218}" y="{y + 28}" fill="{MUTED}" font-size="12" '
            f'text-anchor="end">{machine["capacity"]:.1f} GHz</text>'
        )
        parts.append(f'<rect x="{x + 14}" y="{y + 44}" width="150" height="6" fill="#1B2740"/>')
        parts.append(cpu_bar)
        parts.append(_series(x + 218, y + 51, 13, 500, INK, closed(cpu_steps), anchor="end"))
        parts.append(f'<rect x="{x + 14}" y="{y + 62}" width="150" height="6" fill="#1B2740"/>')
        parts.append(mem_bar)
        parts.append(_series(x + 218, y + 69, 13, 500, INK, closed(mem_steps), anchor="end"))
        parts.append(
            f'<text x="{x + 14}" y="{y + 118}" fill="{MUTED}" font-size="11" '
            f'letter-spacing="0.06em">QUEUE</text>'
        )
        parts.append(_series(x + 62, y + 121, 17, 600, INK, closed(queue_steps)))
        parts.append(
            f'<text x="{x + 218}" y="{y + 118}" fill="{MUTED}" font-size="11" '
            f'text-anchor="end">{machine["running"]} running</text>'
        )

        for arrival, placement in events.get(vm, []):
            colour = BAD if placement["status"] == "queued" else ACCENT
            label = "queued here" if placement["status"] == "queued" else "receiving"
            style = (
                f"animation: flash 1.6s ease-out {arrival:.3f}s both"
            )
            parts.append(
                f'<rect x="{x}" y="{y}" width="232" height="140" rx="3" fill="none" '
                f'stroke="{colour}" stroke-width="2.2" opacity="0" style="{style}"/>'
            )
            parts.append(
                f'<text x="{x + 14}" y="{y + 136}" fill="{colour}" font-size="12" '
                f'font-weight="600" opacity="0" style="{style}">'
                f'#{placement["number"]} {label}</text>'
            )

    for index, placement in enumerate(placements):
        if placement["machine"] is None:
            continue
        target = next(m for m in machines if m["vm"] == placement["machine"])
        start = _s(index * PERIOD) + lead
        out_start = _s(index * PERIOD + LEG_IN + BEAT) + lead
        number = placement["number"]

        x_in, y_in = 160, 104
        y_balancer_top = 258
        x_balancer_edge = 296
        y_balancer_mid = 346
        trunk_x = 312
        tile_cx = target["x"] + 116
        tile_top = target["y"]
        gutter_y = tile_top - 16

        legs = (
            ("in", [(x_in, y_in), (x_in, y_balancer_top)], start, _s(LEG_IN)),
            (
                "out",
                [
                    (x_balancer_edge, y_balancer_mid),
                    (trunk_x, y_balancer_mid),
                    (trunk_x, gutter_y),
                    (tile_cx, gutter_y),
                    (tile_cx, tile_top),
                ],
                out_start,
                _s(LEG_OUT),
            ),
        )

        for name, points, begin, duration in legs:
            # the line, drawn behind the packet as it travels
            path, sample = _route(points)

            parts.append(
                f'<path d="{path}" fill="none" stroke="{ACCENT}" stroke-width="1.8" '
                f'opacity="0.55" pathLength="1" stroke-dasharray="1 1" '
                f'stroke-dashoffset="1" '
                f'style="animation: draw {duration:.3f}s cubic-bezier(.42,0,.2,1) '
                f'{begin:.3f}s both, fadepath 0.7s ease-out '
                f'{begin + duration + 0.15:.3f}s both"/>'
            )

            keyframes = []
            steps = 12
            for step in range(steps + 1):
                t = step / steps
                ease = t * t * (3 - 2 * t)
                px, py = sample(ease)
                keyframes.append(f"{100.0 * t:.1f}% {{ transform: translate({px:.1f}px, {py:.1f}px) }}")
            name_key = f"fly{index}{name}"
            frames.append(f"@keyframes {name_key} {{ {' '.join(keyframes)} }}")

            parts.append(
                f'<g opacity="0" style="animation: {name_key} {duration:.3f}s linear '
                f'{begin:.3f}s both, packet {duration:.3f}s linear {begin:.3f}s both">'
                f'<circle cx="0" cy="0" r="26" fill="url(#glow)"/>'
                f'<circle cx="0" cy="0" r="9" fill="{ACCENT}"/>'
                f'<circle cx="0" cy="0" r="9" fill="none" stroke="#FFFFFF" '
                f'stroke-opacity="0.45" stroke-width="1.2"/>'
                f'<rect x="14" y="-11" width="32" height="21" rx="3" fill="#0B1220" '
                f'stroke="{ACCENT}" stroke-width="1.2"/>'
                f'<text x="30" y="0" fill="{INK}" font-size="12.5" font-weight="600" '
                f'text-anchor="middle" dominant-baseline="central" '
                f'font-family="IBM Plex Mono, monospace">{number}</text></g>'
            )

        parts.append(
            f'<rect x="24" y="258" width="272" height="176" rx="3" fill="none" '
            f'stroke="{ACCENT}" stroke-width="2" opacity="0" '
            f'style="animation: beat {_s(BEAT):.3f}s ease-in-out '
            f'{_s(index * PERIOD + LEG_IN):.3f}s both"/>'
        )

    style = (
        "<style>"
        "@keyframes show { from { opacity: 0 } to { opacity: 1 } }"
        "@keyframes hide { from { opacity: 1 } to { opacity: 0 } }"
        "@keyframes draw { from { stroke-dashoffset: 1 } to { stroke-dashoffset: 0 } }"
        "@keyframes fadepath { from { opacity: 0.55 } to { opacity: 0 } }"
        "@keyframes packet { 0% { opacity: 0 } 10% { opacity: 1 } 88% { opacity: 1 } 100% { opacity: 0 } }"
        "@keyframes flash { 0% { opacity: 0 } 3% { opacity: 1 } 60% { opacity: 1 } 100% { opacity: 0 } }"
        "@keyframes beat { 0% { opacity: 0 } 50% { opacity: 0.85 } 100% { opacity: 0 } }"
        + "".join(frames)
        + "</style>"
    )

    parts.insert(1, style)
    parts.append("</svg>")
    return "".join(parts), total


def _reveal_after(html_text, seconds):
    """Page furniture that waits until the drawing has played that far."""
    st.markdown(
        "<style>@keyframes claimin { from { opacity: 0 } to { opacity: 1 } }</style>"
        f'<div style="opacity:0;'
        f'animation: claimin 0.001s linear {seconds:.3f}s both">{html_text}</div>',
        unsafe_allow_html=True,
    )


def _claim_after(text, seconds, warn=False):
    """The claim line, revealed once the drawing has played that far."""
    css = "claim warn" if warn else "claim"
    _reveal_after(f'<div class="{css}">{text}</div>', seconds)


def _table(headers, rows):
    """The log table, same markup the rest of the site uses."""
    head = "".join(
        f'<th class="">{html.escape(str(header))}</th>' for header in headers
    )
    body = []
    for row in rows:
        cells = []
        for cell in row["cells"]:
            cells.append(f'<td class="">{cell}</td>')
        body.append(f'<tr class="">{"".join(cells)}</tr>')
    return (
        f'<table class="grid"><thead><tr>{head}</tr></thead>'
        f'<tbody>{"".join(body)}</tbody></table>'
    )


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
        router = st.selectbox("Router", router_names(), key="fleet_router")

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
            f'<div style="color:{MUTED};font-size:.9rem;padding:.6rem 0 .2rem">'
            f"Class ranges: light 2-8% CPU, 50-150 MB, 2-8 s &nbsp;·&nbsp; "
            f"medium 8-20%, 150-400 MB, 8-20 s &nbsp;·&nbsp; "
            f"heavy 20-40%, 400-1000 MB, 20-45 s &nbsp;·&nbsp; "
            f"io 4-12%, 300-700 MB, 10-25 s &nbsp;·&nbsp; "
            f"compute 25-45%, 100-250 MB, 15-35 s</div>",
            unsafe_allow_html=True,
        )

    if st.session_state.get("fleet_key") != router:
        st.session_state["fleet"] = Fleet(router)
        st.session_state["fleet_key"] = router
        st.session_state["fleet_flight"] = []
        st.session_state["fleet_baseline"] = st.session_state["fleet"].state()

    fleet = st.session_state["fleet"]

    if st.button("Send request" if count == 1 else f"Send {count} requests", type="primary"):
        st.session_state["fleet_baseline"] = fleet.state()
        placements = fleet.submit(request_type, cpu, memory_mb, execution_time, count)
        st.session_state["fleet_flight"] = placements
        st.session_state["fleet_log"] = placements

    placements = st.session_state.get("fleet_flight") or []
    baseline = st.session_state.get("fleet_baseline") or {}

    svg, total = render(fleet.machines(), placements, router, baseline)
    st.markdown(svg, unsafe_allow_html=True)

    if placements:
        last = placements[-1]
        warn = True
        if last["machine"] is None:
            claim_html = (
                f"<strong>No machine took request #{last['number']}.</strong> "
                f"{last['reason']}."
            )
        elif last["status"] == "queued":
            claim_html = (
                f"<strong>VM {last['machine']} could not start request "
                f"#{last['number']}, so it is queued there.</strong> {last['reason']}."
            )
        else:
            warn = False
            claim_html = (
                f"<strong>VM {last['machine']} took request #{last['number']}</strong> "
                f"and is running it now."
            )
        # the line waits until the last flight has actually landed
        hold = max(placement.get("arrival", 0.0) for placement in placements)
        _claim_after(claim_html, hold, warn)

    log = st.session_state.get("fleet_log") or []

    if len(log) > 1:
        rows = []
        for placement in log:
            rows.append({
                "cells": [
                    f"#{placement['number']}",
                    f"VM {placement['machine']}" if placement["machine"] is not None else "none",
                    placement["status"],
                    placement["reason"] or "started on arrival",
                ],
            })
        _reveal_after(
            '<div class="section">Where the requests went</div>'
            + _table(["#", "Machine", "Result", "Why"], rows),
            max(placement.get("arrival", 0.0) for placement in log),
        )

    ui.note(
        "Three standby machines are switched off in this view: the pool is fixed, "
        "so nothing scales. The clock advances one second per request sent, which "
        "is why work finishes and queues drain as you send."
    )


def router_names():
    import dashboard.runs as runs
    return runs.ALGORITHMS


REQUEST_CLASSES = ["light", "medium", "heavy", "io", "compute"]
