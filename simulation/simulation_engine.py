
import random
from statistics import median

from simulation.request_generator import RequestGenerator
from simulation.runtime_server import RuntimeServer


class SimulationEngine:
    def __init__(
        self,
        historical_loader,
        algorithm,
        requests,
        start_timestamp=None,
        resource_manager=None,
        standby_server_count=3,
        predictor=None,
        include_standby_servers=True,
        progress_callback=None,
        scaling_interval=60.0,
        placement_cap=2.0,
        timeline_interval=60.0,
        drain_timeout=300.0,
        warmup_seconds=180.0,
        warmup_requests=10,
        cold_start_seconds=300.0,
        cold_start_fraction=0.3,
        network_delay=5.0,
        capacity_min=1.0,
        capacity_max=1.0,
        locality_enabled=False,
        locality_gain=0.30,
        locality_cross_decay=0.10,
        locality_decay_per_second=1.0 / 900.0,
        locality_max_speedup=2.0
    ):
        self.historical_loader = historical_loader
        self.algorithm = algorithm
        self.resource_manager = resource_manager

        self.progress_callback = progress_callback
        self.last_reported_progress = -1

        if predictor is not None:
            self.predictor = predictor
        elif resource_manager is not None:
            self.predictor = resource_manager.predictor
        else:
            self.predictor = None

        self.include_standby_servers = include_standby_servers

        # How often the scaling policy is asked for a decision. This is
        # independent of the 300 s refresh of the historical server states.
        self.scaling_interval = float(scaling_interval)
        self.next_scaling_time = 0.0

        # A server may not take more than this multiple of its equal share of
        # the traffic while other servers are below that share. 0 disables it.
        self.placement_cap = float(placement_cap)
        self.total_assigned = 0
        self.min_assignments_before_cap = 20

        self.timeline_interval = float(timeline_interval)
        self.next_timeline_time = 0.0
        self.timeline = []

        self.drain_timeout = float(drain_timeout)

        # A newly activated machine is steered one request in four while it warms up.
        self.warmup_seconds = float(warmup_seconds)
        self.warmup_requests = int(warmup_requests)
        self.warmup_stride = 4
        self.arrival_counter = 0

        # Capacity is not instantly useful: a new machine ramps up.
        self.cold_start_seconds = float(cold_start_seconds)
        self.cold_start_fraction = float(cold_start_fraction)

        # Time a request spends in flight before it can be served.
        self.network_delay = float(network_delay)

        # Machines are not identical: each machine's capacity is multiplied by
        # a value in [capacity_min, capacity_max], fixed for the run.
        self.locality_enabled = bool(locality_enabled)

        self.locality = None

        if self.locality_enabled:
            from simulation.locality import LocalityModel

            self.locality = LocalityModel(
                request_types=list(RequestGenerator.REQUEST_PROFILES),
                gain=locality_gain,
                cross_decay=locality_cross_decay,
                decay_per_second=locality_decay_per_second,
                max_speedup=locality_max_speedup
            )

        self.capacity_min = float(capacity_min)
        self.capacity_max = float(capacity_max)

        self.requests = sorted(
            requests,
            key=lambda request: request.arrival_time
        )

        self.timestamps = historical_loader.get_timestamps()
        self.vm_ids = historical_loader.get_vm_ids()

        if not self.timestamps:
            raise ValueError("No historical timestamps available.")

        if start_timestamp is None:
            start_timestamp = self.get_default_start_timestamp()

        if start_timestamp not in self.timestamps:
            raise ValueError(
                f"Timestamp {start_timestamp} does not exist."
            )

        self.timestamp_index = self.timestamps.index(start_timestamp)
        self.start_timestamp = start_timestamp
        self.current_time = 0.0

        self.servers = {}
        self.capacity_multipliers = {}
        self.completed_requests = []
        self.rejected_requests = []

        self.next_request_index = 0

        self.standby_server_ids = []
        self.scaling_history = []

        self.resource_utilization_totals = {
            "duration": 0.0,
            "cpu_pct_time_sum": 0.0,
            "cpu_duration": 0.0,
            "memory_pct_time_sum": 0.0,
            "memory_duration": 0.0,
            "load_std_dev_time_sum": 0.0,
            "load_cv_time_sum": 0.0,
            "load_duration": 0.0,
            "active_servers_time_sum": 0.0,
            "standby_servers_time_sum": 0.0
        }

        initial_states = self.historical_loader.get_server_states(
            self.start_timestamp
        )

        self.update_servers(initial_states)

        if self.resource_manager is not None or self.include_standby_servers:
            self.create_standby_servers(standby_server_count)

    def get_default_start_timestamp(self):
        """Start where the forecaster already has its full input window.

        The GRU needs 12 samples before it can predict. Starting at the first
        recorded timestamp meant no forecast existed for the first hour of
        every run, so the scaling policy could not be evaluated at all.
        """
        sequence_length = getattr(self.predictor, "sequence_length", 0)

        if sequence_length and len(self.timestamps) > sequence_length:
            return self.timestamps[sequence_length - 1]

        return self.timestamps[0]

    def get_capacity_multiplier(self, vm_id):
        if self.capacity_min == 1.0 and self.capacity_max == 1.0:
            return 1.0

        if vm_id not in self.capacity_multipliers:
            generator = random.Random(10000 + vm_id)
            self.capacity_multipliers[vm_id] = generator.uniform(
                self.capacity_min, self.capacity_max
            )

        return self.capacity_multipliers[vm_id]

    def create_standby_servers(self, count):
        if count <= 0:
            raise ValueError(
                "Standby server count must be positive."
            )

        available_states = [
            state
            for state in self.historical_loader.get_server_states(
                self.start_timestamp
            ).values()
            if state is not None
        ]

        if not available_states:
            raise ValueError(
                "Cannot create standby servers without "
                "available historical server capacities."
            )

        cpu_cores = median(
            state["cpu_cores"]
            for state in available_states
        )

        cpu_capacity_mhz = median(
            state["cpu_capacity_mhz"]
            for state in available_states
        )

        memory_capacity_kb = median(
            state["memory_capacity_kb"]
            for state in available_states
        )

        next_vm_id = max(self.vm_ids) + 1

        for index in range(count):
            vm_id = next_vm_id + index

            server = RuntimeServer(
                vm_id=vm_id,
                standby=True,
                cpu_cores=cpu_cores,
                cpu_capacity_mhz=cpu_capacity_mhz,
                memory_capacity_kb=memory_capacity_kb,
                cold_start_seconds=self.cold_start_seconds,
                cold_start_fraction=self.cold_start_fraction,
                capacity_multiplier=self.get_capacity_multiplier(vm_id)
            )

            server.locality = self.locality

            self.servers[vm_id] = server
            self.standby_server_ids.append(vm_id)

    def update_servers(self, historical_states):
        for vm_id in self.vm_ids:
            state = historical_states.get(vm_id)

            if vm_id in self.servers:
                self.servers[vm_id].update_historical_state(state)

            elif state is not None:
                self.servers[vm_id] = RuntimeServer(
                    vm_id,
                    state,
                    capacity_multiplier=self.get_capacity_multiplier(vm_id)
                )

                self.servers[vm_id].locality = self.locality

    def get_available_servers(self):
        return [
            self.servers[vm_id]
            for vm_id in sorted(self.servers)
            if self.servers[vm_id].is_available
            and self.servers[vm_id].is_active
        ]

    def get_routing_candidates(self, request=None):
        """Servers the router is allowed to use for the next request.

        Every algorithm sees the same candidate list, including the DQN. The
        placement cap keeps a deterministic policy from piling all traffic
        onto the same machines while its siblings sit idle.
        """
        servers = self.get_available_servers()

        # Readiness: a machine inside its cold-start ramp is not a candidate.
        ready = [
            server for server in servers
            if server.get_capacity_factor() >= 1.0 - 1e-9
        ]

        if ready:
            servers = ready

        # Admission: a machine that cannot take this request is not a candidate.
        if request is not None:
            accepting = [
                server for server in servers
                if server.can_accept(request)
            ]

            if accepting:
                servers = accepting

        if getattr(self.algorithm, "placement_cap_exempt", False):
            return servers

        warming = [
            server
            for server in servers
            if server.activated_at is not None
            and server.assigned_requests < self.warmup_requests
            and (
                self.start_timestamp
                + self.current_time
                - server.activated_at
            ) <= self.warmup_seconds
        ]

        if warming:
            # One request in four while a machine warms up. Taking every
            # request would distort the workload the policy is meant to see.
            self.arrival_counter += 1

            if self.arrival_counter % self.warmup_stride == 0:
                return [
                    min(
                        warming,
                        key=lambda server: (
                            server.assigned_requests,
                            server.vm_id
                        )
                    )
                ]

        if (
            self.placement_cap <= 0
            or len(servers) <= 1
            or self.total_assigned < self.min_assignments_before_cap
        ):
            return servers

        share_cap = (
            self.placement_cap * self.total_assigned / len(servers)
        )

        allowed = [
            server
            for server in servers
            if server.assigned_requests <= share_cap
        ]

        return allowed or servers

    def get_next_completion_time(self):
        completion_times = []

        for server in self.servers.values():
            delay = server.get_next_completion_delay()

            if delay is not None:
                completion_times.append(
                    self.current_time + delay
                )

        if not completion_times:
            return None

        return min(completion_times)

    def get_next_arrival_time(self):
        if self.next_request_index >= len(self.requests):
            return None

        return self.requests[
            self.next_request_index
        ].arrival_time

    def get_next_historical_update(self):
        next_index = self.timestamp_index + 1

        if next_index >= len(self.timestamps):
            return None

        return (
            self.timestamps[next_index] - self.start_timestamp
        )

    def record_resource_utilization(self, elapsed_time):
        if elapsed_time <= 0:
            return

        totals = self.resource_utilization_totals

        active_servers = [
            server
            for server in self.servers.values()
            if server.is_active and server.is_available
        ]

        cpu_values = []
        memory_values = []
        combined_loads = []

        active_standby_count = 0

        for server in active_servers:
            cpu = server.get_effective_cpu_usage()
            memory = server.get_effective_memory_usage_pct()

            if cpu is not None:
                cpu_values.append(cpu)

            if memory is not None:
                memory_values.append(memory)

            if cpu is not None and memory is not None:
                combined_loads.append((cpu + memory) / 2)

            if server.is_standby:
                active_standby_count += 1

        totals["duration"] += elapsed_time

        totals["active_servers_time_sum"] += (
            len(active_servers) * elapsed_time
        )

        totals["standby_servers_time_sum"] += (
            active_standby_count * elapsed_time
        )

        if cpu_values:
            average_cpu = sum(cpu_values) / len(cpu_values)

            totals["cpu_pct_time_sum"] += (
                average_cpu * elapsed_time
            )

            totals["cpu_duration"] += elapsed_time

        if memory_values:
            average_memory = sum(memory_values) / len(memory_values)

            totals["memory_pct_time_sum"] += (
                average_memory * elapsed_time
            )

            totals["memory_duration"] += elapsed_time

        if combined_loads:
            average_load = sum(combined_loads) / len(combined_loads)

            variance = sum(
                (load - average_load) ** 2
                for load in combined_loads
            ) / len(combined_loads)

            standard_deviation = variance ** 0.5

            coefficient_of_variation = (
                standard_deviation / average_load
                if average_load > 0
                else 0.0
            )

            totals["load_std_dev_time_sum"] += (
                standard_deviation * elapsed_time
            )

            totals["load_cv_time_sum"] += (
                coefficient_of_variation * elapsed_time
            )

            totals["load_duration"] += elapsed_time

    def advance_all_servers(self, elapsed_time):
        if elapsed_time <= 0:
            return

        self.record_resource_utilization(elapsed_time)
        for server in self.servers.values():
            server.advance_requests(
                elapsed_time, self.current_time
            )

            server.clock = self.start_timestamp + self.current_time

            if server.is_active:
                server.active_seconds += elapsed_time

    def process_completions(self):
        for server in self.servers.values():
            completed = server.complete_requests(self.current_time)
            self.completed_requests.extend(completed)

            for request in completed:
                self.algorithm.on_request_completed(request)

    def get_active_standby_servers(self):
        return [
            self.servers[vm_id]
            for vm_id in self.standby_server_ids
            if self.servers[vm_id].is_active
            and not self.servers[vm_id].is_draining()
        ]

    def get_draining_servers(self):
        return [
            self.servers[vm_id]
            for vm_id in self.standby_server_ids
            if self.servers[vm_id].is_draining()
        ]

    def process_drain(self, timestamp):
        """Finish a scale-in once the machine has finished its work."""
        for server in self.get_draining_servers():
            if server.is_idle():
                if server.deactivate():
                    self.scaling_history.append({
                        "timestamp": timestamp,
                        "action": "scale_in",
                        "server_id": server.vm_id,
                        "predicted_cpu_pct": None,
                        "predicted_memory_pct": None,
                        "workload_cpu_pct": None,
                        "workload_memory_pct": None,
                        "reason": "Drained and switched off",
                        "event": "removed"
                    })
                continue

            if (
                server.drain_started_at is not None
                and timestamp - server.drain_started_at
                >= self.drain_timeout
            ):
                server.cancel_drain()

                self.scaling_history.append({
                    "timestamp": timestamp,
                    "action": "scale_in_cancelled",
                    "server_id": server.vm_id,
                    "predicted_cpu_pct": None,
                    "predicted_memory_pct": None,
                    "workload_cpu_pct": None,
                    "workload_memory_pct": None,
                    "reason": (
                        "Still serving requests after the drain timeout, "
                        "returned to the pool"
                    ),
                    "event": "cancelled"
                })

    def process_scaling(self, timestamp):
        if self.resource_manager is None:
            return

        self.process_drain(timestamp)

        decision = self.resource_manager.evaluate(
            timestamp,
            self.servers
        )

        action = decision["action"]
        reason = decision["reason"]
        changed_server_id = None
        event = None

        if action == "scale_out":
            for vm_id in self.standby_server_ids:
                server = self.servers[vm_id]

                if server.is_active or server.is_draining():
                    continue

                if server.activate(timestamp):
                    changed_server_id = vm_id
                    event = "added"
                    break

            if changed_server_id is None:
                action = "none"
                reason = (
                    "Pressure is above the scale-out threshold, but every "
                    "standby server is already in use"
                )

        elif action == "scale_in":
            candidates = self.get_active_standby_servers()

            if candidates:
                # Switch off the machine carrying the least work, never the
                # one that is currently taking the traffic.
                server = min(
                    candidates,
                    key=lambda item: (
                        item.get_load_score(timestamp),
                        item.vm_id
                    )
                )

                if server.drain(timestamp):
                    changed_server_id = server.vm_id
                    event = "draining"
            else:
                action = "none"
                reason = (
                    "Pressure is below the scale-in threshold, but no added "
                    "server is in use"
                )

        if changed_server_id is not None:
            self.resource_manager.record_scaling(timestamp)

        if hasattr(self.resource_manager, "finish_step"):
            self.resource_manager.finish_step()

        self.scaling_history.append({
            "timestamp": timestamp,
            "action": action,
            "server_id": changed_server_id,
            "predicted_cpu_pct": decision["predicted_cpu_pct"],
            "predicted_memory_pct": decision["predicted_memory_pct"],
            "workload_cpu_pct": decision["workload_cpu_pct"],
            "workload_memory_pct": decision["workload_memory_pct"],
            "reason": reason,
            "event": event
        })

    def process_historical_update(self):
        next_index = self.timestamp_index + 1

        if next_index >= len(self.timestamps):
            return

        historical_time = (
            self.timestamps[next_index] - self.start_timestamp
        )

        if abs(historical_time - self.current_time) > 0.000001:
            return

        self.timestamp_index = next_index

        timestamp = self.timestamps[self.timestamp_index]

        historical_states = (
            self.historical_loader.get_server_states(timestamp)
        )

        self.update_servers(historical_states)

    def record_timeline(self):
        # A draining server is still running and still costing capacity, so it
        # counts here even though it is closed to new requests.
        active_servers = [
            server
            for server in self.servers.values()
            if server.is_active
        ]

        cpu_values = [
            server.get_effective_cpu_usage()
            for server in active_servers
        ]

        memory_values = [
            server.get_effective_memory_usage_pct()
            for server in active_servers
        ]

        pending = self.get_pending_requests()

        self.timeline.append({
            "time": self.current_time,
            "active_servers": len(active_servers),
            "active_standby_servers": sum(
                1 for server in active_servers if server.is_standby
            ),
            "pending_requests": len(pending),
            "completed_requests": len(self.completed_requests),
            "mean_cpu_pct": (
                sum(cpu_values) / len(cpu_values) if cpu_values else 0.0
            ),
            "max_cpu_pct": max(cpu_values) if cpu_values else 0.0,
            "mean_memory_pct": (
                sum(memory_values) / len(memory_values)
                if memory_values
                else 0.0
            )
        })

    def process_queued_requests(self):
        for server in self.servers.values():
            server.start_queued_requests(self.current_time)

    def process_arrivals(self):
        while self.next_request_index < len(self.requests):
            request = self.requests[self.next_request_index]

            if request.arrival_time > self.current_time:
                break

            candidates = self.get_routing_candidates(request)

            selected_server = self.algorithm.select_server(
                request,
                candidates
            )

            self.next_request_index += 1

            if selected_server is None:
                self.rejected_requests.append(request)
                continue

            request.network_delay = self.network_delay

            selected_server.note_assignment(
                self.start_timestamp + self.current_time
            )
            self.total_assigned += 1

            if selected_server.can_accept(request):
                selected_server.start_request(
                    request,
                    self.current_time
                )
            else:
                selected_server.enqueue_request(request)

    def get_pending_requests(self):
        pending = []

        for server in self.servers.values():
            pending.extend(server.active_requests)
            pending.extend(server.request_queue)

        return pending

    def run(self, duration):
        if duration <= 0:
            raise ValueError(
                "Simulation duration must be positive."
            )

        for request in self.requests:
            if (
                request.arrival_time < 0
                or request.arrival_time >= duration
            ):
                raise ValueError(
                    f"Request {request.request_id} has an arrival "
                    "outside the simulation duration."
                )

        if self.locality is not None:
            for server in self.servers.values():
                server.locality = self.locality

        if hasattr(self.algorithm, "set_pool"):
            self.algorithm.set_pool(self.servers)

        self.algorithm.on_simulation_start(
            servers=self.servers,
            predictor=(
                self.predictor
                if getattr(self.algorithm, "uses_forecast", False)
                else None
            ),
            start_timestamp=self.start_timestamp
        )

        self.record_timeline()

        while self.current_time < duration:
            event_times = [duration]

            next_arrival = self.get_next_arrival_time()
            next_completion = self.get_next_completion_time()
            next_historical = self.get_next_historical_update()

            if next_arrival is not None:
                event_times.append(next_arrival)

            if next_completion is not None:
                event_times.append(next_completion)

            if next_historical is not None:
                event_times.append(next_historical)

            if self.resource_manager is not None:
                event_times.append(self.next_scaling_time)

            event_times.append(self.next_timeline_time)

            next_event = min(event_times)

            elapsed_time = next_event - self.current_time

            self.advance_all_servers(elapsed_time)

            self.current_time = next_event

            if self.progress_callback is not None:
                progress = min(
                    self.current_time / duration,
                    1.0
                )

                progress_percent = int(progress * 100)

                if progress_percent != self.last_reported_progress:
                    self.last_reported_progress = progress_percent
                    self.progress_callback(progress)

            self.process_completions()

            if self.current_time >= duration:
                break

            self.process_historical_update()

            if (
                self.resource_manager is not None
                and self.current_time >= self.next_scaling_time
            ):
                self.process_scaling(
                    self.start_timestamp + self.current_time
                )

                self.next_scaling_time = (
                    self.current_time + self.scaling_interval
                )

            if self.current_time >= self.next_timeline_time:
                self.record_timeline()
                self.next_timeline_time = (
                    self.current_time + self.timeline_interval
                )

            self.process_queued_requests()

            self.process_arrivals()

        pending = self.get_pending_requests()

        self.record_timeline()

        self.algorithm.episode_end_time = self.current_time
        self.algorithm.on_simulation_end()

        totals = self.resource_utilization_totals

        resource_utilization = {
            "average_cpu_utilization_pct": (
                totals["cpu_pct_time_sum"] / totals["cpu_duration"]
                if totals["cpu_duration"] > 0 else 0.0
            ),
            "average_memory_utilization_pct": (
                totals["memory_pct_time_sum"] / totals["memory_duration"]
                if totals["memory_duration"] > 0 else 0.0
            ),
            "average_load_std_dev_pct": (
                totals["load_std_dev_time_sum"] / totals["load_duration"]
                if totals["load_duration"] > 0 else 0.0
            ),
            "average_load_cv": (
                totals["load_cv_time_sum"] / totals["load_duration"]
                if totals["load_duration"] > 0 else 0.0
            ),
            "average_active_servers": (
                totals["active_servers_time_sum"] / totals["duration"]
                if totals["duration"] > 0 else 0.0
            ),
            "average_active_standby_servers": (
                totals["standby_servers_time_sum"] / totals["duration"]
                if totals["duration"] > 0 else 0.0
            )
        }

        if self.progress_callback is not None:
            self.progress_callback(1.0)

        return {
            "algorithm": self.algorithm.name,
            "duration": duration,
            "start_timestamp": self.start_timestamp,
            "total_requests": len(self.requests),
            "completed_count": len(self.completed_requests),
            "rejected_count": len(self.rejected_requests),
            "pending_count": len(pending),
            "throughput": len(self.completed_requests) / duration,
            "completed_requests": self.completed_requests.copy(),
            "rejected_requests": self.rejected_requests.copy(),
            "pending_requests": pending,
            "server_states": {
                vm_id: server.get_resource_state()
                for vm_id, server in self.servers.items()
            },
            "active_server_ids": [
                vm_id
                for vm_id, server in self.servers.items()
                if server.is_active and server.is_available
            ],
            "scaling_history": self.scaling_history.copy(),
            "scale_events": [
                event
                for event in self.scaling_history
                if event.get("event") in {"added", "removed", "cancelled"}
            ],
            "timeline": self.timeline.copy(),
            "resource_utilization": resource_utilization
        }
