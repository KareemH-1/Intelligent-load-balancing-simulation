
from statistics import median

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
        progress_callback=None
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

        self.requests = sorted(
            requests,
            key=lambda request: request.arrival_time
        )

        self.timestamps = historical_loader.get_timestamps()
        self.vm_ids = historical_loader.get_vm_ids()

        if not self.timestamps:
            raise ValueError("No historical timestamps available.")

        if start_timestamp is None:
            start_timestamp = self.timestamps[0]

        if start_timestamp not in self.timestamps:
            raise ValueError(
                f"Timestamp {start_timestamp} does not exist."
            )

        self.timestamp_index = self.timestamps.index(start_timestamp)
        self.start_timestamp = start_timestamp
        self.current_time = 0.0

        self.servers = {}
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
                memory_capacity_kb=memory_capacity_kb
            )

            self.servers[vm_id] = server
            self.standby_server_ids.append(vm_id)

    def update_servers(self, historical_states):
        for vm_id in self.vm_ids:
            state = historical_states.get(vm_id)

            if vm_id in self.servers:
                self.servers[vm_id].update_historical_state(state)

            elif state is not None:
                self.servers[vm_id] = RuntimeServer(vm_id, state)

    def get_available_servers(self):
        return [
            self.servers[vm_id]
            for vm_id in sorted(self.servers)
            if self.servers[vm_id].is_available
        ]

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
            server.advance_requests(elapsed_time)

    def process_completions(self):
        for server in self.servers.values():
            completed = server.complete_requests(self.current_time)
            self.completed_requests.extend(completed)

            for request in completed:
                self.algorithm.on_request_completed(request)

    
    def process_scaling(self, timestamp):
        if self.resource_manager is None:
            return

        sequence_length = self.resource_manager.predictor.sequence_length

        if self.timestamp_index + 1 < sequence_length:
            self.scaling_history.append({
                "timestamp": timestamp,
                "action": "none",
                "server_id": None,
                "predicted_cpu_pct": None,
                "predicted_memory_pct": None,
                "reason": "Insufficient historical data for GRU prediction"
            })
            return

        decision = self.resource_manager.evaluate(
            timestamp,
            self.servers
        )

        action = decision["action"]
        changed_server_id = None

        if action == "scale_out":
            for vm_id in self.standby_server_ids:
                server = self.servers[vm_id]

                if not server.is_active:
                    if server.activate():
                        changed_server_id = vm_id
                        break

        elif action == "scale_in":
            active_standby_servers = [
                server
                for server in self.servers.values()
                if server.is_standby and server.is_active
            ]
        
            if active_standby_servers:
                server = active_standby_servers[-1]
        
                if server.deactivate():
                    changed_server_id = server.vm_id

        if changed_server_id is not None:
            self.resource_manager.record_scaling(timestamp)

        self.scaling_history.append({
            "timestamp": timestamp,
            "action": action,
            "server_id": changed_server_id,
            "predicted_cpu_pct": decision["predicted_cpu_pct"],
            "predicted_memory_pct": decision["predicted_memory_pct"],
            "reason": decision["reason"]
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

        self.process_scaling(timestamp)

    def process_queued_requests(self):
        for server in self.servers.values():
            server.start_queued_requests(self.current_time)

    def process_arrivals(self):
        while self.next_request_index < len(self.requests):
            request = self.requests[self.next_request_index]

            if request.arrival_time > self.current_time:
                break

            selected_server = self.algorithm.select_server(
                request,
                self.get_available_servers()
            )

            self.next_request_index += 1

            if selected_server is None:
                self.rejected_requests.append(request)
                continue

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
        self.algorithm.on_simulation_start(
            servers=self.servers,
            predictor=self.predictor,
            start_timestamp=self.start_timestamp
        )
        
        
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

            self.process_queued_requests()

            self.process_arrivals()

        pending = self.get_pending_requests()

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
            "resource_utilization": resource_utilization
        }
