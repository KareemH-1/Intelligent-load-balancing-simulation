
from simulation.runtime_server import RuntimeServer


class SimulationEngine:
    def __init__(
        self,
        historical_loader,
        algorithm,
        requests,
        start_timestamp=None
    ):
        self.historical_loader = historical_loader
        self.algorithm = algorithm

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

        initial_states = self.historical_loader.get_server_states(
            self.start_timestamp
        )

        self.update_servers(initial_states)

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

    def advance_all_servers(self, elapsed_time):
        if elapsed_time <= 0:
            return

        for server in self.servers.values():
            server.advance_requests(elapsed_time)

    def process_completions(self):
        for server in self.servers.values():
            completed = server.complete_requests(
                self.current_time
            )

            self.completed_requests.extend(completed)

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

            self.process_completions()

            if self.current_time >= duration:
                break

            self.process_historical_update()

            self.process_queued_requests()

            self.process_arrivals()

        pending = self.get_pending_requests()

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
        }
