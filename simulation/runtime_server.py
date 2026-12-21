
class RuntimeServer:
    def __init__(
        self,
        vm_id,
        historical_state=None,
        standby=False,
        cpu_cores=None,
        cpu_capacity_mhz=None,
        memory_capacity_kb=None
    ):
        if not standby and historical_state is None:
            raise ValueError(
                f"VM {vm_id} has no historical state."
            )

        self.vm_id = vm_id
        self.is_standby = standby
        self.is_active = not standby

        if standby:
            if (
                cpu_cores is None
                or cpu_capacity_mhz is None
                or memory_capacity_kb is None
            ):
                raise ValueError(
                    "Standby servers require CPU and memory capacities."
                )

            self.historical_state = {
                "timestamp": 0,
                "vm_id": vm_id,
                "observation_age_seconds": 0,
                "cpu_cores": cpu_cores,
                "cpu_capacity_mhz": cpu_capacity_mhz,
                "cpu_usage_mhz": 0.0,
                "cpu_usage_pct": 0.0,
                "memory_capacity_kb": memory_capacity_kb,
                "memory_usage_kb": 0.0,
                "memory_usage_pct": 0.0,
                "disk_read_kb_s": 0.0,
                "disk_write_kb_s": 0.0,
                "network_rx_kb_s": 0.0,
                "network_tx_kb_s": 0.0
            }

        else:
            self.historical_state = historical_state.copy()

        self.is_available = not standby

        self.active_requests = []
        self.request_queue = []

        self.completed_requests = 0
        self.rejected_requests = 0

        self.simulated_memory_usage_kb = 0.0
        self.processing_capacity = self.historical_state["cpu_cores"]

    def activate(self):
        if not self.is_standby:
            return False

        if self.is_active:
            return False

        self.is_active = True
        self.is_available = True

        return True

    def deactivate(self):
        if not self.is_standby:
            return False

        if self.active_requests or self.request_queue:
            return False

        self.is_active = False
        self.is_available = False

        return True

    def update_historical_state(self, historical_state):
        if self.is_standby:
            return

        if historical_state is None:
            self.is_available = False
            return

        self.historical_state = historical_state.copy()
        self.is_available = True

        self.allocate_cpu()

    def get_historical_cpu_usage(self):
        return self.historical_state["cpu_usage_pct"]

    def get_historical_memory_usage(self):
        return self.historical_state["memory_usage_pct"]

    def get_effective_cpu_usage(self):
        allocated_cpu = sum(
            request.allocated_cpu_pct
            for request in self.active_requests
        )

        return min(
            100.0,
            self.get_historical_cpu_usage() + allocated_cpu
        )

    def get_effective_memory_usage_kb(self):
        return (
            self.historical_state["memory_usage_kb"]
            + self.simulated_memory_usage_kb
        )

    def get_effective_memory_usage_pct(self):
        capacity = self.historical_state["memory_capacity_kb"]

        if capacity <= 0:
            return 100.0

        return (
            self.get_effective_memory_usage_kb()
            / capacity
            * 100
        )

    def get_available_cpu_pct(self):
        return max(
            0.0,
            100.0 - self.get_historical_cpu_usage()
        )

    def get_available_memory_kb(self):
        capacity = self.historical_state["memory_capacity_kb"]

        return max(
            0.0,
            capacity - self.get_effective_memory_usage_kb()
        )

    def can_accept(self, request):
        if not self.is_available or not self.is_active:
            return False

        if request.cpu_demand_pct <= 0:
            return False

        return (
            self.get_available_memory_kb()
            >= request.memory_demand_kb
        )

    def enqueue_request(self, request):
        request.assign_server(self.vm_id)
        self.request_queue.append(request)

    def start_request(self, request, timestamp):
        if not self.can_accept(request):
            return False

        request.assign_server(self.vm_id)
        request.start_processing(timestamp)

        self.active_requests.append(request)

        self.simulated_memory_usage_kb += request.memory_demand_kb

        self.allocate_cpu()

        return True

    def allocate_cpu(self):
        available_cpu = self.get_available_cpu_pct()

        total_demand = sum(
            request.cpu_demand_pct
            for request in self.active_requests
        )

        if total_demand <= 0:
            for request in self.active_requests:
                request.allocated_cpu_pct = 0.0

            return

        allocation_ratio = min(
            1.0,
            available_cpu / total_demand
        )

        for request in self.active_requests:
            request.allocated_cpu_pct = (
                request.cpu_demand_pct * allocation_ratio
            )

    def advance_requests(self, elapsed_time):
        for request in self.active_requests:
            request.advance_processing(elapsed_time)

    def get_next_completion_delay(self):
        completion_delays = []

        for request in self.active_requests:
            if request.allocated_cpu_pct <= 0:
                continue

            progress_rate = (
                request.allocated_cpu_pct
                / request.cpu_demand_pct
            )

            completion_delays.append(
                request.remaining_work / progress_rate
            )

        if not completion_delays:
            return None

        return min(completion_delays)

    def complete_requests(self, timestamp):
        completed = []
        remaining = []

        for request in self.active_requests:
            if request.remaining_work <= 0.0000001:
                request.complete(timestamp)

                self.simulated_memory_usage_kb -= (
                    request.memory_demand_kb
                )

                completed.append(request)
                self.completed_requests += 1
            else:
                remaining.append(request)

        self.active_requests = remaining

        self.simulated_memory_usage_kb = max(
            0.0,
            self.simulated_memory_usage_kb
        )

        self.allocate_cpu()

        return completed

    def start_queued_requests(self, timestamp):
        started_requests = []

        while self.request_queue:
            request = self.request_queue[0]

            if not self.can_accept(request):
                break

            self.request_queue.pop(0)

            if self.start_request(request, timestamp):
                started_requests.append(request)

        return started_requests

    def get_resource_state(self):
        return {
            "vm_id": self.vm_id,
            "is_standby": self.is_standby,
            "is_active": self.is_active,
            "historical_cpu_pct": self.get_historical_cpu_usage(),
            "effective_cpu_pct": self.get_effective_cpu_usage(),
            "available_cpu_pct": self.get_available_cpu_pct(),
            "historical_memory_pct": self.get_historical_memory_usage(),
            "effective_memory_pct": self.get_effective_memory_usage_pct(),
            "available_memory_kb": self.get_available_memory_kb(),
            "active_requests": len(self.active_requests),
            "queued_requests": len(self.request_queue),
            "completed_requests": self.completed_requests,
            "rejected_requests": self.rejected_requests,
            "observation_age_seconds": self.historical_state[
                "observation_age_seconds"
            ],
        }
