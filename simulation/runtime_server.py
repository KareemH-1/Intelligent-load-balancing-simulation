
class RuntimeServer:
    def __init__(
        self,
        vm_id,
        historical_state=None,
        standby=False,
        cpu_cores=None,
        cpu_capacity_mhz=None,
        memory_capacity_kb=None,
        cold_start_seconds=0.0,
        cold_start_fraction=1.0,
        capacity_multiplier=1.0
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

        # Live load ledger used for routing decisions.
        self.assigned_requests = 0
        self.recent_load = 0.0
        self.last_load_update = None

        self.activated_at = None
        self.active_seconds = 0.0
        self.clock = 0.0

        # A machine that has just been switched on cannot serve at full rate.
        self.cold_start_seconds = float(cold_start_seconds)
        self.cold_start_fraction = float(cold_start_fraction)

        # Machines differ: a fixed multiplier per machine for the whole run.
        self.capacity_multiplier = float(capacity_multiplier)

        # Set by the engine when locality is enabled.
        self.locality = None

        self.apply_capacity_multiplier()
        self.last_assigned_at = None
        self.drain_started_at = None
        self.deactivated_at = None

        self.active_requests = []
        self.request_queue = []

        self.completed_requests = 0
        self.rejected_requests = 0

        self.simulated_memory_usage_kb = 0.0
        self.processing_capacity = self.historical_state["cpu_cores"]

    LOAD_HALF_LIFE_SECONDS = 30.0

    def activate(self, timestamp=None):
        if not self.is_standby:
            return False

        if self.is_active:
            return False

        self.is_active = True
        self.is_available = True

        self.activated_at = timestamp
        self.drain_started_at = None
        self.deactivated_at = None

        # A machine that has just been switched on carries no work. The ledger
        # starts empty so that the router can see that this capacity is free.
        self.assigned_requests = 0
        self.recent_load = 0.0
        self.last_load_update = timestamp
        self.last_assigned_at = None

        return True

    def deactivate(self):
        if not self.is_standby:
            return False

        if self.active_requests or self.request_queue:
            return False

        self.is_active = False
        self.is_available = False

        self.deactivated_at = self.drain_started_at

        return True

    def drain(self, timestamp):
        """Stop sending new work here, keep serving what is already queued."""
        if not self.is_active or not self.is_available:
            return False

        self.is_available = False
        self.drain_started_at = timestamp

        return True

    def cancel_drain(self):
        if self.drain_started_at is None or not self.is_active:
            return False

        self.is_available = True
        self.drain_started_at = None

        return True

    def is_draining(self):
        return self.drain_started_at is not None and self.is_active

    def is_idle(self):
        return not self.active_requests and not self.request_queue

    def note_assignment(self, timestamp):
        self.decay_recent_load(timestamp)

        self.assigned_requests += 1
        self.recent_load += 1.0
        self.last_assigned_at = timestamp

    def decay_recent_load(self, timestamp):
        if timestamp is None:
            return

        if self.last_load_update is None:
            self.last_load_update = timestamp
            return

        elapsed = timestamp - self.last_load_update

        if elapsed > 0:
            self.recent_load *= 0.5 ** (
                elapsed / self.LOAD_HALF_LIFE_SECONDS
            )

            self.last_load_update = timestamp

    def peek_recent_load(self, timestamp=None):
        """Recently assigned work, without changing the ledger."""
        if timestamp is None or self.last_load_update is None:
            return self.recent_load

        elapsed = timestamp - self.last_load_update

        if elapsed <= 0:
            return self.recent_load

        return self.recent_load * 0.5 ** (
            elapsed / self.LOAD_HALF_LIFE_SECONDS
        )

    def get_load_score(self, timestamp=None):
        """In-flight plus queued plus recently assigned work.

        Read-only: building a state must not change the thing it reads.
        """
        return (
            len(self.active_requests)
            + len(self.request_queue)
            + self.peek_recent_load(timestamp)
        )

    def get_capacity_weight(self):
        return self.historical_state["cpu_capacity_mhz"]

    def update_historical_state(self, historical_state):
        if self.is_standby:
            return

        if historical_state is None:
            self.is_available = False
            return

        self.historical_state = historical_state.copy()

        self.apply_capacity_multiplier()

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

    def apply_capacity_multiplier(self):
        if self.capacity_multiplier == 1.0:
            return

        state = self.historical_state

        state["cpu_capacity_mhz"] = (
            state["cpu_capacity_mhz"] * self.capacity_multiplier
        )
        state["memory_capacity_kb"] = (
            state["memory_capacity_kb"] * self.capacity_multiplier
        )

    def get_capacity_factor(self):
        """Share of its rated capacity this machine can currently deliver."""
        if (
            self.activated_at is None
            or self.cold_start_seconds <= 0
        ):
            return 1.0

        elapsed = max(0.0, self.clock - self.activated_at)

        if elapsed >= self.cold_start_seconds:
            return 1.0

        ramp = self.cold_start_fraction + (
            1.0 - self.cold_start_fraction
        ) * (elapsed / self.cold_start_seconds)

        return min(1.0, max(0.0, ramp))

    def get_available_cpu_pct(self):
        return max(
            0.0,
            (100.0 - self.get_historical_cpu_usage())
            * self.get_capacity_factor()
        )

    def get_available_memory_kb(self):
        capacity = self.historical_state["memory_capacity_kb"]

        return max(
            0.0,
            capacity - self.get_effective_memory_usage_kb()
        )

    def can_accept(self, request, require_available=True):
        if require_available and not self.is_available:
            return False

        if not self.is_active:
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

        # The request spends the network delay in flight, so it starts being
        # served after it arrives at the machine, not when it was dispatched.
        request.start_processing(timestamp + request.network_delay)
        request.available_at = timestamp + request.network_delay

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

    def advance_requests(self, elapsed_time, now=None):
        for request in self.active_requests:
            if (
                now is not None
                and request.available_at is not None
                and now < request.available_at
            ):
                continue

            speed = 1.0

            if self.locality is not None:
                speed = self.locality.speed(
                    self.vm_id, request.request_type, now
                )

            request.advance_processing(elapsed_time * speed)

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

                if self.locality is not None:
                    self.locality.on_served(
                        self.vm_id, request.request_type, timestamp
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

            # Requests already queued here are served even while the machine
            # is draining: draining stops new work, it does not drop old work.
            if not self.can_accept(request, require_available=False):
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
            "assigned_requests": self.assigned_requests,
            "recent_load": self.recent_load,
            "last_assigned_at": self.last_assigned_at,
            "activated_at": self.activated_at,
            "capacity_factor": self.get_capacity_factor(),
            "capacity_multiplier": self.capacity_multiplier,
            "active_seconds": self.active_seconds,
            "draining": self.is_draining(),
        }
