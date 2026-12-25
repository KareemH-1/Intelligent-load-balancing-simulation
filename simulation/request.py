
from dataclasses import dataclass


@dataclass
class Request:
    request_id: int
    arrival_time: float
    cpu_demand_pct: float
    memory_demand_kb: float
    execution_time: float
    request_type: str

    assigned_server_id: int = None
    start_time: float = None
    completion_time: float = None
    response_time: float = None
    waiting_time: float = None

    remaining_work: float = None
    allocated_cpu_pct: float = 0.0

    # Time for the request to reach the server it was routed to.
    network_delay: float = 0.0
    available_at: float = None

    @property
    def is_completed(self):
        return self.completion_time is not None

    def assign_server(self, vm_id):
        self.assigned_server_id = vm_id

    def start_processing(self, timestamp):
        self.start_time = timestamp
        self.remaining_work = self.execution_time

    def advance_processing(self, elapsed_time):
        if self.remaining_work is None:
            return

        if self.cpu_demand_pct <= 0:
            return

        if self.allocated_cpu_pct <= 0:
            return

        progress_rate = (
            self.allocated_cpu_pct / self.cpu_demand_pct
        )

        self.remaining_work = max(
            0.0,
            self.remaining_work - elapsed_time * progress_rate
        )

    def complete(self, timestamp):
        self.completion_time = timestamp
        self.response_time = timestamp - self.arrival_time
        self.waiting_time = self.start_time - self.arrival_time
