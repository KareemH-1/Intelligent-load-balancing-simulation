
class PredictiveResourceManager:
    """Turns the GRU forecast into scale-out and scale-in decisions.

    Pressure is measured on the pool's spare capacity: how much of the room
    the running machines still have is being taken by the workload the router
    is sending them. The recorded background load of the historical VMs is
    excluded because the pool is already sized for it; including it made the
    signal sit above the scale-in threshold for every run.
    """

    def __init__(
        self,
        predictor,
        scale_out_threshold=25.0,
        scale_in_threshold=15.0,
        cooldown_seconds=600,
        drain_timeout_seconds=300
    ):
        if scale_in_threshold >= scale_out_threshold:
            raise ValueError(
                "Scale-in threshold must be lower than scale-out threshold."
            )

        self.predictor = predictor

        self.scale_out_threshold = scale_out_threshold
        self.scale_in_threshold = scale_in_threshold
        self.cooldown_seconds = cooldown_seconds
        self.drain_timeout_seconds = drain_timeout_seconds

        self.last_scaling_time = None

    def calculate_pressure(self, timestamp, servers):
        predictions = {}

        if self.predictor is not None:
            predictions = self.predictor.predict(timestamp)

        cpu_capacity = 0.0
        memory_capacity = 0.0

        baseline_cpu_usage = 0.0
        baseline_memory_usage = 0.0

        workload_cpu_usage = 0.0
        workload_memory_usage = 0.0

        for vm_id, server in servers.items():
            if not server.is_active or not server.is_available:
                continue

            historical_state = server.historical_state

            cpu_capacity_mhz = historical_state["cpu_capacity_mhz"]
            memory_capacity_kb = historical_state["memory_capacity_kb"]

            if cpu_capacity_mhz <= 0 or memory_capacity_kb <= 0:
                continue

            baseline_cpu = (
                historical_state["cpu_usage_pct"] / 100.0 * cpu_capacity_mhz
            )

            baseline_memory = historical_state["memory_usage_kb"]

            prediction = predictions.get(vm_id)

            if prediction is None:
                # A machine that has just been switched on has no recorded
                # history and no forecast. Its own load is what the router put
                # there, and its full capacity counts as spare.
                predicted_cpu = baseline_cpu
                predicted_memory = baseline_memory
            else:
                predicted_cpu = (
                    prediction["predicted_cpu_pct"]
                    / 100.0
                    * cpu_capacity_mhz
                )

                predicted_memory = (
                    prediction["predicted_memory_pct"]
                    / 100.0
                    * memory_capacity_kb
                )

            simulated_cpu = (
                server.get_effective_cpu_usage() / 100.0 * cpu_capacity_mhz
                - baseline_cpu
            )

            simulated_memory = server.simulated_memory_usage_kb

            workload_cpu_usage += (
                max(0.0, predicted_cpu - baseline_cpu)
                + max(0.0, simulated_cpu)
            )

            workload_memory_usage += (
                max(0.0, predicted_memory - baseline_memory)
                + max(0.0, simulated_memory)
            )

            cpu_capacity += cpu_capacity_mhz
            memory_capacity += memory_capacity_kb

            baseline_cpu_usage += min(cpu_capacity_mhz, baseline_cpu)
            baseline_memory_usage += min(memory_capacity_kb, baseline_memory)

        if cpu_capacity <= 0 or memory_capacity <= 0:
            raise ValueError(
                "Cannot calculate predicted pressure: "
                "no valid server predictions."
            )

        spare_cpu = max(cpu_capacity - baseline_cpu_usage, 1e-9)
        spare_memory = max(memory_capacity - baseline_memory_usage, 1e-9)

        return {
            "predicted_cpu_pct": (
                (baseline_cpu_usage + workload_cpu_usage)
                / cpu_capacity
                * 100.0
            ),
            "predicted_memory_pct": (
                (baseline_memory_usage + workload_memory_usage)
                / memory_capacity
                * 100.0
            ),
            "workload_cpu_pct": (
                workload_cpu_usage / spare_cpu * 100.0
            ),
            "workload_memory_pct": (
                workload_memory_usage / spare_memory * 100.0
            ),
            "baseline_cpu_pct": baseline_cpu_usage / cpu_capacity * 100.0,
            "active_server_count": sum(
                1
                for server in servers.values()
                if server.is_active and server.is_available
            ),
            "forecast_timestamp": timestamp + 300 * getattr(
                self.predictor, "horizon_steps", 1
            )
        }

    # Kept so older callers keep working.
    def calculate_predicted_pressure(self, timestamp, servers):
        return self.calculate_pressure(timestamp, servers)

    def should_scale_out(self, pressure):
        return (
            pressure["workload_cpu_pct"] >= self.scale_out_threshold
            or pressure["workload_memory_pct"] >= self.scale_out_threshold
        )

    def should_scale_in(self, pressure):
        return (
            pressure["workload_cpu_pct"] <= self.scale_in_threshold
            and pressure["workload_memory_pct"] <= self.scale_in_threshold
        )

    def is_cooldown_complete(self, timestamp):
        if self.last_scaling_time is None:
            return True

        return (
            timestamp - self.last_scaling_time
            >= self.cooldown_seconds
        )

    def evaluate(self, timestamp, servers):
        pressure = self.calculate_pressure(
            timestamp,
            servers
        )

        if not self.is_cooldown_complete(timestamp):
            return {
                "action": "none",
                "reason": "Cooldown active",
                **pressure
            }

        if self.should_scale_out(pressure):
            return {
                "action": "scale_out",
                "reason": "Predicted pressure is above the scale-out threshold",
                **pressure
            }

        if self.should_scale_in(pressure):
            return {
                "action": "scale_in",
                "reason": "Predicted pressure is below the scale-in threshold",
                **pressure
            }

        return {
            "action": "none",
            "reason": "Predicted pressure is within the deadband",
            **pressure
        }

    def record_scaling(self, timestamp):
        self.last_scaling_time = timestamp
