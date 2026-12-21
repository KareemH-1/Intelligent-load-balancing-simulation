
class PredictiveResourceManager:
    def __init__(
        self,
        predictor,
        scale_out_threshold=80.0,
        scale_in_threshold=50.0,
        cooldown_seconds=600
    ):
        if scale_in_threshold >= scale_out_threshold:
            raise ValueError(
                "Scale-in threshold must be lower than scale-out threshold."
            )

        self.predictor = predictor

        self.scale_out_threshold = scale_out_threshold
        self.scale_in_threshold = scale_in_threshold
        self.cooldown_seconds = cooldown_seconds

        self.last_scaling_time = None

    def calculate_predicted_pressure(self, timestamp, servers):
        predictions = self.predictor.predict(timestamp)

        total_cpu_capacity = 0.0
        total_memory_capacity = 0.0

        predicted_cpu_usage = 0.0
        predicted_memory_usage = 0.0

        for vm_id, server in servers.items():
            if vm_id not in predictions:
                continue

            if not server.is_available:
                continue

            historical_state = server.historical_state

            cpu_capacity = historical_state["cpu_capacity_mhz"]
            memory_capacity = historical_state["memory_capacity_kb"]

            if cpu_capacity <= 0 or memory_capacity <= 0:
                continue

            prediction = predictions[vm_id]

            cpu_usage = (
                prediction["predicted_cpu_pct"]
                / 100.0
                * cpu_capacity
            )

            memory_usage = (
                prediction["predicted_memory_pct"]
                / 100.0
                * memory_capacity
            )

            simulated_cpu_pct = (
                server.get_effective_cpu_usage()
                - server.get_historical_cpu_usage()
            )

            simulated_memory_kb = server.simulated_memory_usage_kb

            cpu_usage += (
                max(0.0, simulated_cpu_pct)
                / 100.0
                * cpu_capacity
            )

            memory_usage += simulated_memory_kb

            predicted_cpu_usage += min(
                cpu_capacity,
                cpu_usage
            )

            predicted_memory_usage += min(
                memory_capacity,
                memory_usage
            )

            total_cpu_capacity += cpu_capacity
            total_memory_capacity += memory_capacity

        if total_cpu_capacity <= 0 or total_memory_capacity <= 0:
            raise ValueError(
                "Cannot calculate predicted pressure: "
                "no valid server predictions."
            )

        return {
            "predicted_cpu_pct": (
                predicted_cpu_usage / total_cpu_capacity * 100.0
            ),
            "predicted_memory_pct": (
                predicted_memory_usage / total_memory_capacity * 100.0
            ),
            "forecast_timestamp": timestamp + 300
        }

    def should_scale_out(self, pressure):
        return (
            pressure["predicted_cpu_pct"] >= self.scale_out_threshold
            or pressure["predicted_memory_pct"] >= self.scale_out_threshold
        )

    def should_scale_in(self, pressure):
        return (
            pressure["predicted_cpu_pct"] <= self.scale_in_threshold
            and pressure["predicted_memory_pct"] <= self.scale_in_threshold
        )

    def is_cooldown_complete(self, timestamp):
        if self.last_scaling_time is None:
            return True

        return (
            timestamp - self.last_scaling_time
            >= self.cooldown_seconds
        )

    def evaluate(self, timestamp, servers):
        pressure = self.calculate_predicted_pressure(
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
                "reason": "Predicted resource pressure is high",
                **pressure
            }

        if self.should_scale_in(pressure):
            return {
                "action": "scale_in",
                "reason": "Predicted resource pressure is low",
                **pressure
            }

        return {
            "action": "none",
            "reason": "Resource pressure is within acceptable limits",
            **pressure
        }

    def record_scaling(self, timestamp):
        self.last_scaling_time = timestamp
