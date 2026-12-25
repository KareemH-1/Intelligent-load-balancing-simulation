
class SimulationMetrics:

    @staticmethod
    def calculate(results, workload=None):
        workload = workload or {}
        completed = results["completed_requests"]
        servers = results["server_states"]
        utilization = results["resource_utilization"]

        response_times = [
            request.response_time
            for request in completed
            if request.response_time is not None
        ]

        waiting_times = [
            request.waiting_time
            for request in completed
            if request.waiting_time is not None
        ]
        
        waiting_times.sort()
        if waiting_times:
            p95_waiting_index = max(
                0,
                int(0.95 * len(waiting_times) + 0.999999) - 1
            )

            p95_waiting_time = waiting_times[p95_waiting_index]
        else:
            p95_waiting_time = 0.0

        response_times.sort()

        if response_times:
            average_response_time = (
                sum(response_times) / len(response_times)
            )

            p95_index = max(
                0,
                int(0.95 * len(response_times) + 0.999999) - 1
            )

            p95_response_time = response_times[p95_index]

        else:
            average_response_time = 0.0
            p95_response_time = 0.0

        average_waiting_time = (
            sum(waiting_times) / len(waiting_times)
            if waiting_times else 0.0
        )

        active_server_ids = results.get(
            "active_server_ids",
            list(servers.keys())
        )

        completion_counts = [
            servers[vm_id]["completed_requests"]
            for vm_id in active_server_ids
            if vm_id in servers
        ]

        if completion_counts:
            average_completions = (
                sum(completion_counts) / len(completion_counts)
            )

            completion_variance = sum(
                (count - average_completions) ** 2
                for count in completion_counts
            ) / len(completion_counts)

            completion_std_dev = completion_variance ** 0.5

        else:
            completion_std_dev = 0.0

        final_cpu_values = [
            state["effective_cpu_pct"]
            for state in servers.values()
            if state["effective_cpu_pct"] is not None
        ]

        final_memory_values = [
            state["effective_memory_pct"]
            for state in servers.values()
            if state["effective_memory_pct"] is not None
        ]

        average_final_cpu = (
            sum(final_cpu_values) / len(final_cpu_values)
            if final_cpu_values else 0.0
        )

        average_final_memory = (
            sum(final_memory_values) / len(final_memory_values)
            if final_memory_values else 0.0
        )

        total_requests = results["total_requests"]
        scaling_history = results.get("scaling_history", [])

        successful_scaling_events = [
            event
            for event in scaling_history
            if event["server_id"] is not None
        ]

        scale_out_count = sum(
            1
            for event in successful_scaling_events
            if event.get("event") == "added"
            or (
                event.get("event") is None
                and event["action"] == "scale_out"
            )
        )

        scale_in_count = sum(
            1
            for event in successful_scaling_events
            if event.get("event") == "removed"
            or (
                event.get("event") is None
                and event["action"] == "scale_in"
            )
        )
        # Completions per server-second, so a machine that joined the pool
        # halfway through is not punished for the time it was not there.
        assigned_counts = [
            state.get("completed_requests", 0)
            / state["active_seconds"]
            * 1000.0
            for state in servers.values()
            if state.get("active_seconds", 0) > 0
        ]

        load_imbalance_cv_pct, jain_index, busiest_share_pct = (
            SimulationMetrics.distribution_metrics(assigned_counts)
        )

        recovery_seconds = SimulationMetrics.recovery_time(
            results.get("timeline", []),
            workload
        )

        server_seconds, mean_pool_size = SimulationMetrics.capacity_metrics(
            results.get("timeline", [])
        )

        return {
            # Request performance
            "average_response_time": average_response_time,
            "p95_response_time": p95_response_time,
            "average_waiting_time": average_waiting_time,

            # Throughput and reliability
            "throughput": results["throughput"],
            "completion_rate_pct": (
                results["completed_count"] / total_requests * 100
                if total_requests else 0.0
            ),
            "rejection_rate_pct": (
                results["rejected_count"] / total_requests * 100
                if total_requests else 0.0
            ),

            # Load distribution
            "completion_std_dev": completion_std_dev,
            "average_load_std_dev_pct": (
                utilization["average_load_std_dev_pct"]
            ),
            "average_load_cv": utilization["average_load_cv"],

            # Time-averaged resource utilization
            "average_cpu_utilization_pct": (
                utilization["average_cpu_utilization_pct"]
            ),
            "average_memory_utilization_pct": (
                utilization["average_memory_utilization_pct"]
            ),

            # final resource utilization
            "average_final_cpu_pct": average_final_cpu,
            "average_final_memory_pct": average_final_memory,

            "average_active_servers": (
                utilization["average_active_servers"]
            ),
            "average_active_standby_servers": (
                utilization["average_active_standby_servers"]
            ),
            
            # Scaling events
            "scale_out_count": scale_out_count,
            "scale_in_count": scale_in_count,
            "total_scaling_events": len(successful_scaling_events),
            
            "pending_rate_pct": (
                results["pending_count"] / total_requests * 100
                if total_requests else 0.0
            ),
            "p95_waiting_time": p95_waiting_time,

            # How much of the offered work the latency figures describe.
            "unserved_requests": total_requests - len(completed),
            "latency_coverage_pct": (
                len(completed) / total_requests * 100
                if total_requests else 0.0
            ),

            # Distribution across servers
            "load_imbalance_cv_pct": load_imbalance_cv_pct,
            "jain_fairness_index": jain_index,
            "busiest_server_share_pct": busiest_share_pct,

            # Recovery
            "burst_recovery_seconds": recovery_seconds,

            # Capacity cost
            "server_seconds": server_seconds,
            "mean_pool_size": mean_pool_size
        }

    @staticmethod
    def capacity_metrics(timeline):
        """Total server-seconds consumed and the mean pool size."""
        if len(timeline) < 2:
            return 0.0, 0.0

        total = 0.0

        for index in range(len(timeline) - 1):
            elapsed = timeline[index + 1]["time"] - timeline[index]["time"]
            total += timeline[index]["active_servers"] * elapsed

        span = timeline[-1]["time"] - timeline[0]["time"]

        return total, (total / span if span > 0 else 0.0)

    @staticmethod
    def window_metrics(results, windows):
        """Completion, latency and capacity inside a time window.

        Requests are counted by when they arrived, so a window measures the
        load it offered as well as what came back.
        """
        completed = results.get("completed_requests", [])
        rejected = results.get("rejected_requests", [])
        pending = results.get("pending_requests", [])
        timeline = results.get("timeline", [])

        rows = []

        for window in windows:
            start = window["start"]
            end = window["end"]

            arrived = [
                request for request in completed + rejected + pending
                if start <= request.arrival_time < end
            ]

            finished = [
                request for request in completed
                if start <= request.arrival_time < end
            ]

            response_times = sorted(
                request.response_time
                for request in finished
                if request.response_time is not None
            )

            if response_times:
                mean_response = sum(response_times) / len(response_times)
                index = max(0, int(0.95 * len(response_times) + 0.999999) - 1)
                p95_response = response_times[index]
            else:
                mean_response = None
                p95_response = None

            capacity = [
                sample for sample in timeline
                if start <= sample["time"] < end
            ]

            server_seconds = 0.0

            for index in range(len(capacity)):
                if index + 1 < len(capacity):
                    until = capacity[index + 1]["time"]
                else:
                    until = min(end, timeline[-1]["time"] if timeline else end)

                elapsed = max(0.0, until - capacity[index]["time"])
                server_seconds += capacity[index]["active_servers"] * elapsed

            rows.append({
                "label": window["label"],
                "start": start,
                "end": end,
                "requests": len(arrived),
                "completed": len(finished),
                "completion_rate_pct": (
                    len(finished) / len(arrived) * 100 if arrived else 0.0
                ),
                "mean_response_time": mean_response,
                "p95_response_time": p95_response,
                "server_seconds": server_seconds,
                "mean_pool_size": (
                    sum(sample["active_servers"] for sample in capacity)
                    / len(capacity) if capacity else 0.0
                )
            })

        return rows

    @staticmethod
    def distribution_metrics(counts):
        counts = [float(count) for count in counts if count is not None]

        if not counts:
            return 0.0, 1.0, 0.0

        total = sum(counts)

        if total <= 0:
            return 0.0, 1.0, 0.0

        average = total / len(counts)

        variance = sum(
            (count - average) ** 2 for count in counts
        ) / len(counts)

        standard_deviation = variance ** 0.5

        coefficient_of_variation = (
            standard_deviation / average * 100.0
            if average > 0 else 0.0
        )

        squared_sum = sum(count ** 2 for count in counts)

        jain_index = (
            total ** 2 / (len(counts) * squared_sum)
            if squared_sum > 0 else 1.0
        )

        busiest_share = max(counts) / total * 100.0

        return coefficient_of_variation, jain_index, busiest_share

    @staticmethod
    def recovery_time(timeline, workload):
        """Seconds from the end of the burst until the pool is back to normal.

        Normal means the number of requests waiting or in service is no higher
        than it was before the burst started, held for two samples.
        """
        burst_end = workload.get("burst_end")

        if not timeline or burst_end is None:
            return None

        burst_start = workload.get("burst_start", 0.0)

        before = [
            sample
            for sample in timeline
            if sample["time"] <= burst_start
        ]

        if not before:
            return None

        baseline_servers = max(
            sample["active_servers"] for sample in before
        )

        cpu_values = sorted(
            sample["mean_cpu_pct"] for sample in before
        )

        baseline_cpu = cpu_values[len(cpu_values) // 2]

        cpu_ceiling = baseline_cpu * 1.25

        after = [
            sample
            for sample in timeline
            if sample["time"] >= burst_end
        ]

        for index in range(len(after) - 1):
            current = after[index]
            following = after[index + 1]

            if (
                current["active_servers"] <= baseline_servers
                and following["active_servers"] <= baseline_servers
                and current["mean_cpu_pct"] <= cpu_ceiling
            ):
                return round(current["time"] - burst_end, 1)

        return None
