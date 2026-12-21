
class SimulationMetrics:

    @staticmethod
    def calculate(results):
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
            if event["action"] == "scale_out"
        )
        
        scale_in_count = sum(
            1
            for event in successful_scaling_events
            if event["action"] == "scale_in"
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
            "p95_waiting_time": p95_waiting_time
        }
