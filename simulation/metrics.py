
class SimulationMetrics:
    @staticmethod
    def calculate(results):
        completed = results["completed_requests"]
        servers = results["server_states"]

        response_times = [
            request.response_time
            for request in completed
        ]

        waiting_times = [
            request.waiting_time
            for request in completed
        ]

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

        if waiting_times:
            average_waiting_time = (
                sum(waiting_times) / len(waiting_times)
            )
        else:
            average_waiting_time = 0.0

        completion_counts = [
            state["completed_requests"]
            for state in servers.values()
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

        duration = results["duration"]

        return {
            "average_response_time": average_response_time,
            "p95_response_time": p95_response_time,
            "average_waiting_time": average_waiting_time,
            "throughput": results["throughput"],
            "completion_std_dev": completion_std_dev,
            "average_final_cpu_pct": average_final_cpu,
            "average_final_memory_pct": average_final_memory,
            "completion_rate_pct": (
                results["completed_count"]
                / results["total_requests"] * 100
                if results["total_requests"] else 0.0
            ),
            "rejection_rate_pct": (
                results["rejected_count"]
                / results["total_requests"] * 100
                if results["total_requests"] else 0.0
            ),
        }
