
from simulation.request import Request
from ai.dqn.reward import DQNRewardCalculator


def create_completed_request(
    execution_time,
    response_time,
    waiting_time
):
    request = Request(
        request_id=1,
        arrival_time=0.0,
        cpu_demand_pct=10.0,
        memory_demand_kb=100000.0,
        execution_time=execution_time,
        request_type="light"
    )

    request.start_time = waiting_time
    request.completion_time = response_time
    request.response_time = response_time
    request.waiting_time = waiting_time

    return request


def main():
    calculator = DQNRewardCalculator()

    server_state = {
        "effective_cpu_pct": 40.0,
        "effective_memory_pct": 30.0
    }

    print("Testing successful request...")

    request = create_completed_request(
        execution_time=10.0,
        response_time=10.0,
        waiting_time=0.0
    )

    reward = calculator.calculate_completion_reward(
        request,
        server_state
    )

    print("Successful request reward:", reward)

    assert 0.0 <= reward <= 1.0

    print("\nTesting waiting time penalty...")

    request_with_waiting = create_completed_request(
        execution_time=10.0,
        response_time=15.0,
        waiting_time=5.0
    )

    waiting_reward = calculator.calculate_completion_reward(
        request_with_waiting,
        server_state
    )

    print("Reward without waiting:", reward)
    print("Reward with waiting:", waiting_reward)

    assert waiting_reward < reward

    print("\nTesting processing slowdown penalty...")

    slow_request = create_completed_request(
        execution_time=10.0,
        response_time=20.0,
        waiting_time=0.0
    )

    slow_reward = calculator.calculate_completion_reward(
        slow_request,
        server_state
    )

    print("Reward with processing slowdown:", slow_reward)

    assert slow_reward < reward

    print("\nTesting resource pressure penalty...")

    overloaded_server_state = {
        "effective_cpu_pct": 95.0,
        "effective_memory_pct": 90.0
    }

    overloaded_reward = calculator.calculate_completion_reward(
        request,
        overloaded_server_state
    )

    print("Reward under normal pressure:", reward)
    print("Reward under high pressure:", overloaded_reward)

    assert overloaded_reward < reward

    print("\nTesting rejection penalty...")

    rejection_reward = calculator.calculate_rejection_reward()

    print("Rejection reward:", rejection_reward)

    assert rejection_reward == -1.0

    print("\nAll DQN reward tests passed.")


if __name__ == "__main__":
    main()
