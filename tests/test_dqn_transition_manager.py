
import numpy as np

from ai.dqn.transition_manager import DQNTransitionManager
from ai.dqn.reward import DQNRewardCalculator
from simulation.request import Request


class TestAgent:
    def __init__(self, action_size):
        self.action_size = action_size
        self.experiences = []

    def remember(
        self,
        state,
        action,
        reward,
        next_state,
        done,
        next_action_mask
    ):
        self.experiences.append({
            "state": state,
            "action": action,
            "reward": reward,
            "next_state": next_state,
            "done": done,
            "next_action_mask": next_action_mask
        })

    def learn(self):
        return None


def create_completed_request(request_id):
    request = Request(
        request_id=request_id,
        arrival_time=0.0,
        cpu_demand_pct=10.0,
        memory_demand_kb=100000.0,
        execution_time=10.0,
        request_type="light"
    )

    request.start_time = 0.0
    request.completion_time = 10.0
    request.response_time = 10.0
    request.waiting_time = 0.0

    return request


def main():
    agent = TestAgent(action_size=3)

    reward_calculator = DQNRewardCalculator()

    manager = DQNTransitionManager(
        agent,
        reward_calculator
    )

    server_state = {
        "effective_cpu_pct": 40.0,
        "effective_memory_pct": 30.0
    }

    state_a = np.zeros(10, dtype=np.float32)
    state_b = np.ones(10, dtype=np.float32)
    state_c = np.full(10, 2.0, dtype=np.float32)

    mask = np.array([True, True, False])

    print("Testing completion before next arrival...")

    manager.record_action(
        1,
        state_a,
        0,
        server_state
    )

    manager.record_completion(
        create_completed_request(1)
    )

    assert len(agent.experiences) == 0

    manager.observe_decision_state(state_b, mask)

    assert len(agent.experiences) == 1
    assert np.array_equal(
        agent.experiences[0]["next_state"],
        state_b
    )

    print("Experience stored after next state became available.")

    print("\nTesting next arrival before completion...")

    manager.record_action(
        2,
        state_b,
        1,
        server_state
    )

    manager.observe_decision_state(state_c, mask)

    assert len(agent.experiences) == 1

    manager.record_completion(
        create_completed_request(2)
    )

    assert len(agent.experiences) == 2
    assert np.array_equal(
        agent.experiences[1]["next_state"],
        state_c
    )

    print("Experience stored after reward became available.")

    print("\nTesting terminal transition...")

    manager.record_action(
        3,
        state_c,
        0,
        server_state
    )

    manager.record_completion(
        create_completed_request(3)
    )

    manager.finish_episode()

    assert len(agent.experiences) == 3
    assert agent.experiences[2]["done"] is True
    assert not np.any(agent.experiences[2]["next_action_mask"])

    print("Terminal transition stored correctly.")

    print("\nTesting unfinished request...")

    manager.record_action(
        4,
        state_a,
        1,
        server_state
    )

    manager.finish_episode()

    assert len(agent.experiences) == 3
    assert manager.discarded_transitions == 1

    print("Unfinished transition discarded correctly.")

    print("\nStored transitions:", manager.stored_transitions)
    print("Discarded transitions:", manager.discarded_transitions)

    print("\nAll DQN transition manager tests passed.")


if __name__ == "__main__":
    main()
