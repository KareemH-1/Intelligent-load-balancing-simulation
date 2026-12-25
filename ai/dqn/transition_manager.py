
import numpy as np


class DQNTransitionManager:
    def __init__(self, agent, reward_calculator):
        self.agent = agent
        self.reward_calculator = reward_calculator

        self.pending_transitions = {}
        self.last_decision_request_id = None

        self.stored_transitions = 0
        self.discarded_transitions = 0

        # Episode return, so a training curve can be reported per episode.
        self.episode_return = 0.0

    def observe_decision_state(self, state, action_mask):
        previous_id = self.last_decision_request_id

        if previous_id is not None:
            transition = self.pending_transitions.get(previous_id)

            if transition is not None:
                transition["next_state"] = np.asarray(
                    state,
                    dtype=np.float32
                ).copy()

                transition["next_action_mask"] = np.asarray(
                    action_mask,
                    dtype=np.bool_
                ).copy()

                self.try_store_transition(previous_id)

        self.last_decision_request_id = None

    def record_action(
        self,
        request,
        state,
        action,
        server_state
    ):
        request_id = request.request_id

        if request_id in self.pending_transitions:
            raise ValueError(
                f"Request {request_id} already has a pending transition."
            )

        state = np.asarray(state, dtype=np.float32)

        if state.ndim != 1 or not np.all(np.isfinite(state)):
            raise ValueError("Invalid transition state.")

        if action < 0 or action >= self.agent.action_size:
            raise ValueError("Invalid DQN action.")

        self.pending_transitions[request_id] = {
            "request": request,
            "state": state.copy(),
            "action": int(action),
            "server_state": server_state.copy(),
            "reward": None,
            "next_state": None,
            "next_action_mask": None
        }

        self.last_decision_request_id = request_id

    def record_completion(self, request):
        request_id = request.request_id

        transition = self.pending_transitions.get(request_id)

        if transition is None:
            return False

        reward = self.reward_calculator.calculate_completion_reward(
            request,
            transition["server_state"]
        )

        transition["reward"] = reward

        return self.try_store_transition(request_id)

    def try_store_transition(self, request_id):
        transition = self.pending_transitions.get(request_id)

        if transition is None:
            return False

        if transition["reward"] is None:
            return False

        if transition["next_state"] is None:
            return False

        if transition["next_action_mask"] is None:
            return False

        self.episode_return += float(transition["reward"])

        self.agent.remember(
            state=transition["state"],
            action=transition["action"],
            reward=transition["reward"],
            next_state=transition["next_state"],
            done=False,
            next_action_mask=transition["next_action_mask"]
        )

        self.agent.learn()

        del self.pending_transitions[request_id]

        self.stored_transitions += 1

        return True

    def finish_episode(self, episode_end_time):
        for request_id in list(self.pending_transitions.keys()):
            transition = self.pending_transitions[request_id]

            if transition["reward"] is None:
                transition["reward"] = (
                    self.reward_calculator.calculate_incomplete_reward(
                        request=transition["request"],
                        server_state_at_assignment=transition["server_state"],
                        episode_end_time=episode_end_time
                    )
                )

            has_next_state = (
                transition["next_state"] is not None
                and transition["next_action_mask"] is not None
            )

            if not has_next_state:
                transition["next_state"] = transition["state"].copy()

                transition["next_action_mask"] = np.zeros(
                    self.agent.action_size,
                    dtype=np.bool_
                )

            self.episode_return += float(transition["reward"])

            self.agent.remember(
                state=transition["state"],
                action=transition["action"],
                reward=transition["reward"],
                next_state=transition["next_state"],
                done=not has_next_state,
                next_action_mask=transition["next_action_mask"]
            )

            self.agent.learn()

            del self.pending_transitions[request_id]

            self.stored_transitions += 1

        self.last_decision_request_id = None
