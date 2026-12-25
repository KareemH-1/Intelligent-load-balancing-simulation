
import numpy as np


class DQNStateBuilder:
    SERVER_FEATURES = 16
    REQUEST_NUMERIC_FEATURES = 3

    # Queue counts and the expected finish time are scaled with log1p instead
    QUEUE_CAP = 1000.0

    def __init__(
        self,
        servers,
        predictor,
        request_types,
        max_execution_time=45,
        max_active_requests=20,
        max_queue_length=20,
        max_recent_assignments=10,
        max_seconds_since_assignment=300
    ):
        self.predictor = predictor
        self.server_ids = sorted(servers.keys())

        self.request_types = list(request_types)
        self.request_type_indices = {}

        for index, request_type in enumerate(self.request_types):
            self.request_type_indices[request_type] = index

        if not self.request_types:
            raise ValueError("At least one request type is required.")

        if max_execution_time <= 0:
            raise ValueError("Maximum execution time must be positive.")

        if max_active_requests <= 0 or max_queue_length <= 0:
            raise ValueError("Request count limits must be positive.")

        self.max_execution_time = max_execution_time
        self.max_active_requests = max_active_requests
        self.max_queue_length = max_queue_length
        self.max_recent_assignments = max_recent_assignments
        self.max_seconds_since_assignment = max_seconds_since_assignment

        self.max_cpu_capacity = 0.0
        self.max_memory_capacity = 0.0

        for server in servers.values():
            cpu_capacity = server.historical_state["cpu_capacity_mhz"]
            memory_capacity = server.historical_state["memory_capacity_kb"]

            self.max_cpu_capacity = max(
                self.max_cpu_capacity,
                cpu_capacity
            )

            self.max_memory_capacity = max(
                self.max_memory_capacity,
                memory_capacity
            )

        if self.max_cpu_capacity <= 0:
            raise ValueError("Invalid maximum CPU capacity.")

        if self.max_memory_capacity <= 0:
            raise ValueError("Invalid maximum memory capacity.")

        self.action_size = len(self.server_ids)

        self.state_size = (
            self.action_size * self.SERVER_FEATURES
            + self.REQUEST_NUMERIC_FEATURES
            + len(self.request_types)
        )

    def scale_queue(self, value):
        return float(np.clip(
            np.log1p(max(float(value), 0.0)) / np.log1p(self.QUEUE_CAP),
            0.0, 1.0
        ))

    def normalize(self, value, maximum):
        if maximum <= 0:
            return 0.0

        return float(np.clip(value / maximum, 0.0, 1.0))

    def build_server_features(self, server, prediction, timestamp=None,
                              is_last_chosen=False, request_type=None):
        current_cpu = server.get_effective_cpu_usage()
        current_memory = server.get_effective_memory_usage_pct()

        if prediction is not None:
            predicted_cpu = prediction["predicted_cpu_pct"]
            predicted_memory = prediction["predicted_memory_pct"]
        else:
            predicted_cpu = current_cpu
            predicted_memory = current_memory

        historical_state = server.historical_state

        cpu_capacity = historical_state["cpu_capacity_mhz"]
        memory_capacity = historical_state["memory_capacity_kb"]

        active_requests = len(server.active_requests)
        queued_requests = len(server.request_queue)

        observation_age = historical_state.get(
            "observation_age_seconds",
            0
        )

        recent_assignments = server.peek_recent_load(timestamp)

        if server.last_assigned_at is None or timestamp is None:
            seconds_since_assignment = self.max_seconds_since_assignment
        else:
            seconds_since_assignment = max(
                0.0,
                timestamp - server.last_assigned_at
            )

        features = [
            self.normalize(current_cpu, 100.0),
            self.normalize(current_memory, 100.0),
            self.normalize(predicted_cpu, 100.0),
            self.normalize(predicted_memory, 100.0),
            self.scale_queue(active_requests),
            self.scale_queue(queued_requests),
            self.normalize(cpu_capacity, self.max_cpu_capacity),
            self.normalize(memory_capacity, self.max_memory_capacity),
            float(server.is_available),
            float(server.is_standby),
            self.normalize(observation_age, 300.0),
            self.normalize(recent_assignments, self.max_recent_assignments),
            self.normalize(
                seconds_since_assignment,
                self.max_seconds_since_assignment
            ),
            float(bool(is_last_chosen)),
            (
                server.locality.affinity(
                    server.vm_id, request_type, timestamp
                )
                if (server.locality is not None and request_type is not None)
                else 0.0
            ),
            # Expected finish time for this request's class: the hand rule's
            # ratio, given to the network explicitly while its components stay
            # in the state so a correction can be learned.
            self.scale_queue(
                (
                    len(server.active_requests)
                    + len(server.request_queue) + 1.0
                )
                / (
                    server.locality.speed(
                        server.vm_id, request_type, timestamp
                    )
                    if (server.locality is not None
                        and request_type is not None)
                    else 1.0
                )
            )
        ]

        return features

    def build_request_features(self, request):
        request_type = request.request_type

        if request_type not in self.request_type_indices:
            raise ValueError(
                f"Unknown request type: {request_type}"
            )

        request_type_encoding = [0.0] * len(self.request_types)

        request_type_index = self.request_type_indices[request_type]

        request_type_encoding[request_type_index] = 1.0

        features = [
            self.normalize(request.cpu_demand_pct, 100.0),
            self.normalize(
                request.memory_demand_kb,
                self.max_memory_capacity
            ),
            self.normalize(
                request.execution_time,
                self.max_execution_time
            )
        ]

        features.extend(request_type_encoding)

        return features

   
    def build_action_mask(self, servers, request):
        action_mask = []
    
        for vm_id in self.server_ids:
            server = servers[vm_id]
    
            is_eligible = (
                server.is_available
                and server.is_active
            )
    
            action_mask.append(is_eligible)
    
        return np.array(action_mask, dtype=np.bool_)
    

    def build_state(self, servers, request, timestamp):
        if sorted(servers.keys()) != self.server_ids:
            raise ValueError(
                "Server pool changed after state builder initialization."
            )

        predictions = self.predictor.predict(timestamp)

        state_features = []

        for vm_id in self.server_ids:
            server = servers[vm_id]

            prediction = predictions.get(vm_id)

            server_features = self.build_server_features(
                server,
                prediction,
                timestamp
            )

            state_features.extend(server_features)

        request_features = self.build_request_features(request)

        state_features.extend(request_features)

        state = np.array(state_features, dtype=np.float32)

        action_mask = self.build_action_mask(servers, request)

        if not np.all(np.isfinite(state)):
            raise ValueError("DQN state contains invalid numerical values.")

        return state, action_mask

    def get_server_id(self, action):
        if action < 0 or action >= self.action_size:
            raise ValueError("Invalid DQN action.")

        return self.server_ids[action]

    def get_action(self, vm_id):
        if vm_id not in self.server_ids:
            raise ValueError("Unknown server ID.")

        return self.server_ids.index(vm_id)
