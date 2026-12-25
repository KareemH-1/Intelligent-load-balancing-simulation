"""Per-machine scoring head: one shared network, one score per candidate."""

from pathlib import Path

import random

import numpy as np
import torch
import torch.nn as nn

from ai.dqn.network import DQNNetwork


GLOBAL_FEATURES = 14
SERVER_FEATURES = 16


class CandidateScorer(nn.Module):
    def __init__(self, global_size=GLOBAL_FEATURES, server_size=SERVER_FEATURES,
                 hidden_size=64):
        super().__init__()

        self.global_size = global_size
        self.server_size = server_size

        self.network = nn.Sequential(
            nn.Linear(global_size + server_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, global_state, candidate_matrix):
        """global_state: [B, G]; candidate_matrix: [B, N, S] -> [B, N]."""
        batch, count, _ = candidate_matrix.shape

        expanded = global_state.unsqueeze(1).expand(batch, count, -1)

        combined = torch.cat([expanded, candidate_matrix], dim=2)

        scores = self.network(combined.reshape(batch * count, -1))

        return scores.reshape(batch, count)


class ScoringAgent:
    def __init__(
        self,
        learning_rate=0.001,
        gamma=0.9,
        epsilon=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.9995,
        batch_size=64,
        replay_capacity=8000,
        target_update_frequency=200,
        temperature=1.0
    ):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.scorer = CandidateScorer().to(self.device)
        self.target = CandidateScorer().to(self.device)
        self.target.load_state_dict(self.scorer.state_dict())
        self.target.eval()

        self.optimizer = torch.optim.Adam(
            self.scorer.parameters(), lr=learning_rate
        )

        self.loss_function = nn.SmoothL1Loss()

        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.replay_capacity = replay_capacity
        self.target_update_frequency = target_update_frequency

        self.memory = []
        self.learning_steps = 0
        self.loss_history = []

        self.random = np.random.default_rng(2026)
        self.temperature = temperature

    def scores(self, global_state, candidate_matrix):
        with torch.no_grad():
            tensor = torch.as_tensor(
                candidate_matrix, dtype=torch.float32, device=self.device
            ).unsqueeze(0)

            global_tensor = torch.as_tensor(
                global_state, dtype=torch.float32, device=self.device
            ).unsqueeze(0)

            return self.scorer(global_tensor, tensor)[0].cpu().numpy()

    def select(self, global_state, candidate_matrix, mask, tie_break):
        """mask: bool per candidate. tie_break: per-candidate score, lower first."""
        valid = np.flatnonzero(mask)

        if len(valid) == 0:
            return None

        if len(valid) == 1:
            return int(valid[0])

        if self.epsilon > 0 and self.random.random() < self.epsilon:
            return int(self.random.choice(valid))

        values = self.scores(global_state, candidate_matrix)

        # Sample from the softmax; an argmax makes every decision agree.
        scaled = (values[valid] - values[valid].max()) / max(
            self.temperature, 1e-6
        )

        weights = np.exp(scaled)
        weights = weights / weights.sum()

        return int(self.random.choice(valid, p=weights))

    def remember(self, transition):
        self.memory.append(transition)

        if len(self.memory) > self.replay_capacity:
            self.memory.pop(0)

    def _pad(self, transitions, key):
        max_count = max(len(item[key]) for item in transitions)

        matrix = np.zeros(
            (len(transitions), max_count, SERVER_FEATURES), dtype=np.float32
        )

        mask = np.zeros((len(transitions), max_count), dtype=np.bool_)

        for index, item in enumerate(transitions):
            count = len(item[key])
            matrix[index, :count] = item[key]
            mask[index, :count] = True

        return matrix, mask

    def learn(self):
        if len(self.memory) < self.batch_size:
            return None

        batch = self.random.choice(
            len(self.memory), size=self.batch_size, replace=False
        )

        transitions = [self.memory[index] for index in batch]

        candidates, mask = self._pad(transitions, "candidates")
        next_candidates, next_mask = self._pad(transitions, "next_candidates")

        global_states = torch.as_tensor(
            np.array([item["global"] for item in transitions]),
            dtype=torch.float32, device=self.device
        )

        next_globals = torch.as_tensor(
            np.array([item["next_global"] for item in transitions]),
            dtype=torch.float32, device=self.device
        )

        actions = torch.as_tensor(
            np.array([item["action"] for item in transitions]),
            dtype=torch.long, device=self.device
        )

        rewards = torch.as_tensor(
            np.array([item["reward"] for item in transitions]),
            dtype=torch.float32, device=self.device
        )

        candidate_tensor = torch.as_tensor(
            candidates, dtype=torch.float32, device=self.device
        )

        mask_tensor = torch.as_tensor(
            mask, dtype=torch.bool, device=self.device
        )

        scores = self.scorer(global_states, candidate_tensor)

        values = scores.gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            next_scores = self.target(
                next_globals,
                torch.as_tensor(
                    next_candidates, dtype=torch.float32, device=self.device
                )
            )

            next_mask = torch.as_tensor(
                next_mask, dtype=torch.bool, device=self.device
            )

            best_next = next_scores.masked_fill(~next_mask, -1e9).max(dim=1).values

            has_next = next_mask.any(dim=1)

            targets = rewards + self.gamma * torch.where(
                has_next, best_next, torch.zeros_like(best_next)
            )

        loss = self.loss_function(values, targets)

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.scorer.parameters(), 1.0)
        self.optimizer.step()

        self.learning_steps += 1
        self.loss_history.append(float(loss.item()))

        if self.learning_steps % self.target_update_frequency == 0:
            self.target.load_state_dict(self.scorer.state_dict())

        return float(loss.item())

    def decay(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def save(self, path, extra=None):
        payload = {
            "scorer": self.scorer.state_dict(),
            "target": self.target.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "epsilon": self.epsilon,
            "learning_steps": self.learning_steps
        }

        if extra:
            payload.update(extra)

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, path)

    def load(self, path):
        checkpoint = torch.load(
            path, map_location=self.device, weights_only=False
        )

        self.scorer.load_state_dict(checkpoint["scorer"])
        self.target.load_state_dict(checkpoint.get("target", checkpoint["scorer"]))

        if "optimizer" in checkpoint:
            self.optimizer.load_state_dict(checkpoint["optimizer"])

        self.epsilon = checkpoint.get("epsilon", self.epsilon)
        self.learning_steps = checkpoint.get("learning_steps", 0)

        return checkpoint
