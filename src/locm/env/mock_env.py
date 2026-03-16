"""Minimal mock env for testing without flybody/MuJoCo."""
from typing import Any, Dict, Tuple

import numpy as np

from locm.env.types import EnvSpec, get_spec, reward_components
from locm.utils.logging import get_logger

logger = get_logger(__name__)


class MockFlyEnv:
    """Gym-like env with configurable obs/action dims for walk or flight."""

    def __init__(self, mode: str = "walk", seed: int = 0):
        self.spec = get_spec(mode)
        self.rng = np.random.default_rng(seed)
        self._obs = self.rng.standard_normal(self.spec.obs_dim).astype(np.float32)
        self._prev_action = None
        self._step_count = 0

    def reset(self) -> Tuple[np.ndarray, Dict[str, Any]]:
        self._obs = self.rng.standard_normal(self.spec.obs_dim).astype(np.float32)
        self._prev_action = None
        self._step_count = 0
        return self._obs.copy(), {"env_version": self.spec.env_version}

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        action = np.asarray(action, dtype=np.float32)
        if action.size != self.spec.action_dim:
            raise ValueError(f"Action dim {action.size} != {self.spec.action_dim}")
        rewards = reward_components(
            self._obs, action, self._obs, prev_action=self._prev_action
        )
        r = sum(rewards.values())
        self._obs = self._obs + 0.1 * action[: self.spec.obs_dim] if action.size >= self.spec.obs_dim else self._obs + 0.1 * self.rng.standard_normal(self.spec.obs_dim).astype(np.float32)
        self._prev_action = action
        self._step_count += 1
        done = self._step_count >= 1000
        return self._obs.copy(), r, done, False, {"reward_components": rewards}

    @property
    def observation_space(self) -> Dict[str, int]:
        return {"shape": (self.spec.obs_dim,)}

    @property
    def action_space(self) -> Dict[str, int]:
        return {"shape": (self.spec.action_dim,)}
