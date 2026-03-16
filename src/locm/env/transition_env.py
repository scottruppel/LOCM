"""Transition scenario: walk then commanded 'fly' trigger; track success."""
from typing import Any, Dict, Tuple

import numpy as np

from locm.env.types import get_spec
from locm.env.mock_env import MockFlyEnv
from locm.utils.logging import get_logger

logger = get_logger(__name__)


class TransitionEnv(MockFlyEnv):
    """Mock env with gait_mode in obs; transition success when mode switches and steps survive."""

    def __init__(self, seed: int = 0, walk_steps_before_fly: int = 50):
        super().__init__(mode="walk", seed=seed)
        self.walk_steps_before_fly = walk_steps_before_fly
        self._step_count = 0
        self._gait_mode = 0  # 0 walk, 1 flight
        self._obs_with_mode = None

    def reset(self) -> Tuple[np.ndarray, Dict[str, Any]]:
        obs, info = super().reset()
        self._gait_mode = 0
        self._obs_with_mode = np.concatenate([obs, np.array([0.0], dtype=np.float32)])
        return self._obs_with_mode.copy(), info

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        self._step_count += 1
        if self._step_count >= self.walk_steps_before_fly:
            self._gait_mode = 1
        self._obs_with_mode = np.concatenate([
            self._obs_with_mode[:-1],
            np.array([float(self._gait_mode)], dtype=np.float32),
        ])
        obs_in = self._obs_with_mode[:-1]
        obs2, r, done, truncated, info = super().step(action)
        self._obs_with_mode = np.concatenate([obs2, np.array([float(self._gait_mode)], dtype=np.float32)])
        info["gait_mode"] = self._gait_mode
        info["transition_occurred"] = self._gait_mode == 1
        return self._obs_with_mode.copy(), r, done, truncated, info
