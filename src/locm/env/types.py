"""Observation/action specs and reward structure for LOCM envs."""
from typing import Any, Dict, NamedTuple, Optional

import numpy as np


class EnvSpec(NamedTuple):
    """Obs and action dimensions; used for logging and model setup."""
    obs_dim: int
    action_dim: int
    walk_action_dim: int = 59
    flight_action_dim: int = 12
    env_version: str = "0.1"


def get_spec(mode: str) -> EnvSpec:
    """Return spec for walk or flight mode. Unified obs_dim TBD from flybody."""
    if mode == "walk":
        return EnvSpec(obs_dim=128, action_dim=59, walk_action_dim=59, flight_action_dim=12)
    if mode == "flight":
        return EnvSpec(obs_dim=128, action_dim=12, walk_action_dim=59, flight_action_dim=12)
    raise ValueError(f"Unknown mode: {mode}")


def reward_components(
    obs: np.ndarray,
    action: np.ndarray,
    next_obs: np.ndarray,
    *,
    target_velocity: float = 0.03,
    prev_action: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """
    Composite reward components (task, smooth, energy, alive).
    Placeholder: real implementation uses flybody state (velocity, etc.).
    """
    r_task = 0.0  # velocity tracking
    r_smooth = 0.0 if prev_action is None else -float(np.sum((action - prev_action) ** 2))
    r_energy = -float(np.sum(action ** 2))
    r_alive = 1.0
    return {"task": r_task, "smooth": r_smooth, "energy": r_energy, "alive": r_alive}
