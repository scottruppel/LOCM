"""Unified wrapper for flybody (or mock) with obs/action and reward API."""
from typing import Any, Dict, Optional, Tuple

import numpy as np

from locm.env.types import EnvSpec, get_spec
from locm.env.mock_env import MockFlyEnv
from locm.utils.logging import get_logger

logger = get_logger(__name__)

try:
    # Optional: from flybody or dm_control env
    _FLYBODY_AVAILABLE = False
except Exception:
    _FLYBODY_AVAILABLE = False


def make_env(mode: str = "walk", seed: int = 0, use_mock: bool = True):
    """
    Return env with unified obs/action and reward.
    If use_mock or flybody not available, returns MockFlyEnv.
    """
    if use_mock or not _FLYBODY_AVAILABLE:
        env = MockFlyEnv(mode=mode, seed=seed)
        logger.info("Using MockFlyEnv for mode=%s (flybody not used)", mode)
        return env
    # TODO: instantiate real flybody env and wrap reward
    raise NotImplementedError("Flybody wrapper not implemented; use use_mock=True")
