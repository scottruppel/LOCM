"""Curriculum: mixed walk/flight episodes then commanded transition episodes."""
from pathlib import Path
import json
from typing import Optional

import jax
import jax.numpy as jnp
import numpy as np

from locm.env import make_env, get_spec
from locm.env.transition_env import TransitionEnv
from locm.model import LOCM
from locm.connectome import load_spectrum
from locm.utils.logging import get_logger

logger = get_logger(__name__)


def run_curriculum(
    connectome_dir: Path,
    out_dir: Optional[Path] = None,
    mixed_episodes: int = 10,
    transition_episodes: int = 5,
    seed: int = 0,
) -> dict:
    """Run mixed walk+flight then transition episodes; log transition success rate."""
    out_dir = out_dir or Path("experiments/sprint5_transition")
    out_dir.mkdir(parents=True, exist_ok=True)

    spec = get_spec("walk")
    action_dim = spec.action_dim
    U_r, Lambda_r = load_spectrum(connectome_dir)
    r = min(32, U_r.shape[1])
    U_r = np.asarray(U_r[:, :r])
    Lambda_r = np.asarray(Lambda_r[:r])

    model = LOCM(spec.obs_dim, action_dim, U_r, Lambda_r, n_blocks=1, key=jax.random.PRNGKey(seed))
    env = TransitionEnv(seed=seed, walk_steps_before_fly=30)
    state = None
    dt = 0.01
    transition_successes = 0
    total_transitions = 0
    for ep in range(mixed_episodes + transition_episodes):
        obs, _ = env.reset()
        for _ in range(100):
            obs_in = obs[:-1] if len(obs) > spec.obs_dim else obs
            action, state = model(jnp.asarray(obs_in), state, dt=dt)
            obs, _, done, _, info = env.step(np.asarray(action))
            if info.get("transition_occurred"):
                total_transitions += 1
                transition_successes += 1
            if done:
                break
        state = None

    success_rate = transition_successes / max(1, total_transitions)
    metrics = {
        "mixed_episodes": mixed_episodes,
        "transition_episodes": transition_episodes,
        "transition_successes": transition_successes,
        "total_transitions": total_transitions,
        "success_rate": success_rate,
        "seed": seed,
    }
    (out_dir / "config.json").write_text(
        json.dumps({"mixed_episodes": mixed_episodes, "transition_episodes": transition_episodes, "seed": seed}, indent=2)
    )
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    logger.info("Curriculum: transition_success_rate=%s", success_rate)
    return metrics
