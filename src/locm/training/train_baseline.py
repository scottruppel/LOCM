"""Simple training loop for baselines; logs config and metrics to experiments/."""
from pathlib import Path
from typing import Any, Dict
import json
import time

import jax
import jax.numpy as jnp
import numpy as np

from locm.env import make_env, get_spec
from locm.baselines import MLPPolicy, LinOSSPolicy, LTCPolicy
from locm.utils.logging import get_logger

logger = get_logger(__name__)


def run_baseline(
    policy_name: str,
    mode: str = "walk",
    steps: int = 100,
    seed: int = 0,
    out_dir: Path = None,
) -> Dict[str, Any]:
    """Run policy on mock env for `steps`; return metrics and save to out_dir."""
    out_dir = out_dir or Path("experiments") / "sprint1_baselines"
    out_dir.mkdir(parents=True, exist_ok=True)

    spec = get_spec(mode)
    env = make_env(mode=mode, seed=seed, use_mock=True)
    rng = jax.random.PRNGKey(seed)

    if policy_name == "mlp":
        policy = MLPPolicy(spec.obs_dim, spec.action_dim, key=rng)
        carry = None
    elif policy_name == "linoss":
        policy = LinOSSPolicy(spec.obs_dim, spec.action_dim, key=rng)
        carry = None
    elif policy_name == "ltc":
        policy = LTCPolicy(spec.obs_dim, spec.action_dim, key=rng)
        carry = None
    else:
        raise ValueError(f"Unknown policy: {policy_name}")

    obs, _ = env.reset()
    total_reward = 0.0
    t0 = time.perf_counter()
    for t in range(steps):
        obs_j = jnp.asarray(obs)
        if policy_name == "mlp":
            action, _ = policy(obs_j, None)
            action_np = np.asarray(action)
        else:
            action, carry = policy(obs_j, carry)
            action_np = np.asarray(action)
        obs, r, done, _, info = env.step(action_np)
        total_reward += r
        if done:
            obs, _ = env.reset()
            if policy_name != "mlp":
                carry = None
    elapsed = time.perf_counter() - t0

    metrics = {
        "policy": policy_name,
        "mode": mode,
        "steps": steps,
        "seed": seed,
        "total_reward": float(total_reward),
        "elapsed_sec": elapsed,
    }
    config = {"policy": policy_name, "mode": mode, "steps": steps, "seed": seed}
    (out_dir / "config.json").write_text(json.dumps(config, indent=2))
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    logger.info("Baseline %s: total_reward=%s, elapsed=%s", policy_name, total_reward, elapsed)
    return metrics
