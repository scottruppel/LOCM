"""Behavioral cloning: train policy to imitate expert (obs, action) pairs."""
from pathlib import Path
from typing import Any, Optional, Tuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from locm.utils.logging import get_logger

logger = get_logger(__name__)


def bc_loss(model: Any, obs: jnp.ndarray, action_target: jnp.ndarray, **kwargs) -> jnp.ndarray:
    """MSE between model(obs) action and action_target. Supports batched obs (first axis)."""
    if obs.ndim == 1:
        action_pred, _ = model(obs, None, **kwargs)
        return jnp.mean((action_pred - action_target) ** 2)
    # Batched: vmap over first axis
    def single_loss(o, a):
        ap, _ = model(o, None, **kwargs)
        return jnp.sum((ap - a) ** 2)
    batched_loss = jax.vmap(single_loss)(obs, action_target)
    return jnp.mean(batched_loss)


def run_bc_epoch(
    model: Any,
    obs_batch: np.ndarray,
    action_batch: np.ndarray,
    lr: float = 1e-3,
    key: Optional[jax.random.PRNGKey] = None,
) -> Tuple[float, Any]:
    """One epoch of BC: one gradient step on MSE. Returns mean loss and updated model."""
    if key is None:
        key = jax.random.PRNGKey(0)
    obs = jnp.asarray(obs_batch)
    action_target = jnp.asarray(action_batch)
    grad = eqx.filter_grad(bc_loss)(model, obs, action_target)
    model = eqx.apply_updates(model, jax.tree_util.tree_map(lambda g: -lr * g, grad))
    loss = bc_loss(model, obs, action_target)
    return float(jnp.mean(loss)), model
