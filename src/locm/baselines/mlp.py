"""MLP policy baseline (walking / flight)."""
from typing import Optional

import equinox as eqx
import jax
import jax.numpy as jnp


class MLPPolicy(eqx.Module):
    """Two-layer MLP: obs -> hidden -> action."""

    layers: list
    in_dim: int
    out_dim: int

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden_dim: int = 256,
        key: Optional[jax.random.PRNGKey] = None,
    ):
        if key is None:
            key = jax.random.PRNGKey(0)
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.layers = [
            eqx.nn.Linear(in_dim, hidden_dim, key=jax.random.fold_in(key, 0)),
            eqx.nn.Linear(hidden_dim, hidden_dim, key=jax.random.fold_in(key, 1)),
            eqx.nn.Linear(hidden_dim, out_dim, key=jax.random.fold_in(key, 2)),
        ]

    def __call__(self, obs: jnp.ndarray, state=None):
        x = jnp.asarray(obs)
        x = self.layers[0](x)
        x = jax.nn.relu(x)
        x = self.layers[1](x)
        x = jax.nn.relu(x)
        return self.layers[2](x), None
